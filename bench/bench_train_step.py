"""Microbenchmark del paso de entrenamiento (LDM, FM-UNet, DiT-FM, GAN) + profiling.

Reproduce el paso REAL de `luadgen.models.train_utils.train` (latentes en GPU, label dropout,
AMP, backward, clip, AdamW, EMA) y de `luadgen.models.gan.trainer` (paso G + paso D proyectado
+ EMA de G, datos uint8 en RAM → GPU con aumentos diedrales), con pesos aleatorios y sin I/O.

Fases (`--phases`):
  ladder   escalera acumulativa de optimizaciones a batch fijo (el del config):
             fp32 puro (TF32 off, AdamW foreach) → +TF32 → +AMP bf16 → +channels_last (UNet/GAN)
             → +AdamW fused (= configuración usada en el entrenamiento) → +torch.compile (si triton)
           → img/s, ms/paso, VRAM pico, TFLOPS efectivos, tiempo por época.
  batch    batch × configuración final (img/s y VRAM pico; OOM registrado).
  profile  torch.profiler (schedule wait/warmup/active) del paso final → top-15 operaciones por
           tiempo de device (results/bench_train_profile.json) + chrome trace (luad_work/bench/traces).
  logs     resumen de las ejecuciones reales (logs/<name>/metrics.jsonl + summary.json):
           img/s mediana, VRAM pico, pasos, imágenes vistas, épocas, GPU-h.

FLOPs: `FlopCounterMode` sobre fwd+bwd de la pérdida (por muestra; matmul/conv/SDPA → cota
inferior). "Época" = 13 365 parches únicos de train (×8 si se cuentan las variantes diedrales).

  python -I bench/bench_train_step.py                                  # todo (~15 min GPU)
  CUDA_VISIBLE_DEVICES= python -I bench/bench_train_step.py --device cpu --tiny --steps 2 --warmup 1
"""
from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from bench_common import (HEAVY_DIR, count_flops, device_lock, env_info, is_oom, peak_gb,  # noqa: E402
                          pick_device, profile_top_kernels, reset_peak, sync, write_json)
from bench_sampling import CONFIGS, TINY_NET  # noqa: E402
from luadgen.models import get_generator_class  # noqa: E402
from luadgen.models.base import drop_labels  # noqa: E402
from luadgen.models.train_utils import EMA, LatentStore, triton_available  # noqa: E402
from luadgen.utils.common import load_config  # noqa: E402

N_TRAIN_PATCHES = 13_365  # results/real_floor.json / splits (train)

LADDER = [  # (etiqueta, tf32, amp_bf16, channels_last, fused_adam, compile)
    ("fp32", False, False, False, False, False),
    ("+TF32", True, False, False, False, False),
    ("+AMP bf16", True, True, False, False, False),
    ("+channels_last", True, True, True, False, False),
    ("+AdamW fused", True, True, True, True, False),
    ("+torch.compile", True, True, True, True, True),
]


def set_tf32(on: bool):
    torch.backends.cuda.matmul.allow_tf32 = on
    torch.backends.cudnn.allow_tf32 = on
    torch.set_float32_matmul_precision("high" if on else "highest")


def load_cfg(kind: str, tiny: bool) -> dict:
    cfg = load_config(ROOT / CONFIGS[kind])
    if tiny:
        cfg["model"]["net"] = {**cfg["model"]["net"], **TINY_NET[kind]}
    cfg["model"]["net"].setdefault("num_classes", len(cfg["classes"]))
    return cfg


# ============================================================================= pasos
class LatentStep:
    """Paso de entrenamiento de LDM / FM-UNet / DiT (idéntico al bucle de train_utils)."""

    def __init__(self, kind, cfg, dev, B, amp, channels_last, fused, compile_):
        G = get_generator_class(kind)
        m, t = cfg["model"], cfg["train"]
        self.dev, self.B = dev, B
        self.nc = len(cfg["classes"])
        self.net = G.build_net(m["net"]).to(dev)
        self.cl = bool(channels_last and G.channels_last)
        if self.cl:
            self.net = self.net.to(memory_format=torch.channels_last)
        self.obj = G.build_objective(m.get("objective", {}), dev)
        self.ema = EMA(self.net, float(t.get("ema_decay", 0.9995)), True)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=1e-4, betas=(0.9, 0.999),
                                     weight_decay=0.0, fused=bool(fused and dev.type == "cuda"),
                                     foreach=None if (fused and dev.type == "cuda") else True)
        self.store = LatentStore.random(4096, dev, self.nc, class_power=0.5, on_gpu="auto")
        self.amp = torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                  enabled=bool(amp and dev.type == "cuda"))
        self.fwd = torch.compile(self.net) if compile_ else self.net
        self.p_drop = float(t.get("label_dropout", 0.1))
        self.params = sum(p.numel() for p in self.net.parameters())
        self.net.train()

    def loss(self, B):
        x0, y = self.store.sample(B)
        y = drop_labels(y, self.p_drop, self.nc)
        if self.cl:
            x0 = x0.contiguous(memory_format=torch.channels_last)
        with self.amp:
            return self.obj.loss(self.fwd, x0, y)

    def __call__(self):
        loss = self.loss(self.B)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, foreach=True)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.ema.update(self.net)

    def flops_per_sample(self) -> int:
        def f():
            self.loss(2).backward()
        n = count_flops(f) // 2
        self.opt.zero_grad(set_to_none=True)
        return n


class GANStep:
    """Paso G + paso D del Projected GAN (idéntico a gan/trainer._train_gpu, accum=1)."""

    def __init__(self, cfg, dev, B, amp, channels_last, fused, compile_):
        from luadgen.models.gan.trainer import ImageStore, build_models

        m = cfg["model"]
        self.dev, self.B = dev, B
        self.nc = len(cfg["classes"])
        self.z_dim = int(m["net"].get("z_dim", 256))
        self.G, self.D = build_models(cfg, dev, pretrained=False)  # la velocidad no depende de los pesos
        if channels_last and dev.type == "cuda":
            self.G = self.G.to(memory_format=torch.channels_last)
            self.D = self.D.to(memory_format=torch.channels_last)
        self.G_ema = copy.deepcopy(self.G).eval().requires_grad_(False)
        fz = bool(fused and dev.type == "cuda")
        kw = dict(lr=2e-4, betas=(0.0, 0.99), eps=1e-8, fused=fz, foreach=None if fz else True)
        self.optG = torch.optim.Adam(self.G.parameters(), **kw)
        self.optD = torch.optim.Adam(self.D.trainable_parameters(), **kw)
        self.store = ImageStore.random(512, dev, self.nc, dihedral=True)
        self.amp_on = bool(amp and dev.type == "cuda")
        self.Gf = torch.compile(self.G) if compile_ else self.G
        self.params = sum(p.numel() for p in self.G.parameters())
        self.G.train()
        self.D.train()

    def _amp(self):
        return torch.autocast(device_type=self.dev.type, dtype=torch.bfloat16, enabled=self.amp_on)

    def g_loss(self, B):
        yg = torch.from_numpy(self.store.sample_labels(B)).to(self.dev, non_blocking=True)
        z = torch.randn(B, self.z_dim, device=self.dev)
        with self._amp():
            logits = self.D(self.Gf(z, yg).float(), yg)
        return (-logits.float()).mean()

    def d_loss(self, B):
        real, yr = self.store.sample(B)
        yf = torch.from_numpy(self.store.sample_labels(B)).to(self.dev, non_blocking=True)
        z = torch.randn(B, self.z_dim, device=self.dev)
        with torch.no_grad(), self._amp():
            fake = self.Gf(z, yf).float()
            feats = self.D.features(torch.cat([fake, real], 0))
        with self._amp():
            lf = self.D.heads({k: v[:B] for k, v in feats.items()}, yf).float()
            lr_ = self.D.heads({k: v[B:] for k, v in feats.items()}, yr).float()
        return F.relu(1 + lf).mean() + F.relu(1 - lr_).mean()

    def __call__(self):
        self.G.requires_grad_(True)
        self.D.requires_grad_(False)
        self.g_loss(self.B).backward()
        self.optG.step()
        self.optG.zero_grad(set_to_none=True)
        self.G.requires_grad_(False)
        self.D.discriminator.requires_grad_(True)
        self.d_loss(self.B).backward()
        self.optD.step()
        self.optD.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(list(self.G_ema.parameters()),
                                 [p.detach() for p in self.G.parameters()], 0.01)

    def flops_per_sample(self) -> int:
        def f():
            self.G.requires_grad_(True)
            self.D.requires_grad_(False)
            self.g_loss(2).backward()
            self.G.requires_grad_(False)
            self.D.discriminator.requires_grad_(True)
            self.d_loss(2).backward()
        n = count_flops(f) // 2
        self.optG.zero_grad(set_to_none=True)
        self.optD.zero_grad(set_to_none=True)
        return n


def make_step(kind, cfg, dev, B, amp, cl, fused, comp):
    if kind == "gan":
        return GANStep(cfg, dev, B, amp, cl, fused, comp)
    return LatentStep(kind, cfg, dev, B, amp, cl, fused, comp)


def measure(step, n_warm, n_steps, dev, reps):
    for _ in range(n_warm):
        step()
    sync(dev)
    reset_peak(dev)
    ts = []
    for _ in range(reps):
        sync(dev)
        t0 = time.perf_counter()
        for _ in range(n_steps):
            step()
        sync(dev)
        ts.append((time.perf_counter() - t0) / n_steps)
    return ts, peak_gb(dev)


def record(kind, label, B, ts, peak, flops, extra):
    t = statistics.fmean(ts)
    img_s = B / t
    return {"model": kind, "variant": label, "batch": B, "ms_per_step": 1000 * t,
            "ms_per_step_std": 1000 * (statistics.stdev(ts) if len(ts) > 1 else 0.0),
            "img_per_s": img_s, "vram_peak_gb": peak,
            "tflops_eff": flops * B / t / 1e12 if flops else None,
            "epoch_s_unique": N_TRAIN_PATCHES / img_s,
            "epoch_s_dihedral_x8": 8 * N_TRAIN_PATCHES / img_s, **extra}


# ============================================================================= fases
def run_model(kind, a, dev, out):
    cfg = load_cfg(kind, a.tiny)
    t = cfg["train"]
    B0 = a.batch or int(t.get("batch_gpu", t.get("batch_size", 64)))
    flops = None
    ladder = [r for r in LADDER if r[5] is False or triton_available()]
    if kind == "dit":  # DiT no usa channels_last (config): el peldaño no aplica
        ladder = [r for r in ladder if r[0] != "+channels_last"]
    final = ladder[-1]
    if "ladder" in a.phases:
        for label, tf32, amp, cl, fused, comp in ladder:
            set_tf32(tf32)
            st = None
            # torch.compile + channels_last puede fallar en el backward de convoluciones (aserción de
            # strides de inductor, observado en la GAN 22/11/2026, torch 2.11 + triton-windows 3.7.1):
            # se reintenta en NCHW y, si también falla, se registra el error en vez de abortar el bench.
            tries = [(cl, label)] + ([(False, label + " (NCHW)")] if comp and cl else [])
            rec = None
            for cl_try, lab in tries:
                try:
                    st = make_step(kind, cfg, dev, B0, amp, cl_try, fused, comp)
                    if flops is None:
                        flops = st.flops_per_sample()
                        out["flops"][f"{kind}_train_gflops_per_sample"] = flops / 1e9
                    ts, peak = measure(st, a.warmup, a.steps, dev, a.reps)
                    rec = record(kind, lab, B0, ts, peak, flops,
                                 {"tf32": tf32, "amp_bf16": amp, "channels_last": cl_try, "fused_adam": fused,
                                  "compile": comp, "params_M": st.params / 1e6})
                    if comp:
                        final = (lab, tf32, amp, cl_try, fused, comp)
                    break
                except Exception as e:
                    if is_oom(e):
                        rec = {"model": kind, "variant": lab, "batch": B0, "oom": True}
                        break
                    if not comp:
                        raise
                    err = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
                    rec = {"model": kind, "variant": lab, "batch": B0, "failed": err}
                    out["notes"].append(f"{kind}: peldaño '{lab}' falló ({err})")
                    print(f"[ladder] {kind} {lab} FALLÓ: {err}", flush=True)
                    st = None
                    torch._dynamo.reset()
                    reset_peak(dev)
                    out["ladder"].append(rec)  # cada intento fallido queda registrado
                    write_json(Path(a.out), out)
            if "failed" in rec:
                # compile no utilizable: barrido de batch/perfil con el mejor peldaño eager
                final = next(r for r in reversed(ladder) if not r[5])
                continue
            st = None
            reset_peak(dev)
            out["ladder"].append(rec)
            print(f"[ladder] {kind:4s} {rec.get('variant', label):16s} B={B0}: "
                  f"{rec.get('img_per_s', float('nan')):8.1f} img/s  {rec.get('ms_per_step', 0):7.1f} ms  "
                  f"peak {rec.get('vram_peak_gb')}", flush=True)
            write_json(Path(a.out), out)
        if not triton_available():
            out["notes"].append(f"{kind}: peldaño torch.compile omitido (triton no instalado)")

    if "batch" in a.phases:
        set_tf32(True)
        for B in a.batches:
            st = None
            try:
                st = make_step(kind, cfg, dev, B, True, final[3], True, final[5])
                ts, peak = measure(st, a.warmup, a.steps, dev, a.reps)
                if flops is None:
                    flops = st.flops_per_sample()
                rec = record(kind, final[0], B, ts, peak, flops, {})
            except Exception as e:
                if not is_oom(e):
                    raise
                rec = {"model": kind, "batch": B, "oom": True}
            st = None
            reset_peak(dev)
            out["batch"].append(rec)
            print(f"[batch] {kind:4s} B={B:4d}: {rec.get('img_per_s', float('nan')):8.1f} img/s "
                  f"peak {rec.get('vram_peak_gb')}", flush=True)
            write_json(Path(a.out), out)

    if "profile" in a.phases:
        set_tf32(True)
        st = make_step(kind, cfg, dev, B0, True, final[3], True, final[5])
        for _ in range(a.warmup):
            st()
        prof = profile_top_kernels(st, dev, HEAVY_DIR / "traces" / f"train_{kind}.json"
                                   if dev.type == "cuda" else None)
        prof.update({"model": kind, "batch": B0, "variant": final[0]})
        out["_profile"][kind] = prof
        del st
        reset_peak(dev)


def summarize_logs(logs_dir: Path) -> dict:
    """Throughput y VRAM de las ejecuciones reales (no se re-mide nada: se leen sus logs)."""
    res = {}
    for name in ("ldm", "flow", "dit_s2", "gan"):
        d = logs_dir / name
        mp = d / "metrics.jsonl"
        if not mp.exists():
            continue
        recs = [json.loads(line) for line in mp.read_text(encoding="utf-8").splitlines() if line.strip()]
        recs = [r for r in recs if "img_s" in r]
        if not recs:
            continue
        steady = recs[2:] if len(recs) > 4 else recs  # descarta warm-up / autotune
        img_s = [r["img_s"] for r in steady]
        last = recs[-1]
        summ = json.loads((d / "summary.json").read_text(encoding="utf-8")) if (d / "summary.json").exists() else {}
        if name == "gan":
            seen = 1000 * float(last.get("kimg", 0.0))
        else:
            run_cfg = json.loads((d / "run_config.json").read_text(encoding="utf-8")) if (d / "run_config.json").exists() else {}
            tr = run_cfg.get("train", {})
            seen = int(summ.get("steps", last["step"])) * int(tr.get("batch_size", 64)) * int(tr.get("grad_accum", 1))
        minutes = float(summ.get("train_minutes", last.get("total_min", 0.0)))
        res[name] = {"finished": bool(summ), "steps": int(summ.get("steps", last["step"])), "minutes": minutes,
                     "gpu_h": minutes / 60, "img_s_median": statistics.median(img_s),
                     "img_s_p10": sorted(img_s)[len(img_s) // 10], "vram_peak_gb": max(r.get("vram_peak_gb", 0) for r in recs),
                     "images_seen": seen, "epochs_unique": seen / N_TRAIN_PATCHES,
                     "epochs_dihedral_x8": seen / (8 * N_TRAIN_PATCHES),
                     "stop_reason": summ.get("stop_reason")}
    return res


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["ldm", "flow", "dit", "gan"])
    ap.add_argument("--phases", nargs="+", default=["ladder", "batch", "profile", "logs"])
    ap.add_argument("--batch", type=int, default=None, help="por defecto batch(_gpu) del config")
    ap.add_argument("--batches", nargs="+", type=int, default=[16, 32, 64, 128])
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--steps", type=int, default=15, help="pasos medidos por repetición")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--merge", action="store_true",
                    help="conserva en --out (y en bench_train_profile.json) los registros de los modelos "
                         "que NO se re-miden ahora; los de --models se sustituyen")
    ap.add_argument("--logs-dir", default="C:/Users/niaib/luad_work/logs")
    ap.add_argument("--out", default=str(ROOT / "results" / "bench_train_step.json"))
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    dev = pick_device(a.device)
    out = {"env": env_info(dev),
           "protocol": {"warmup_steps": a.warmup, "measured_steps": a.steps, "reps": a.reps,
                        "weights": "aleatorios (la velocidad no depende de los pesos)",
                        "data": "latentes aleatorios residentes en GPU (como el entrenamiento real); "
                                "GAN: uint8 en RAM → GPU + D4 por muestra",
                        "cudnn_benchmark": True, "tiny": a.tiny,
                        "epoch": f"{N_TRAIN_PATCHES} parches únicos de train"},
           "flops": {}, "ladder": [], "batch": [], "real_runs": {}, "notes": [], "_profile": {}}
    if "logs" in a.phases:
        out["real_runs"] = summarize_logs(Path(a.logs_dir))
    prev_prof = {}
    if a.merge and Path(a.out).exists():
        prev = json.loads(Path(a.out).read_text(encoding="utf-8"))
        keep = lambda r: r.get("model") not in a.models  # noqa: E731
        out["ladder"] = [r for r in prev.get("ladder", []) if keep(r)]
        out["batch"] = [r for r in prev.get("batch", []) if keep(r)]
        out["flops"] = {k: v for k, v in prev.get("flops", {}).items()
                        if not any(k.startswith(m + "_") for m in a.models)}
        out["notes"] = [n for n in prev.get("notes", []) if not any(n.startswith(m + ":") for m in a.models)]
        out["notes"].append(f"re-medido {time.strftime('%Y-%m-%d %H:%M')}: {', '.join(a.models)} "
                            "(--merge; resto de modelos conservados de la ejecución anterior)")
        if not out["real_runs"]:
            out["real_runs"] = prev.get("real_runs", {})
        prof_path = Path(a.out).with_name("bench_train_profile.json")
        prev_prof = prev.get("_profile") or (json.loads(prof_path.read_text(encoding="utf-8"))
                                             if prof_path.exists() else {})
        prev_prof = {k: v for k, v in prev_prof.items() if k not in a.models}
        out["_profile"].update(prev_prof)
    with device_lock(dev, "bench_train_step"):
        if dev.type == "cuda":
            torch.backends.cudnn.benchmark = True
        for kind in a.models:
            if {"ladder", "batch", "profile"} & set(a.phases):
                run_model(kind, a, dev, out)
    set_tf32(True)
    prof = out.pop("_profile")
    if prof:
        write_json(Path(a.out).with_name("bench_train_profile.json"), prof)
    write_json(Path(a.out), out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
