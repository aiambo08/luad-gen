"""Benchmark de muestreo de los 4 generadores (LDM-DDPM, FM-UNet, DiT-FM, GAN).

Fases (`--phases`, por defecto todas):
  flops    FLOPs por forward de la red (por muestra) y del decode VAE (por imagen) con
           `torch.utils.flop_counter.FlopCounterMode` (matmul/conv/SDPA; cota inferior).
  decode   VAE decode por batch: solo GPU (tensor uint8 en device) y contrato (uint8 en CPU).
  sweep    solvers × pasos a batch y dtype fijos (bf16, eager): img/s solo-latente y total
           (latente + decode), ms/NFE, VRAM pico, TFLOPS efectivos.
             ldm: DDIM / DPM-Solver++(2M) / DDPM ancestral;  flow, dit: Euler / Heun / DPM++(2M).
  ablation solver y nº de pasos por defecto del modelo; batch × {bf16, fp32(TF32)} ×
           {eager, CUDA graphs, torch.compile si hay triton} + CFG 1.0 vs 1.5.
  gan      1 forward por imagen: batch × dtype × {eager, CUDA graphs}; solo GPU y uint8 CPU.
  profile  traza torch.profiler de una llamada de muestreo por modelo → top-15 operaciones.

Metodología: warm-up fuera del cronómetro (incluye el autotuning de cudnn.benchmark), `--reps`
repeticiones con `torch.cuda.synchronize()`; se guardan todos los tiempos (media, std, min).
VRAM pico = `torch.cuda.max_memory_allocated()` (reset antes de las repeticiones medidas).
Sin checkpoint usa pesos aleatorios (la velocidad no depende de los pesos; queda registrado).

Salida: results/bench_sampling.json (+ results/bench_sampling_profile.json y trazas chrome en
C:/Users/niaib/luad_work/bench/traces). Toda la sección CUDA va dentro de gpu_lock.

  python -I bench/bench_sampling.py                         # todo, grid "quick" (~25 min GPU)
  python -I bench/bench_sampling.py --grid full --phases sweep --models flow
  CUDA_VISIBLE_DEVICES= python -I bench/bench_sampling.py --device cpu --tiny --grid smoke  # smoke CPU
  # Volcado de PNGs por punto del barrido (para que Eval mida calidad vs pasos):
  python -I bench/bench_sampling.py --models flow --phases sweep --dump-dir C:/Users/niaib/luad_work/bench_dump
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from bench_common import (HEAVY_DIR, count_flops, default_ckpt, device_lock, env_info,  # noqa: E402
                          is_oom, peak_gb, pick_device, profile_top_kernels, reset_peak, sync,
                          timed, write_json)
from luadgen.models import get_generator_class  # noqa: E402
from luadgen.models.flow_matching import nfe as fm_nfe  # noqa: E402
from luadgen.models.train_utils import triton_available  # noqa: E402
from luadgen.utils.common import load_config  # noqa: E402

LATENT = ("ldm", "flow", "dit")
CONFIGS = {"ldm": "configs/ldm.yaml", "flow": "configs/flow.yaml", "dit": "configs/dit.yaml",
           "gan": "configs/gan.yaml"}
GRIDS = {
    "full": {
        "ldm": {"ddim": [5, 10, 20, 50, 100], "dpm++": [5, 8, 10, 15, 20, 25, 50], "ddpm": [250, 1000]},
        "flow": {"euler": [4, 8, 10, 16, 20, 32, 50, 64], "heun": [4, 8, 10, 16, 20, 32],
                 "dpm++": [5, 10, 20, 50]},
    },
    "quick": {
        "ldm": {"ddim": [10, 20, 50], "dpm++": [5, 10, 20, 25], "ddpm": [250]},
        "flow": {"euler": [4, 8, 16, 32, 64], "heun": [4, 8, 16, 32], "dpm++": [5, 10, 20]},
    },
    "smoke": {
        "ldm": {"ddim": [2], "dpm++": [2], "ddpm": [2]},
        "flow": {"euler": [2], "heun": [2], "dpm++": [2]},
    },
}
for _g in GRIDS.values():
    _g["dit"] = _g["flow"]

# Redes mínimas para el smoke test en CPU (misma topología de código, tamaño ridículo).
TINY_NET = {
    "ldm": {"type": "unet", "block_out_channels": [32, 32], "layers_per_block": 1,
            "down_block_types": ["DownBlock2D", "AttnDownBlock2D"],
            "up_block_types": ["AttnUpBlock2D", "UpBlock2D"], "attention_head_dim": 8},
    "dit": {"type": "dit", "arch": "DiT-XS/2", "input_size": 32, "in_channels": 4, "depth": 1},
    "gan": {"ngf": 4},
}
TINY_NET["flow"] = TINY_NET["ldm"]


# ============================================================================= CUDA graphs
class GraphedNet(nn.Module):
    """Envuelve `net(x, t, y)` y reproduce un CUDA graph por (forma, dtype, autocast).

    Copia las entradas a buffers estáticos y hace `replay()`; devuelve un clon de la salida
    (los schedulers guardan salidas entre pasos). Durante la captura el autocast se reabre
    con `cache_enabled=False` (requisito de CUDA graphs: los casts de pesos quedan dentro del
    grafo). Solo inferencia (sin gradientes).
    """

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net
        self._g: dict = {}

    def _key(self, *xs):
        ac = torch.is_autocast_enabled("cuda")
        return tuple((tuple(x.shape), x.dtype, x.stride()) for x in xs) + (
            ac, torch.get_autocast_dtype("cuda") if ac else None)

    def forward(self, *inputs):
        key = self._key(*inputs)
        if key not in self._g:
            static = [x.clone() for x in inputs]
            ac = torch.is_autocast_enabled("cuda")
            dt = torch.get_autocast_dtype("cuda")

            def run():
                if ac:
                    with torch.autocast("cuda", dtype=dt, cache_enabled=False):
                        return self.net(*static)
                return self.net(*static)

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    run()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = run()
            self._g[key] = (g, static, out)
        g, static, out = self._g[key]
        for s_, x in zip(static, inputs):
            s_.copy_(x)
        g.replay()
        return out.clone()


# ============================================================================= construcción
def build(kind: str, ckpt: str | None, dev: torch.device, tiny: bool):
    G = get_generator_class(kind)
    if ckpt and not tiny:
        return G.from_checkpoint(ckpt, dev)
    cfg = load_config(ROOT / CONFIGS[kind])
    if tiny:
        cfg["model"]["net"] = {**cfg["model"]["net"], **TINY_NET[kind]}
        cfg["model"].setdefault("sampler", {})["decode_batch"] = 2
    cfg["model"]["net"].setdefault("num_classes", len(cfg["classes"]))
    if kind == "gan":
        from luadgen.models.gan.trainer import ckpt_config

        gen = G.from_config(ckpt_config(cfg, 0, 0), dev).eval().fuse()
        if dev.type == "cuda":
            gen.net.to(memory_format=torch.channels_last)
        return gen
    from luadgen.models.train_utils import gen_config

    gen = G.from_config(gen_config(cfg, 0), dev).eval()
    if G.channels_last and dev.type == "cuda":
        gen.net.to(memory_format=torch.channels_last)
    return gen


def set_mode(gen, base_net: nn.Module, mode: str):
    if mode == "eager":
        gen.net = base_net
    elif mode == "cudagraph":
        gen.net = GraphedNet(base_net)
    elif mode == "compile":
        gen.net = torch.compile(base_net, mode="max-autotune-no-cudagraphs")
    else:
        raise ValueError(mode)


def nfe_of(kind: str, solver: str, steps: int) -> int:
    return fm_nfe(solver, steps) if kind in ("flow", "dit") else steps


# ============================================================================= fases
def net_flops_per_sample(gen, kind: str, dev) -> int:
    """FLOPs de UN forward de la red por muestra (batch 2 / 2, fp32, sin CFG)."""
    net = gen.net
    if kind == "gan":
        z = torch.randn(2, gen.z_dim, device=dev)
        y = torch.zeros(2, dtype=torch.long, device=dev)
        with torch.no_grad():
            return count_flops(lambda: net(z, y)) // 2
    x = torch.randn(2, 4, 32, 32, device=dev)
    t = torch.full((2,), 0.5 if kind != "ldm" else 500.0, device=dev)
    if kind == "ldm":
        t = t.long()
    y = torch.zeros(2, dtype=torch.long, device=dev)
    with torch.no_grad():
        return count_flops(lambda: net(x, t, y)) // 2


def phase_decode(gen, batches, reps, dev, out):
    z = torch.randn(max(batches), 4, 32, 32, device=dev)
    with torch.no_grad():
        f = count_flops(lambda: gen.vae.decode(z[:1], batch=1))
    out["flops"]["vae_decode_gflops_per_img"] = f / 1e9
    for B in batches:
        zb = z[:B]
        try:
            gen.vae.decode(zb, batch=gen.decode_batch)  # warm-up / autotune
            sync(dev)
            reset_peak(dev)
            r_gpu = timed(lambda: gen.vae.decode(zb, batch=gen.decode_batch), reps, dev)
            r_cpu = timed(lambda: gen.decode(zb), reps, dev)
            rec = {"batch": B, "decode_batch": gen.decode_batch, "vae_dtype": str(gen.vae.dtype),
                   "s_per_batch_gpu": r_gpu["mean_s"], "s_per_batch_to_cpu": r_cpu["mean_s"],
                   "img_per_s_gpu": B / r_gpu["mean_s"], "img_per_s_to_cpu": B / r_cpu["mean_s"],
                   "tflops_eff": f * B / r_gpu["mean_s"] / 1e12, "vram_peak_gb": peak_gb(dev),
                   "times_gpu_s": r_gpu["times_s"], "times_to_cpu_s": r_cpu["times_s"]}
        except Exception as e:
            if not is_oom(e):
                raise
            reset_peak(dev)
            rec = {"batch": B, "oom": True}
        out["decode"].append(rec)
        print(f"[decode] {rec}", flush=True)


def time_latents(gen, kind, solver, steps, B, cfg, reps, dev):
    labels = torch.arange(B, device=dev) % gen.num_classes
    g = torch.Generator(device=dev).manual_seed(0)
    gen.max_batch = B
    gen.generate_latents(labels, min(steps, 2) if solver != "ddpm" else 2, cfg, g, solver)  # warm-up
    sync(dev)
    reset_peak(dev)
    r = timed(lambda: gen.generate_latents(labels, steps, cfg, g, solver), reps, dev)
    return r, peak_gb(dev)


def latent_record(kind, gen, solver, steps, B, dtype, mode, cfg, r, peak, flops_fwd, t_dec, extra=None):
    n_fe = nfe_of(kind, solver, steps)
    passes = 2 if cfg != 1.0 else 1
    t = r["mean_s"]
    rec = {"model": kind, "name": gen.name, "solver": solver, "steps": steps, "nfe": n_fe,
           "cfg": cfg, "net_forwards_per_nfe": passes, "batch": B, "dtype": dtype, "mode": mode,
           "latent_s_per_batch": t, "latent_std_s": r["std_s"], "times_s": r["times_s"],
           "img_per_s_latent_only": B / t, "ms_per_nfe": 1000 * t / n_fe,
           "vram_peak_gb_latent": peak,
           "tflops_eff_latent": flops_fwd * B * n_fe * passes / t / 1e12}
    if t_dec is not None:
        rec["vae_decode_s_per_batch"] = t_dec
        rec["img_per_s_total"] = B / (t + t_dec)
    rec.update(extra or {})
    return rec


def decode_time_for(out, B):
    for d in out["decode"]:
        if d.get("batch") == B and not d.get("oom"):
            return d["s_per_batch_to_cpu"]
    return None


def run_latent(kind, a, dev, out):
    ckpt = None if a.random_weights else (getattr(a, f"ckpt_{kind}") or default_ckpt(kind))
    gen = build(kind, ckpt, dev, a.tiny)
    base = gen.net
    out["models"][kind] = {"name": gen.name, "ckpt": ckpt if not a.tiny else None,
                           "weights": "ckpt" if (ckpt and not a.tiny) else "random",
                           "params_M": sum(p.numel() for p in base.parameters()) / 1e6,
                           "default_solver": gen.solver, "default_steps": gen.steps,
                           "default_cfg": gen.cfg_scale}
    fl = net_flops_per_sample(gen, kind, dev)
    out["flops"][f"{kind}_net_fwd_gflops_per_sample"] = fl / 1e9
    print(f"[flops] {kind}: {fl / 1e9:.2f} GFLOP/forward/muestra", flush=True)
    if "decode" in a.phases and not out["decode"]:
        phase_decode(gen, sorted(set(a.ablation_batches + [a.batch])), a.reps, dev, out)
    grid = GRIDS[a.grid][kind]

    if "sweep" in a.phases:
        gen.amp_dtype = torch.bfloat16
        set_mode(gen, base, "eager")
        for solver, steps_list in grid.items():
            if a.solvers and solver not in a.solvers:
                continue
            for steps in steps_list:
                if a.steps and steps not in a.steps:
                    continue
                try:
                    r, peak = time_latents(gen, kind, solver, steps, a.batch, a.cfg, a.reps, dev)
                except Exception as e:
                    if not is_oom(e):
                        raise
                    reset_peak(dev)
                    out["sweep"].append({"model": kind, "solver": solver, "steps": steps, "oom": True})
                    continue
                rec = latent_record(kind, gen, solver, steps, a.batch, "bf16", "eager", a.cfg, r,
                                    peak, fl, decode_time_for(out, a.batch))
                out["sweep"].append(rec)
                print(f"[sweep] {kind:4s} {solver:6s} steps={steps:4d} nfe={rec['nfe']:4d} "
                      f"{rec['img_per_s_latent_only']:8.2f} img/s lat "
                      f"{rec.get('img_per_s_total', float('nan')):8.2f} tot  "
                      f"{rec['tflops_eff_latent']:.2f} TFLOPS  peak {peak}", flush=True)
                write_json(Path(a.out), out)

    if "ablation" in a.phases:
        solver = gen.solver
        steps = a.ablation_steps or gen.steps
        modes = [m for m in a.modes if m != "compile" or triton_available()]
        if "compile" in a.modes and "compile" not in modes:
            out["notes"].append("torch.compile omitido: triton no instalado (Windows: triton-windows)")
        if dev.type != "cuda":
            modes = [m for m in modes if m == "eager"]
        combos = [(dt, m, B, a.cfg) for m in modes for dt in a.ablation_dtypes
                  for B in a.ablation_batches if m == "eager" or dt == "bf16"]
        combos.append(("bf16", "eager", a.batch, 1.0))  # coste de la CFG
        for dt, mode, B, cfg in combos:
            gen.amp_dtype = torch.bfloat16 if dt == "bf16" else None
            set_mode(gen, base, mode)
            try:
                t0 = time.perf_counter()
                r, peak = time_latents(gen, kind, solver, steps, B, cfg, a.reps, dev)
                warm = time.perf_counter() - t0 - sum(r["times_s"])
            except Exception as e:
                if not is_oom(e) and mode == "eager":
                    raise
                reset_peak(dev)
                rec = {"model": kind, "solver": solver, "steps": steps, "batch": B, "dtype": dt,
                       "mode": mode, "cfg": cfg, "oom" if is_oom(e) else "error": True,
                       "detail": repr(e)[:300]}
                out["ablation"].append(rec)
                print(f"[ablation] {rec}", flush=True)
                continue
            rec = latent_record(kind, gen, solver, steps, B, dt, mode, cfg, r, peak, fl,
                                decode_time_for(out, B), {"warmup_and_capture_s": warm})
            out["ablation"].append(rec)
            print(f"[ablation] {kind:4s} {solver} {steps} B={B:3d} {dt} {mode:9s} cfg={cfg}: "
                  f"{rec['img_per_s_latent_only']:8.2f} img/s lat  peak {peak}", flush=True)
            write_json(Path(a.out), out)
        set_mode(gen, base, "eager")
        gen.amp_dtype = torch.bfloat16

    if "profile" in a.phases:
        gen.max_batch = a.batch
        labels = torch.arange(a.batch, device=dev) % gen.num_classes
        g = torch.Generator(device=dev).manual_seed(0)
        steps_p = min(gen.steps, 4)
        prof = profile_top_kernels(
            lambda: gen.generate_latents(labels, steps_p, a.cfg, g, gen.solver), dev,
            HEAVY_DIR / "traces" / f"sampling_{kind}.json" if dev.type == "cuda" else None,
            wait=1, warmup=1, active=2)
        prof.update({"model": kind, "solver": gen.solver, "steps": steps_p, "batch": a.batch,
                     "cfg": a.cfg, "dtype": "bf16"})
        out["_profile"][kind] = prof
    del gen, base
    reset_peak(dev)


def run_gan(a, dev, out):
    ckpt = None if a.random_weights else (a.ckpt_gan or default_ckpt("gan"))
    gen = build("gan", ckpt, dev, a.tiny)
    base = gen.net
    fl = net_flops_per_sample(gen, "gan", dev)
    out["flops"]["gan_net_fwd_gflops_per_sample"] = fl / 1e9
    out["models"]["gan"] = {"name": gen.name, "ckpt": ckpt if not a.tiny else None,
                            "weights": "ckpt" if (ckpt and not a.tiny) else "random",
                            "params_M": sum(p.numel() for p in base.parameters()) / 1e6,
                            "spectral_norm_fused": gen.fused}
    modes = ["eager"] + (["cudagraph"] if dev.type == "cuda" and "cudagraph" in a.modes else [])
    for mode in modes:
        for dt in a.ablation_dtypes:
            if mode != "eager" and dt != "bf16":
                continue
            gen.amp_dtype = torch.bfloat16 if dt == "bf16" else None
            gen.net = GraphedNet(base) if mode == "cudagraph" else base
            for B in a.gan_batches:
                gen.max_batch = B
                labels = torch.arange(B) % gen.num_classes
                g = torch.Generator(device=dev).manual_seed(0)
                try:
                    for _ in range(2):
                        gen.generate(labels, g)
                    sync(dev)
                    reset_peak(dev)
                    iters = a.gan_iters
                    r_gpu = timed(lambda: [gen.generate(labels, g) for _ in range(iters)], a.reps, dev)
                    r_cpu = timed(lambda: [gen.sample(labels, generator=g) for _ in range(iters)],
                                  a.reps, dev)
                except Exception as e:
                    if not is_oom(e) and mode == "eager":
                        raise
                    reset_peak(dev)
                    rec = {"model": "gan", "batch": B, "dtype": dt, "mode": mode,
                           "oom" if is_oom(e) else "error": True, "detail": repr(e)[:300]}
                    out["gan"].append(rec)
                    print(f"[gan] {rec}", flush=True)
                    continue
                n = B * iters
                rec = {"model": "gan", "batch": B, "dtype": dt, "mode": mode, "nfe": 1,
                       "img_per_s_gpu": n / r_gpu["mean_s"], "img_per_s_total": n / r_cpu["mean_s"],
                       "std_s_gpu": r_gpu["std_s"], "vram_peak_gb": peak_gb(dev),
                       "tflops_eff": fl * n / r_gpu["mean_s"] / 1e12}
                out["gan"].append(rec)
                print(f"[gan] B={B:3d} {dt} {mode:9s}: {rec['img_per_s_gpu']:8.1f} img/s gpu "
                      f"{rec['img_per_s_total']:8.1f} uint8-cpu  peak {rec['vram_peak_gb']}", flush=True)
                write_json(Path(a.out), out)
    gen.net = base
    if "profile" in a.phases:
        gen.amp_dtype = torch.bfloat16
        gen.max_batch = a.gan_batches[-1]
        labels = torch.arange(gen.max_batch) % gen.num_classes
        prof = profile_top_kernels(lambda: gen.generate(labels), dev,
                                   HEAVY_DIR / "traces" / "sampling_gan.json" if dev.type == "cuda"
                                   else None, wait=1, warmup=1, active=3)
        prof.update({"model": "gan", "batch": gen.max_batch, "dtype": "bf16"})
        out["_profile"]["gan"] = prof
    del gen, base
    reset_peak(dev)


# ============================================================================= main
def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["ldm", "flow", "dit", "gan"])
    for k in ("ldm", "flow", "dit", "gan"):
        ap.add_argument(f"--ckpt-{k}", default=None, help="por defecto C:/Users/niaib/luad_work/ckpt/<name> si existe")
    ap.add_argument("--random-weights", action="store_true")
    ap.add_argument("--phases", nargs="+", default=["flops", "decode", "sweep", "ablation", "gan", "profile"])
    ap.add_argument("--grid", choices=list(GRIDS), default="quick")
    ap.add_argument("--solvers", nargs="+", default=None)
    ap.add_argument("--steps", nargs="+", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64, help="batch del barrido de solvers")
    ap.add_argument("--ablation-batches", nargs="+", type=int, default=[16, 32, 64, 128])
    ap.add_argument("--ablation-dtypes", nargs="+", default=["bf16", "fp32"])
    ap.add_argument("--ablation-steps", type=int, default=None, help="por defecto el del config del modelo")
    ap.add_argument("--modes", nargs="+", default=["eager", "cudagraph", "compile"])
    ap.add_argument("--gan-batches", nargs="+", type=int, default=[16, 32, 64, 128])
    ap.add_argument("--gan-iters", type=int, default=10)
    ap.add_argument("--cfg", type=float, default=1.5)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", action="store_true", help="redes mínimas (smoke test CPU)")
    ap.add_argument("--out", default=str(ROOT / "results" / "bench_sampling.json"))
    ap.add_argument("--dump-dir", default=None)
    ap.add_argument("--dump-n-per-class", type=int, default=200)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    dev = pick_device(a.device)
    with device_lock(dev, "bench_sampling"):
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        out = {"env": env_info(dev),
               "protocol": {"grid": a.grid, "batch_sweep": a.batch, "cfg": a.cfg, "reps": a.reps,
                            "warmup": "1 llamada corta (≤2 pasos) antes de cada medida; captura de "
                                      "CUDA graph / autotune cudnn fuera del cronómetro",
                            "img_per_s_total": "B / (t_latentes + t_decode_VAE→uint8 CPU)",
                            "tflops_eff": "FLOPs FlopCounterMode (matmul/conv/SDPA) / tiempo medido",
                            "fp32": "fp32 con TF32 activado en matmul/conv (como en entrenamiento)",
                            "tiny": a.tiny},
               "models": {}, "flops": {}, "decode": [], "sweep": [], "ablation": [], "gan": [],
               "notes": [], "_profile": {}}
        if not triton_available():
            out["notes"].append("triton no instalado → sin torch.compile (se mide CUDA graphs como "
                                "alternativa sin compilador para reducir el overhead de lanzamiento)")
        for kind in a.models:
            if kind in LATENT:
                run_latent(kind, a, dev, out)
            elif kind == "gan" and "gan" in a.phases:
                run_gan(a, dev, out)
        prof = out.pop("_profile")
        if prof:
            write_json(Path(a.out).with_name(Path(a.out).stem + "_profile.json"), prof)
        write_json(Path(a.out), out)
        print(f"-> {a.out}")
        if a.dump_dir:
            dump(a)


def dump(a):
    """Vuelca PNGs por (modelo, solver, steps) reutilizando scripts/sample.py."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import sample as sample_script

    for kind in a.models:
        if kind not in LATENT:
            continue
        ckpt = getattr(a, f"ckpt_{kind}") or default_ckpt(kind)
        if not ckpt:
            print(f"[dump] {kind}: sin checkpoint, se omite")
            continue
        for solver, steps_list in GRIDS[a.grid][kind].items():
            if a.solvers and solver not in a.solvers:
                continue
            for steps in steps_list:
                if a.steps and steps not in a.steps:
                    continue
                d = Path(a.dump_dir) / f"{kind}_{solver}_{steps}"
                sample_script.main(lock=False, argv=["--model", kind, "--ckpt", ckpt, "--n-per-class",
                                                     str(a.dump_n_per_class), "--steps", str(steps),
                                                     "--solver", solver, "--cfg", str(a.cfg), "--out", str(d)])


if __name__ == "__main__":
    main()
