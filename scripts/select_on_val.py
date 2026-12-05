"""Selección de hiperparámetros de MUESTREO (CFG / pasos / truncación) SOLO contra el split VAL.

    python scripts/select_on_val.py --model flow --ckpt C:/Users/niaib/luad_work/ckpt/flow
    python scripts/select_on_val.py --model gan  --ckpt C:/Users/niaib/luad_work/ckpt/gan

Integridad (docs/security_review.md §1.8): la referencia real es SIEMPRE `val` (no hay opción
para usar test). El test se evalúa después UNA sola vez por modelo con la configuración elegida.

Rejilla por defecto (v6.1, por ETAPAS; fijada a priori desde la bibliografía,
reports/Mejoras generativas LUAD con 8 GB.md)
-----------------------------------------------------------------------------
* Etapa A, solver × pasos con CFG fijo 1.5 (sin intervalo):
    ldm:        DPM-Solver++(2M) {10, 20, 50}, DPM++ Karras {20}, UniPC-bh2 {10, 20}
    flow / dit: Heun {10, 20} (NFE = 2N−1), DPM-Solver++(2M) {10, 20}
* Etapa B, sobre el (solver, pasos) elegido en A: CFG 1.0; CFG {1.5, 2, 3} siempre activo;
  CFG {1.5, 2, 3, 4} × intervalo σ ∈ {(0.34, 1.02], (0.3, 2.0], (0.6, 5.0]} (Kynkäänniemi et al. 2024:
  óptimo FID de DiT-XL/2 sobre el mismo latente SD-VAE, intervalo intermedio, y óptimo FD_DINOv2).
* Etapa C, CADS (Sadat et al. 2024) s ∈ {0.05, 0.1, 0.25}, τ = (0.6, 0.9) sobre el ganador de B.
* gan: truncación ∈ {sin truncar, 1.0, 0.7} (cfg/pasos no aplican)
Con `--cfgs/--steps/--solver` se usa la rejilla simple antigua (cfg × pasos, una etapa).
El ganador final se elige con el MISMO criterio sobre TODAS las filas de todas las etapas.

Etapas v2 (Etapa 2; solo si el checkpoint trae los ficheros, así que los v1 no cambian):
* Etapa E (antes de A), si hay EMAs extra (`ema_{d}.safetensors`): cada EMA con el (solver, pasos) que
  ganó en val en los v1 (flow/dit: DPM++ 10; ldm: DPM++ 20), sin CFG. La EMA ganadora se usa en A–D.
* Etapa D (después de C), si hay guías (`guide_f*.safetensors`): autoguidance (Karras et al. 2024) con
  cada guía × w ∈ {1.5, 2, 2.5, 3}, sin intervalo ni CADS, sobre el (solver, pasos, EMA) ganador.

Protocolo
---------
* n = 100 sintéticos por clase (6 clases → 600 imágenes por configuración). Con ~10–20 img/s de
  los modelos latentes con CFG, cada configuración cuesta ~0.5–2 min de GPU; ~25 configuraciones
  ≈ 15–45 min por modelo. Progreso guardado tras cada configuración (reanudable).
  Con n=100 el FID intra-clase está sesgado al alza (O(1/n)), pero el
  sesgo es el mismo para todas las configuraciones (igual n, mismo val), así que el ORDEN es válido;
  los números absolutos no se reportan como resultado final.
* Números aleatorios comunes: la misma semilla (`--seed`, por defecto 1000, distinta de la del
  muestreo final = 0) para todas las configuraciones → comparación pareada, menos varianza.
* Features Inception clean-fid (las mismas de evaluate.py) calculadas en memoria (uint8 sin pasar
  por PNG: idéntico a guardar/leer PNG sin pérdida).

Criterio (fijado A PRIORI, antes de ver ningún resultado)
-------------------------------------------------------
1. Objetivo: minimizar la media del FID intra-clase (Inception) de las 5 clases OFICIALES vs val.
2. Restricción anti-colapso (CFG/truncación altos suben precisión y bajan diversidad):
   recall global (PRDC k=5, balanceado) ≥ (mejor recall de la rejilla) − 0.10.
3. Desempate por coste: entre las configuraciones admisibles cuyo FID está a ≤ 2 % del mejor, se
   elige la de menos evaluaciones de red por imagen (contadas: con intervalo solo se duplica la
   pasada en los pasos guiados).
Se guarda todo (rejilla completa + img/s medidos) en results/selection_{model}.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")  # consola cp1252 en Windows

import numpy as np  # noqa: E402
import torch  # noqa: E402

from luadgen.eval import features as Fe  # noqa: E402
from luadgen.eval import metrics as M  # noqa: E402
from luadgen.eval.runner import save_json  # noqa: E402
from luadgen.utils.common import CLASSES, OFFICIAL, get_logger, gpu_lock, load_config, seed_everything  # noqa: E402

log = get_logger("select_on_val")

REAL_SPLIT = "val"  # fijo a propósito: nunca test
RECALL_MARGIN = 0.10
FID_TIE_REL = 0.02
DEFAULT_GRID = {  # rejilla simple (legacy, una etapa): solo si se pasan --cfgs/--steps/--solver
    "ldm": {"solver": "dpm++", "cfg": [1.0, 1.5, 2.0, 3.0], "steps": [20, 50]},
    "flow": {"solver": "heun", "cfg": [1.0, 1.5, 2.0, 3.0], "steps": [10, 20]},
    "dit": {"solver": "heun", "cfg": [1.0, 1.5, 2.0, 3.0], "steps": [10, 20]},
    "gan": {"truncation": [0.0, 1.0, 0.7]},  # 0.0 = sin truncar
}
STAGE_A = {  # (solver, pasos) con CFG fijo
    "ldm": [("dpm++", 10), ("dpm++", 20), ("dpm++", 50), ("dpm++k", 20), ("unipc", 10), ("unipc", 20)],
    "flow": [("heun", 10), ("heun", 20), ("dpm++", 10), ("dpm++", 20)],
    "dit": [("heun", 10), ("heun", 20), ("dpm++", 10), ("dpm++", 20)],
}
STAGE_A_CFG = 1.5
STAGE_B_ALWAYS = [1.5, 2.0, 3.0]
STAGE_B_INTERVAL_CFG = [1.5, 2.0, 3.0, 4.0]
STAGE_B_INTERVALS = [(0.34, 1.02), (0.3, 2.0), (0.6, 5.0)]
STAGE_C_CADS = [0.05, 0.1, 0.25]
CADS_TAU = (0.6, 0.9)
STAGE_E_BASE = {"ldm": ("dpm++", 20), "flow": ("dpm++", 10), "dit": ("dpm++", 10)}  # ganadores v1 en val
STAGE_D_W = [1.5, 2.0, 2.5, 3.0]


def weight_variants(ckpt: str) -> list[str]:
    """['ema', 'ema_0.999', ...] si el ckpt (directorio) trae EMAs extra; si no, []."""
    d = Path(ckpt)
    if not d.is_dir():
        return []
    extra = sorted(p.stem for p in d.glob("ema_*.safetensors"))
    return ["ema", *extra] if extra else []


def guide_variants(ckpt: str) -> list[str]:
    d = Path(ckpt)
    if not d.is_dir():
        return []
    return sorted((p.stem for p in d.glob("guide_f*.safetensors")), key=lambda s: float(s[len("guide_f"):]))


def stage_e(kind: str, weights: list[str]) -> list[dict]:
    s, n = STAGE_E_BASE[kind]
    return [{"stage": "E", "weights": w, "solver": s, "steps": n, "cfg": 1.0} for w in weights]


def stage_d(base: dict, guides: list[str]) -> list[dict]:
    b = {k: v for k, v in base.items() if k not in ("stage", "cfg", "interval", "cads", "guide")}
    return [{**b, "stage": "D", "guide": g, "cfg": w} for g in guides for w in STAGE_D_W]


def legacy_grid(kind: str, args) -> list[dict]:
    g = DEFAULT_GRID[kind]
    if kind == "gan":
        tr = args.truncations if args.truncations is not None else g["truncation"]
        return [{"truncation": float(t)} for t in tr]
    cfgs = args.cfgs if args.cfgs is not None else g["cfg"]
    steps = args.steps if args.steps is not None else g["steps"]
    solver = args.solver or g["solver"]
    return [{"solver": solver, "steps": int(s), "cfg": float(c)} for s in steps for c in cfgs]


def stage_a(kind: str, weights: str | None = None) -> list[dict]:
    w = {"weights": weights} if weights else {}
    return [{"stage": "A", **w, "solver": s, "steps": n, "cfg": STAGE_A_CFG} for s, n in STAGE_A[kind]]


def stage_b(base: dict) -> list[dict]:
    b = {"stage": "B", "solver": base["solver"], "steps": base["steps"]}
    if base.get("weights"):
        b["weights"] = base["weights"]
    out = [{**b, "cfg": 1.0}] + [{**b, "cfg": w} for w in STAGE_B_ALWAYS]
    out += [{**b, "cfg": w, "interval": list(iv)} for iv in STAGE_B_INTERVALS for w in STAGE_B_INTERVAL_CFG]
    return out


def stage_c(base: dict) -> list[dict]:
    b = {k: v for k, v in base.items() if k not in ("stage", "cads")}
    if b.get("cfg", 1.0) == 1.0:  # CADS está pensado para CFG > 1; si ganó cfg 1 se prueba sobre 1.5
        b["cfg"] = STAGE_A_CFG
    return [{**b, "stage": "C", "cads": [s, *CADS_TAU]} for s in STAGE_C_CADS]


def config_key(c: dict) -> str:
    return json.dumps({k: v for k, v in c.items() if k != "stage"}, sort_keys=True)


def nominal_net_evals(kind: str, c: dict) -> int:
    """Evaluaciones de red por imagen SIN intervalo (solo para --dry-run)."""
    if kind == "gan":
        return 1
    n = 2 * c["steps"] - 1 if c["solver"] == "heun" else c["steps"]
    return n * (2 if c["cfg"] != 1.0 else 1)


def sample_kwargs(kind: str, c: dict) -> dict:
    if kind == "gan":
        return {"truncation": c["truncation"]}
    kw = {"steps": c["steps"], "cfg": c["cfg"], "solver": c["solver"]}
    if c.get("interval"):
        kw["interval"] = tuple(c["interval"])
    if c.get("cads"):
        kw["cads"] = tuple(c["cads"])
    if c.get("guide"):
        kw["guide"] = c["guide"]
    return kw


def to_cli(kind: str, c: dict) -> list[str]:
    if kind == "gan":
        return ["--truncation", f"{c['truncation']:g}"]
    cli = ["--solver", c["solver"], "--steps", str(c["steps"]), "--cfg", f"{c['cfg']:g}"]
    if c.get("interval"):
        cli += ["--cfg-interval", *(f"{v:g}" for v in c["interval"])]
    if c.get("cads"):
        cli += ["--cads", *(f"{v:g}" for v in c["cads"])]
    if c.get("weights") and c["weights"] != "ema":
        cli += ["--weights", c["weights"]]
    if c.get("guide"):
        cli += ["--guide", c["guide"]]
    return cli


def choose(kind: str, rows: list[dict]) -> int:
    ok = [r for r in rows if np.isfinite(r["fid_intra_official"]) and np.isfinite(r["recall_global"])]
    if not ok:
        raise RuntimeError("ninguna configuración con métricas finitas")
    best_rec = max(r["recall_global"] for r in ok)
    adm = [r for r in ok if r["recall_global"] >= best_rec - RECALL_MARGIN]
    best_fid = min(r["fid_intra_official"] for r in adm)
    near = [r for r in adm if r["fid_intra_official"] <= best_fid * (1 + FID_TIE_REL)]
    pick = min(near, key=lambda r: (r["net_evals_per_img"], r["fid_intra_official"]))
    return pick["idx"]


def config_of(row: dict) -> dict:
    keys = ("stage", "weights", "solver", "steps", "cfg", "interval", "cads", "guide", "truncation")
    return {k: row[k] for k in keys if k in row and row[k] is not None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(DEFAULT_GRID))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", default=None, help="nombre en results/ (def: carpeta del ckpt)")
    ap.add_argument("--n-per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--cfgs", type=float, nargs="+", default=None)
    ap.add_argument("--steps", type=int, nargs="+", default=None)
    ap.add_argument("--solver", default=None)
    ap.add_argument("--truncations", type=float, nargs="+", default=None)
    ap.add_argument("--prdc-repeats", type=int, default=3)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true", help="solo imprime la rejilla y el coste en NFE")
    a = ap.parse_args(argv)

    legacy = a.model == "gan" or any(v is not None for v in (a.cfgs, a.steps, a.solver))
    name = a.name or Path(a.ckpt).name
    n_img = a.n_per_class * len(CLASSES)
    weights = [] if legacy else weight_variants(a.ckpt)
    guides = [] if legacy else guide_variants(a.ckpt)
    if a.dry_run:
        if legacy:
            grid = legacy_grid(a.model, a)
        else:  # etapas B/C/D dependen del ganador: se muestran con el 1º de cada etapa previa
            ge = stage_e(a.model, weights) if weights else []
            ga = stage_a(a.model, weights[0] if weights else None)
            gb = stage_b(ga[0])
            gc = stage_c(gb[1])
            grid = ge + ga + gb + gc + (stage_d(gc[0], guides) if guides else [])
        tot = sum(nominal_net_evals(a.model, c) for c in grid) * n_img
        print(json.dumps({"model": a.model, "staged": not legacy, "n_configs": len(grid), "grid": grid,
                          "images_per_config": n_img, "total_net_evals_upper_bound": tot}, indent=1))
        return None

    cfg = load_config(a.config)
    Fe.set_hf_home(cfg)
    seed_everything(cfg["seed"])
    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    k = int(cfg.get("eval", {}).get("prdc_k", 5))

    real_f, real_y = Fe.real_features(cfg, REAL_SPLIT, "inception", str(dev))
    ext = Fe.get_extractor("inception", str(dev), cfg)
    clf = None
    cpath = Path(cfg["paths"]["ckpt"]) / "classifier" / "classifier.safetensors"
    if cpath.exists():
        from luadgen.eval.classifier import load_classifier, predict_logits

        clf = load_classifier(cpath, str(dev))

    from luadgen.models import get_generator_class

    gens: dict[str, object] = {}

    def gen_for(w: str):
        """Un generador por fichero de pesos (EMA); el VAE se comparte."""
        if w not in gens:
            G = get_generator_class(a.model)
            g_ = G.from_checkpoint(a.ckpt, dev) if w == "ema" else G.from_checkpoint(a.ckpt, dev, weights=w)
            g_.eval()
            if a.batch and hasattr(g_, "max_batch"):
                g_.max_batch = a.batch
            if gens and hasattr(g_, "vae"):
                g_.vae = next(iter(gens.values())).vae
            gens[w] = g_
        return gens[w]

    gen = gen_for("ema")
    labels = torch.arange(len(CLASSES)).repeat_interleave(a.n_per_class)
    syn_y = labels.numpy()
    # warm-up (carga del VAE, autotuning) fuera del cronómetro
    gen.sample(torch.zeros(2, dtype=torch.long), steps=2, cfg=1.0, generator=None)
    log.info(f"variantes v2: EMAs={weights or '—'} guías={guides or '—'}")

    out = Path(a.out) if a.out else Path(cfg["paths"]["results"]) / f"selection_{name}.json"
    partial = out.with_name(out.stem + ".partial.json")
    proto = {"n_per_class": a.n_per_class, "seed": a.seed, "ckpt": str(a.ckpt), "legacy": legacy}
    cache: dict[str, dict] = {}
    if partial.exists():  # reanudación: solo si el protocolo coincide
        try:
            pj = json.loads(partial.read_text(encoding="utf-8"))
            if pj.get("protocol") == proto:
                cache = {config_key(config_of(r)): r for r in pj["rows"]}
                log.info(f"reanudando: {len(cache)} configuraciones ya evaluadas en {partial.name}")
        except Exception as e:  # noqa: BLE001
            log.warning(f"partial ilegible ({e}); se empieza de cero")

    rows: list[dict] = []
    t_all = time.perf_counter()

    def run_config(c: dict) -> dict:
        key = config_key(c)
        if key in cache:
            row = {**cache[key], "idx": len(rows), **c}
            rows.append(row)
            return row
        kw = sample_kwargs(a.model, c)
        g = torch.Generator(device=dev).manual_seed(a.seed)  # mismos números aleatorios en cada config
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        gc_ = gen_for(c.get("weights", "ema"))
        t0 = time.perf_counter()
        imgs = gc_.sample(labels, generator=g, **kw)  # uint8 (N,3,256,256) CPU
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_gen = time.perf_counter() - t0
        lg = getattr(gc_, "last_guidance", None)
        arr = imgs.permute(0, 2, 3, 1).contiguous().numpy()
        syn_f = Fe.features_from_array(ext, arr)
        per = {}
        for ci, cn in enumerate(CLASSES):
            rm, sm = real_y == ci, syn_y == ci
            p = M.prdc(real_f[rm], syn_f[sm], k=k, balance=True, repeats=a.prdc_repeats, seed=ci)
            per[cn] = {"fid": M.fid_from_feats(real_f[rm], syn_f[sm]), "precision": p["precision"],
                       "recall": p["recall"], "density": p["density"], "coverage": p["coverage"],
                       "n_real": int(rm.sum()), "n_syn": int(sm.sum())}
        pg = M.prdc(real_f, syn_f, k=k, balance=True, repeats=a.prdc_repeats, seed=100)
        row = {"idx": len(rows), **c,
               "net_evals_per_img": (lg.net_evals if (lg is not None and a.model != "gan") else
                                     nominal_net_evals(a.model, c)),
               "fid_intra_official": float(np.mean([per[cn]["fid"] for cn in OFFICIAL])),
               "fid_intra_all": float(np.mean([per[cn]["fid"] for cn in CLASSES])),
               "fid_global": M.fid_from_feats(real_f, syn_f),
               "precision_global": pg["precision"], "recall_global": pg["recall"],
               "density_global": pg["density"], "coverage_global": pg["coverage"],
               "per_class": per, "img_per_s": len(syn_y) / t_gen, "seconds_generate": t_gen,
               "vram_peak_gb": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0}
        if clf is not None:
            from luadgen.eval.classifier import predict_logits

            pred = predict_logits(clf, arr, device=str(dev)).argmax(1)
            row["cond_accuracy"] = float((pred == syn_y).mean())
        rows.append(row)
        cache[key] = row
        save_json({"protocol": proto, "rows": list(cache.values())}, partial)
        log.info(f"[{name}] {c}: FIDintra5={row['fid_intra_official']:.2f} FIDglob={row['fid_global']:.2f} "
                 f"P={row['precision_global']:.3f} R={row['recall_global']:.3f} "
                 f"Cov={row['coverage_global']:.3f} acc={row.get('cond_accuracy', float('nan')):.3f} "
                 f"NFE={row['net_evals_per_img']} ({row['img_per_s']:.1f} img/s)")
        return row

    stages = {}
    if legacy:
        for c in legacy_grid(a.model, a):
            run_config(c)
    else:  # [E] → A → B (sobre el ganador de A) → C (sobre A∪B) → [D]; criterio idéntico en cada corte
        w_win = None
        if weights:
            for c in stage_e(a.model, weights):
                run_config(c)
            w_win = config_of(rows[choose(a.model, rows)])["weights"]
            stages["E_winner"] = w_win
        for c in stage_a(a.model, w_win):
            run_config(c)
        win_a = config_of(rows[choose(a.model, rows)])
        stages["A_winner"] = win_a
        for c in stage_b(win_a):
            if config_key(c) != config_key({k: v for k, v in win_a.items() if k != "stage"}):
                run_config(c)
        win_b = config_of(rows[choose(a.model, rows)])
        stages["AB_winner"] = win_b
        for c in stage_c(win_b):
            run_config(c)
        if guides:
            win_c = config_of(rows[choose(a.model, rows)])
            stages["ABC_winner"] = win_c
            for c in stage_d(win_c, guides):
                run_config(c)

    pick = choose(a.model, rows)
    chosen = config_of(rows[pick])
    res = {"type": "selection", "model": a.model, "name": name, "ckpt": str(a.ckpt), "real_split": REAL_SPLIT,
           "protocol": {"n_per_class": a.n_per_class, "seed": a.seed, "feature_extractor": "inception (clean-fid)",
                        "prdc_k": k, "prdc_repeats": a.prdc_repeats,
                        "grid": "legacy cfg x steps" if legacy else
                                ("staged v6.1: A solver x steps (cfg 1.5) -> B cfg x sigma-interval -> C CADS"
                                 + (" ; v2: E EMA length (before A)" if weights else "")
                                 + (" ; v2: D autoguidance guide x w (after C)" if guides else "")),
                        "weight_variants": weights, "guides": guides,
                        "criterion": f"min mean FID intra (5 oficiales) vs {REAL_SPLIT}; s.a. recall_global >= "
                                     f"max_grid_recall - {RECALL_MARGIN}; empate (<= {FID_TIE_REL:.0%} del mejor) "
                                     "-> menor nº de evaluaciones de red por imagen (contadas)",
                        "note": "FID con n=100/clase sesgado al alza; solo válido para ORDENAR configuraciones"},
           "stages": stages, "grid": rows, "chosen_idx": pick, "chosen": chosen,
           "chosen_cli": to_cli(a.model, chosen),
           "chosen_val_fid_intra_official": rows[pick]["fid_intra_official"],
           "seconds_total": time.perf_counter() - t_all}
    save_json(res, out)
    log.info(f"elegido {chosen} → {' '.join(res['chosen_cli'])}  (guardado {out})")
    return res


if __name__ == "__main__":
    import contextlib

    _cpu = "--dry-run" in sys.argv or any(x == "--device=cpu" for x in sys.argv) or (
        "--device" in sys.argv and sys.argv.index("--device") + 1 < len(sys.argv)
        and sys.argv[sys.argv.index("--device") + 1] == "cpu")
    with (contextlib.nullcontext() if _cpu else gpu_lock("select_on_val")):
        main()
