"""Parada temprana por VALIDACIÓN para los generadores latentes (FM-UNet / LDM / DiT). Etapa 4, Enmienda 2.

Motivo (petición del usuario, 05/12/2026): no gastar GPU si el modelo deja de mejorar y, sobre todo, evitar el
sobreajuste/memorización, que con los subconjuntos del 10–50 % y 150 min de cómputo es el riesgo principal
(el 10 % ve cada latente cientos de veces).

Protocolo (fijado ANTES de entrenar los modelos afectados; mismo espíritu que ``gan/early_stop.py``):

* Cada ``every_minutes`` de entrenamiento (reloj de entrenamiento, sin contar la evaluación) se muestrean
  ``n_per_class`` imágenes por clase con la EMA principal, el muestreador del config (sin guía) y números
  aleatorios comunes (misma semilla y etiquetas en todas las evaluaciones → comparación pareada).
* Features Inception (clean-fid) contra **val** (nunca test). Puntuación = media del FID intra-clase de las
  5 clases oficiales (solo sirve para ORDENAR evaluaciones: con n=200 está sesgado al alza).
* Admisible si:
  - anti-colapso: recall global (PRDC k=5) ≥ mejor recall visto − ``recall_margin``;
  - anti-memorización: fracción de sintéticos con DCR (L2 sobre features normalizadas, frente al **train
    usado para entrenar**, ×8 diedrales) por debajo del p5 de DCR val→train ≤
    max(``memo_abs``, mínimo visto + ``memo_margin``). Un generador que no copia da ≈ 0.05.
* Mejora = admisible con puntuación < mejor·(1 − ``min_rel_improve``) → snapshot en ``{ckpt}/best/``.
* Disparo: paciencia ≥ ``patience`` y fracción del presupuesto ≥ ``min_frac``. Con WSD, en vez de cortar en
  seco se ADELANTA el enfriamiento (Hägele et al. 2024: WSD permite terminar en cualquier momento): el lr baja
  con 1-sqrt durante ``cooldown_frac``·(minutos hasta ahora) y luego se para. Si ya se está enfriando
  (decaimiento normal del final), no se hace nada.
* Al final se evalúa también el modelo final. El modelo que pasa al post-entrenamiento es la mejor evaluación
  admisible: si es la final no hay ``best/``; si no, ``best/`` (EMAs + config + guías anteriores a él).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from luadgen.utils.common import CLASSES, OFFICIAL

DEFAULTS = {"every_minutes": 12.5, "n_per_class": 200, "seed": 2000, "patience": 3, "min_rel_improve": 0.01,
            "recall_margin": 0.10, "memo_abs": 0.10, "memo_margin": 0.05, "min_frac": 0.25,
            "cooldown_frac": 0.25, "prdc_repeats": 3}
SCORE = "fid_intra_official"
MEMO = "frac_below_p5"


def admissible_flags(history: list[dict], recall_margin: float, memo_abs: float, memo_margin: float) -> list[bool]:
    best_rec, min_memo, out = -np.inf, np.inf, []
    for r in history:
        best_rec = max(best_rec, r["recall_global"])
        min_memo = min(min_memo, r[MEMO])
        out.append(bool(np.isfinite(r[SCORE]) and r["recall_global"] >= best_rec - recall_margin
                        and r[MEMO] <= max(memo_abs, min_memo + memo_margin)))
    return out


def decide(history: list[dict], p: dict) -> dict:
    """Decisiones reproducibles sobre el historial completo (determinista → reanudable)."""
    adm = admissible_flags(history, float(p["recall_margin"]), float(p["memo_abs"]), float(p["memo_margin"]))
    best, bad = None, 0
    for r, a in zip(history, adm):
        if a and (best is None or r[SCORE] < best[SCORE] * (1 - float(p["min_rel_improve"]))):
            best, bad = r, 0
        else:
            bad += 1
    last = history[-1] if history else None
    stop = bool(last is not None and bad >= int(p["patience"]) and last["frac"] >= float(p["min_frac"]))
    return {"best": best, "bad": bad, "stop": stop}


def cooldown_lr(base_lr: float, total_min: float, cool: dict) -> float:
    """lr durante el enfriamiento adelantado (1-sqrt hasta 0)."""
    p = min(1.0, max(0.0, (total_min - cool["start_min"]) / max(cool["len_min"], 1e-9)))
    return base_lr * (1 - p ** 0.5)


class LatentValEarlyStopper:
    def __init__(self, cfg: dict, es_cfg: dict, device, ckpt_dir: Path, log, subset_idx=None):
        self.cfg, self.device, self.log = cfg, torch.device(device), log
        self.p = {**DEFAULTS, **{k: v for k, v in (es_cfg or {}).items() if k != "enabled"}}
        self.ckpt_dir = Path(ckpt_dir)
        self.state_path = self.ckpt_dir / "early_stop.json"
        self.best_dir = self.ckpt_dir / "best"
        self.subset_idx = None if subset_idx is None else np.asarray(subset_idx, np.int64)
        self.history: list[dict] = []
        self.cooldown: dict | None = None
        self.classes = cfg.get("classes", CLASSES)
        self.ext = None

    # ------------------------------------------------------------------ estado
    def load(self, step: int, total_min: float) -> None:
        if self.state_path.exists():
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.history = [r for r in st.get("history", []) if r["step"] <= step]
            c = st.get("cooldown")
            self.cooldown = c if c and c["start_min"] <= total_min + 1e-6 else None
        d = decide(self.history, self.p)
        self.log.info(f"early-stop (val): {len(self.history)} evaluaciones previas; mejor={self._fmt(d['best'])}; "
                      f"paciencia {d['bad']}/{self.p['patience']}; enfriamiento={self.cooldown}")

    def next_eval_min(self) -> float:
        k = len([r for r in self.history if not r.get("final")])
        return float(self.p["every_minutes"]) * (k + 1)

    def _save_state(self) -> None:
        d = decide(self.history, self.p)
        st = {"protocol": self.p, "score": f"min {SCORE} (Inception, val)",
              "admissible": "recall_global >= max_visto - recall_margin y "
                            f"{MEMO} <= max(memo_abs, min_visto + memo_margin)",
              "history": self.history, "best": d["best"], "patience_count": d["bad"], "stop": d["stop"],
              "cooldown": self.cooldown}
        tmp = self.state_path.with_suffix(".json.tmp")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
        tmp.replace(self.state_path)

    def _fmt(self, r) -> str:
        if r is None:
            return "—"
        return (f"step {r['step']} ({r['train_minutes']:.0f} min, FIDintra5 {r[SCORE]:.2f}, R {r['recall_global']:.3f}, "
                f"memo {r[MEMO]:.3f})")

    # ------------------------------------------------------------------ evaluación
    def _setup(self) -> None:
        from luadgen.eval import features as Fe
        from luadgen.eval import metrics as M

        Fe.set_hf_home(self.cfg)
        dev = str(self.device)
        self.val_f, self.val_y = Fe.real_features(self.cfg, "val", "inception", dev)
        tr, _ = Fe.real_features(self.cfg, "train", "inception", dev, dihedral8=True)
        if self.subset_idx is not None:  # orden transformación-mayor: fila t·N + i
            n = len(tr) // 8
            tr = tr[(np.arange(8)[:, None] * n + self.subset_idx[None, :]).ravel()]
        self.train_n = np.ascontiguousarray(M.l2n(tr), dtype=np.float32)
        self.dcr_ref = M.nn_distance(M.l2n(self.val_f), self.train_n, device=self.device)
        self.ext = Fe.get_extractor("inception", dev, self.cfg)
        self.log.info(f"early-stop (val): val={len(self.val_f)}, train de referencia DCR={len(self.train_n)} (×8)")

    @torch.no_grad()
    def evaluate(self, G, ema_net, gen_cfg: dict, step: int, train_minutes: float, frac: float,
                 final: bool = False) -> dict:
        from luadgen.eval import features as Fe
        from luadgen.eval import metrics as M

        t0 = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        if self.ext is None:
            self._setup()
        npc, nc = int(self.p["n_per_class"]), len(self.classes)
        gen = G(ema_net, gen_cfg)
        if getattr(self, "vae", None) is not None:
            gen.vae = self.vae
        labels = torch.arange(nc, device=self.device).repeat_interleave(npc)
        g = torch.Generator(device=self.device).manual_seed(int(self.p["seed"]))
        imgs = gen.sample(labels, cfg=1.0, generator=g)
        self.vae = gen.vae
        t_gen = time.perf_counter() - t0
        arr = imgs.permute(0, 2, 3, 1).contiguous().cpu().numpy()
        del imgs
        syn_f = Fe.features_from_array(self.ext, arr)
        syn_y = labels.cpu().numpy()
        k = int(self.cfg.get("eval", {}).get("prdc_k", 5))
        per = {cn: float(M.fid_from_feats(self.val_f[self.val_y == ci], syn_f[syn_y == ci]))
               for ci, cn in enumerate(self.classes)}
        pg = M.prdc(self.val_f, syn_f, k=k, balance=True, repeats=int(self.p["prdc_repeats"]), seed=100)
        dcr = M.dcr_summary(M.nn_distance(M.l2n(syn_f), self.train_n, device=self.device), self.dcr_ref)
        row = {"step": int(step), "train_minutes": float(train_minutes), "frac": float(frac), "final": bool(final),
               SCORE: float(np.mean([per[c] for c in OFFICIAL if c in per])),
               "fid_global": float(M.fid_from_feats(self.val_f, syn_f)), "fid_per_class": per,
               "precision_global": pg["precision"], "recall_global": pg["recall"],
               "density_global": pg["density"], "coverage_global": pg["coverage"],
               MEMO: dcr["frac_below_p5_ref"], "copy_rate": dcr["copy_rate"], "relative_dcr": dcr["relative_dcr"],
               "seconds_generate": t_gen, "seconds_eval": time.perf_counter() - t0,
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return row

    def update(self, row: dict, save_best) -> bool:
        """Añade la evaluación; guarda el snapshot si es la nueva mejor; devuelve si se dispara la parada."""
        prev = decide(self.history, self.p)["best"]
        self.history.append(row)
        d = decide(self.history, self.p)
        improved = d["best"] is row and d["best"] is not prev
        if improved and not row["final"]:
            save_best(row)
        row["is_best"], row["patience"] = improved, d["bad"]
        self._save_state()
        self.log.info(f"early-stop @ step {row['step']} ({row['train_minutes']:.1f} min): FIDintra5={row[SCORE]:.2f} "
                      f"FIDglob={row['fid_global']:.2f} P={row['precision_global']:.3f} R={row['recall_global']:.3f} "
                      f"memo={row[MEMO]:.3f} copy={row['copy_rate']:.3f} relDCR={row['relative_dcr']:.3f} "
                      f"({row['seconds_eval']:.0f} s) → {'NUEVO MEJOR' if improved else 'sin mejora'}; paciencia "
                      f"{d['bad']}/{self.p['patience']}; mejor {self._fmt(d['best'])}"
                      f"{' → DISPARO' if d['stop'] else ''}")
        return d["stop"]

    def start_cooldown(self, total_min: float) -> dict:
        self.cooldown = {"start_min": float(total_min), "len_min": float(self.p["cooldown_frac"]) * float(total_min)}
        self._save_state()
        self.log.info(f"early-stop: sin mejora en val → enfriamiento WSD adelantado de {self.cooldown['len_min']:.1f} "
                      f"min desde {total_min:.1f} min; después se para")
        return self.cooldown

    def finalize(self) -> dict:
        """Deja ``best/`` solo si la mejor evaluación no es la final; copia allí los guías anteriores a ella."""
        d = decide(self.history, self.p)
        b = d["best"]
        if b is None or b.get("final"):
            if self.best_dir.exists():
                shutil.rmtree(self.best_dir)
            chosen = "final" if b is not None else "final (ninguna evaluación admisible)"
        else:
            gfile = self.ckpt_dir / "guides.json"
            rec = json.loads(gfile.read_text(encoding="utf-8")) if gfile.exists() else {}
            keep = {t: v for t, v in rec.items() if v["step"] < b["step"]}
            for t in keep:
                shutil.copyfile(self.ckpt_dir / f"{t}.safetensors", self.best_dir / f"{t}.safetensors")
            (self.best_dir / "guides.json").write_text(json.dumps(keep, indent=2), encoding="utf-8")
            chosen = f"best/ (step {b['step']}; guías {list(keep)})"
        st = json.loads(self.state_path.read_text(encoding="utf-8"))
        st["chosen"] = chosen
        self.state_path.write_text(json.dumps(st, indent=1), encoding="utf-8")
        self.log.info(f"early-stop: modelo para el post-entrenamiento = {chosen}")
        return {"chosen": chosen, "best": b, "n_evals": len(self.history)}
