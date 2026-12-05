"""Parada temprana de la GAN por calidad en VALIDACIÓN (no por la pérdida) + mejor snapshot.

Por qué no la pérdida: en una GAN L_G/L_D miden el equilibrio del juego adversario, no la calidad
de las muestras (pueden quedarse planas mientras la calidad sube, o el G colapsar sin que cambien).

Protocolo (fijado A PRIORI, el mismo criterio que ``scripts/select_on_val.py``):
* Cada ``ckpt_kimg`` (justo tras guardar el checkpoint) y al reanudar: ``n_per_class`` imágenes por
  clase del G-EMA SIN truncar, con números aleatorios comunes (misma semilla y mismas etiquetas en
  todas las evaluaciones → comparación pareada, menos varianza).
* Features Inception clean-fid (las de ``evaluate.py``) contra el split **val** (nunca test).
* Puntuación: media del FID intra-clase de las 5 clases oficiales. Restricción anti-colapso:
  recall global (PRDC k=5) ≥ (mejor recall visto hasta ese momento) − ``recall_margin``.
* Mejora = evaluación admisible con FID < mejor·(1 − ``min_rel_improve``) → se guarda el snapshot
  G-EMA en ``{ckpt}/{name}/best/`` y se reinicia la paciencia; si no, paciencia += 1.
* Parada: paciencia ≥ ``patience`` y kimg ≥ ``min_kimg``. Nunca se supera el presupuesto de
  tiempo del entrenamiento (la parada temprana solo puede ahorrar GPU).
* El tiempo de evaluación se EXCLUYE de ``train_minutes`` (``exclude_from_budget``) para que el
  presupuesto de entrenamiento siga siendo comparable con el resto de modelos; se registra aparte.
Estado (historial completo) en ``{ckpt}/{name}/early_stop.json``; reanudable.
Con n=200/clase el FID está sesgado al alza (O(1/n)): solo sirve para ORDENAR checkpoints.

``criterion: fd_phikon`` (GAN v2, Etapa 2): la puntuación pasa a ser el FD intra-clase medio (5 oficiales)
en el espacio Phikon (histología) en vez del FID Inception, que en v1 eligió un snapshot con recall muy
bajo; la restricción anti-colapso (recall Inception) no cambia. Se registran además recall/coverage Phikon.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from luadgen.utils.common import CLASSES, OFFICIAL

DEFAULTS = {"n_per_class": 200, "seed": 2000, "patience": 4, "min_rel_improve": 0.01,
            "recall_margin": 0.10, "min_kimg": 300, "prdc_repeats": 3, "batch": 64,
            "exclude_from_budget": True, "watchdog_s": 900, "criterion": "fid_inception"}
SCORE_KEY = {"fid_inception": "fid_intra_official", "fd_phikon": "fd_phikon_intra_official"}


def decide(history: list[dict], patience: int, min_rel: float, recall_margin: float,
           min_kimg: float, key: str = "fid_intra_official") -> dict:
    """Reproduce las decisiones sobre el historial completo (determinista → reanudable)."""
    best, bad, best_rec = None, 0, -np.inf
    for r in history:
        best_rec = max(best_rec, r["recall_global"])
        adm = r["recall_global"] >= best_rec - recall_margin and np.isfinite(r[key])
        if adm and (best is None or r[key] < best[key] * (1 - min_rel)):
            best, bad = r, 0
        else:
            bad += 1
    last = history[-1] if history else None
    stop = bool(last is not None and bad >= patience and last["kimg"] >= min_kimg)
    return {"best": best, "bad": bad, "stop": stop, "best_recall_seen": float(best_rec)}


class ValEarlyStopper:
    def __init__(self, cfg: dict, es_cfg: dict, device, ckpt_dir: Path, log, tol_kimg: float = 1.0):
        self.cfg, self.device, self.log = cfg, torch.device(device), log
        self.tol = float(tol_kimg)  # dos evaluaciones a < tol kimg = la misma (tol ≪ ckpt_kimg)
        self.p = {**DEFAULTS, **{k: v for k, v in es_cfg.items() if k != "enabled"}}
        if self.p["criterion"] not in SCORE_KEY:
            raise ValueError(f"criterion desconocido: {self.p['criterion']} ({list(SCORE_KEY)})")
        self.key = SCORE_KEY[self.p["criterion"]]
        self.ext_phikon = None
        self.state_path = Path(ckpt_dir) / "early_stop.json"
        self.best_dir = Path(ckpt_dir) / "best"
        self.history: list[dict] = []
        self.ext = None
        self.classes = cfg.get("classes", CLASSES)

    # ------------------------------------------------------------------ estado
    def load(self, cur_kimg: float) -> None:
        """Al reanudar: conserva solo las evaluaciones hasta el checkpoint cargado."""
        if self.state_path.exists():
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.history = [r for r in st.get("history", []) if r["kimg"] <= cur_kimg + self.tol]
        d = self.decision()
        self.log.info(f"early-stop: {len(self.history)} evaluaciones previas; "
                      f"mejor={self._fmt(d['best'])} paciencia={d['bad']}/{self.p['patience']}")

    def has_eval_at(self, kimg: float) -> bool:
        return any(abs(r["kimg"] - kimg) < self.tol for r in self.history)

    def decision(self) -> dict:
        return decide(self.history, int(self.p["patience"]), float(self.p["min_rel_improve"]),
                      float(self.p["recall_margin"]), float(self.p["min_kimg"]), self.key)

    def _save_state(self) -> None:
        d = self.decision()
        st = {"protocol": self.p, "criterion": f"min {self.key} vs val; recall_global (Inception) >= "
              "max_recall_visto - recall_margin; mejora si score < mejor*(1-min_rel_improve)",
              "history": self.history, "best": d["best"], "patience_count": d["bad"], "stop": d["stop"]}
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
        tmp.replace(self.state_path)

    def _fmt(self, r):
        if r is None:
            return "—"
        extra = f", FDphikon5 {r[self.key]:.2f}" if self.key != "fid_intra_official" else ""
        return f"{r['kimg']:.0f} kimg (FIDintra5 {r['fid_intra_official']:.2f}{extra}, R {r['recall_global']:.3f})"

    # ------------------------------------------------------------------ evaluación
    @torch.no_grad()
    def evaluate(self, G_ema, gen_config: dict, step: int, kimg: float, train_minutes: float) -> dict:
        from luadgen.eval import features as Fe
        from luadgen.eval import metrics as M
        from luadgen.models.gan.generator import GANGenerator

        t0 = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        if self.ext is None:
            Fe.set_hf_home(self.cfg)
            self.real_f, self.real_y = Fe.real_features(self.cfg, "val", "inception", str(self.device))
            self.ext = Fe.get_extractor("inception", str(self.device), self.cfg)
        npc, nc = int(self.p["n_per_class"]), len(self.classes)
        gen = GANGenerator(G_ema, gen_config)
        gen.max_batch = int(self.p["batch"])
        labels = torch.arange(nc).repeat_interleave(npc)
        g = torch.Generator(device=self.device).manual_seed(int(self.p["seed"]))
        imgs = gen.sample(labels, generator=g, truncation=0.0)  # 0.0 → sin truncar
        t_gen = time.perf_counter() - t0
        arr = imgs.permute(0, 2, 3, 1).contiguous().numpy()
        syn_f = Fe.features_from_array(self.ext, arr)
        syn_y = labels.numpy()
        k = int(self.cfg.get("eval", {}).get("prdc_k", 5))
        per = {}
        for ci, cn in enumerate(self.classes):
            rm, sm = self.real_y == ci, syn_y == ci
            per[cn] = float(M.fid_from_feats(self.real_f[rm], syn_f[sm]))
        pg = M.prdc(self.real_f, syn_f, k=k, balance=True, repeats=int(self.p["prdc_repeats"]), seed=100)
        row = {"step": int(step), "kimg": float(kimg), "train_minutes": float(train_minutes),
               "fid_intra_official": float(np.mean([per[c] for c in OFFICIAL])),
               "fid_intra_all": float(np.mean(list(per.values()))),
               "fid_global": float(M.fid_from_feats(self.real_f, syn_f)),
               "precision_global": pg["precision"], "recall_global": pg["recall"],
               "density_global": pg["density"], "coverage_global": pg["coverage"],
               "fid_per_class": per, "seconds_generate": t_gen}
        if self.p["criterion"] == "fd_phikon":
            if self.ext_phikon is None:
                self.real_fp, self.real_yp = Fe.real_features(self.cfg, "val", "phikon", str(self.device))
                self.ext_phikon = Fe.get_extractor("phikon", str(self.device), self.cfg)
            syn_fp = Fe.features_from_array(self.ext_phikon, arr)
            perp = {cn: float(M.fid_from_feats(self.real_fp[self.real_yp == ci], syn_fp[syn_y == ci]))
                    for ci, cn in enumerate(self.classes)}
            pp = M.prdc(self.real_fp, syn_fp, k=k, balance=True, repeats=int(self.p["prdc_repeats"]), seed=100)
            row.update({"fd_phikon_intra_official": float(np.mean([perp[c] for c in OFFICIAL])),
                        "fd_phikon_per_class": perp, "recall_phikon": pp["recall"],
                        "coverage_phikon": pp["coverage"], "precision_phikon": pp["precision"]})
        row.update({"seconds_eval": time.perf_counter() - t0, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return row

    def update(self, row: dict, save_best) -> bool:
        """Añade la evaluación, guarda el snapshot si es la nueva mejor y devuelve si hay que parar."""
        prev_best = self.decision()["best"]
        self.history.append(row)
        d = self.decision()
        improved = d["best"] is row and d["best"] is not prev_best
        if improved:
            save_best(row)
        row["is_best"] = improved
        row["patience"] = d["bad"]
        self._save_state()
        ph = (f"FDphikon5={row['fd_phikon_intra_official']:.2f} Rph={row['recall_phikon']:.3f} "
              f"Covph={row['coverage_phikon']:.3f} " if "fd_phikon_intra_official" in row else "")
        self.log.info(f"early-stop @ {row['kimg']:.0f} kimg: FIDintra5={row['fid_intra_official']:.2f} {ph}"
                      f"FIDglob={row['fid_global']:.2f} P={row['precision_global']:.3f} "
                      f"R={row['recall_global']:.3f} ({row['seconds_eval']:.0f} s) → "
                      f"{'NUEVO MEJOR' if improved else 'sin mejora'}; paciencia {d['bad']}/{self.p['patience']}; "
                      f"mejor {self._fmt(d['best'])}{' → PARADA TEMPRANA' if d['stop'] else ''}")
        return d["stop"]
