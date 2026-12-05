"""Orquestación de la evaluación (usada por scripts/evaluate.py y scripts/real_floor.py)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from luadgen.eval import metrics as M
from luadgen.utils.common import CLASSES, OFFICIAL, get_logger

log = get_logger("luadgen.eval.runner")


def space_metrics(real_f: np.ndarray, real_y: np.ndarray, syn_f: np.ndarray, syn_y: np.ndarray,
                  train_f: np.ndarray | None, k: int = 5, kid_subsets: int = 100, with_fid: bool = True,
                  prdc_balance: bool = True, prdc_repeats: int = 5, seed: int = 0, device=None,
                  classes: Sequence[str] = CLASSES, dcr_l2norm: bool = True, fid_boot: int = 200,
                  fid_boot_global: int = 20, fid_inf: bool = True) -> dict:
    """Métricas por clase + globales en un espacio de features.

    ``real_f`` = real held-out (referencia de calidad y de DCR), ``syn_f`` = sintéticos (o
    un segundo conjunto real para el *floor*), ``train_f`` = train real (referencia DCR).
    """
    out: dict = {"per_class": {}, "global": {}}
    dcr_syn = dcr_ref = None
    if train_f is not None:
        t0 = time.perf_counter()
        nz = M.l2n if dcr_l2norm else (lambda a: a)  # research_notes §3.4: features L2-normalizadas
        tr_n = nz(train_f)
        dcr_ref = M.nn_distance(nz(real_f), tr_n, device=device)
        dcr_syn = M.nn_distance(nz(syn_f), tr_n, device=device)
        out["dcr_l2norm"] = dcr_l2norm
        out["dcr_seconds"] = time.perf_counter() - t0
    for ci, c in enumerate(classes):
        rm, sm = real_y == ci, syn_y == ci
        if sm.sum() == 0:
            continue
        r = M.distribution_metrics(real_f[rm], syn_f[sm], k=k, kid_subsets=kid_subsets, with_fid=with_fid,
                                   prdc_balance=prdc_balance, prdc_repeats=prdc_repeats, seed=seed + ci,
                                   fid_boot=fid_boot, fid_inf=fid_inf)
        if dcr_syn is not None:
            r["dcr"] = M.dcr_summary(dcr_syn[sm], dcr_ref[rm])
        r["official"] = c in OFFICIAL
        out["per_class"][c] = r
    g = M.distribution_metrics(real_f, syn_f, k=k, kid_subsets=kid_subsets, with_fid=with_fid,
                               prdc_balance=prdc_balance, prdc_repeats=prdc_repeats, seed=seed + 100,
                               fid_boot=fid_boot_global, fid_inf=False)
    if with_fid:
        w = M.class_matched_weights(real_y, syn_y)
        if (w > 0).sum() >= 2:
            g["fid_class_matched"], g["fid_class_matched_info"] = M.fid_from_feats(real_f[w > 0], syn_f,
                                                                                  w1=w[w > 0], return_info=True)
    if dcr_syn is not None:
        g["dcr"] = M.dcr_summary(dcr_syn, dcr_ref)
        off_s = np.isin(syn_y, [CLASSES.index(c) for c in OFFICIAL])
        off_r = np.isin(real_y, [CLASSES.index(c) for c in OFFICIAL])
        g["dcr_official"] = M.dcr_summary(dcr_syn[off_s], dcr_ref[off_r])
    out["global"] = g
    pc = out["per_class"]
    s = {}
    if with_fid:
        s.update(fid_global=g["fid"], fid_global_class_matched=g.get("fid_class_matched"), kid_global=g["kid"],
                 fid_intra_mean_official=M.summarize_classes(pc, OFFICIAL, ["fid"]),
                 fid_intra_mean_all=M.summarize_classes(pc, classes, ["fid"]),
                 kid_intra_mean_official=M.summarize_classes(pc, OFFICIAL, ["kid"]),
                 fid_inf_intra_mean_official=M.summarize_classes(pc, OFFICIAL, ["fid_inf", "fid_inf"]))
    for m in ("precision", "recall", "density", "coverage"):
        s[f"{m}_global"] = g["prdc"][m]
        s[f"{m}_intra_mean_official"] = M.summarize_classes(pc, OFFICIAL, ["prdc", m])
    if dcr_syn is not None:
        s.update(relative_dcr_global=g["dcr"]["relative_dcr"], p5_ratio_global=g["dcr"]["p5_ratio"],
                 copy_rate_global=g["dcr"]["copy_rate"], frac_below_p5_global=g["dcr"]["frac_below_p5_ref"],
                 relative_dcr_intra_mean_official=M.summarize_classes(pc, OFFICIAL, ["dcr", "relative_dcr"]))
    out["summary"] = s
    return out


def conditional_accuracy(classifier_path: str | Path, syn_paths, syn_y: np.ndarray, device="cuda") -> dict:
    from luadgen.eval.classifier import classification_metrics, load_classifier, predict_logits
    from luadgen.eval.features import load_images

    model = load_classifier(classifier_path, device)
    imgs = load_images(syn_paths)
    t0 = time.perf_counter()
    logits = predict_logits(model, imgs, device=device)
    dt = time.perf_counter() - t0
    pred = logits.argmax(1)
    r = classification_metrics(syn_y, pred)
    r["cond_accuracy"] = r["accuracy"]
    off = np.isin(syn_y, [CLASSES.index(c) for c in OFFICIAL])
    r["cond_accuracy_official"] = float((pred[off] == syn_y[off]).mean()) if off.any() else float("nan")
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    r["mean_true_class_prob"] = float(p[np.arange(len(syn_y)), syn_y].mean())
    r["classifier"] = str(classifier_path)
    r["classifier_real_test"] = {kk: model.luad_meta.get("test", {}).get(kk) for kk in ("macro_f1", "balanced_accuracy", "recall")}
    r["seconds"] = dt
    return r


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    return o


def fmt(v, nd=2):
    if v is None:
        return "–"
    try:
        if not np.isfinite(v):
            return "–"
    except TypeError:
        return str(v)
    return f"{v:.{nd}f}"


def markdown_row(res: dict) -> str:
    s = res["spaces"]["inception"]["summary"]
    ca = res.get("classifier", {}) or {}
    pc = res["spaces"]["inception"]["per_class"]
    hdr = ("| model | FID glob | FID glob (cls-matched) | FID intra (5 of.) | KID glob ×1e3 | Prec | Rec | Dens | Cov "
           "| rel-DCR | copy rate | cond.acc |\n|" + "---|" * 12)
    row = (f"| {res['model_name']} | {fmt(s.get('fid_global'))} | {fmt(s.get('fid_global_class_matched'))} | "
           f"{fmt(s.get('fid_intra_mean_official'))} | {fmt((s.get('kid_global') or np.nan) * 1e3)} | "
           f"{fmt(s['precision_global'], 3)} | {fmt(s['recall_global'], 3)} | {fmt(s['density_global'], 3)} | "
           f"{fmt(s['coverage_global'], 3)} | {fmt(s.get('relative_dcr_global'), 3)} | "
           f"{fmt(s.get('copy_rate_global'), 3)} | {fmt(ca.get('cond_accuracy'), 3)} |")
    lines = [hdr, row, "", "| class | n real | n syn | FID | KID×1e3 | Prec | Rec | Dens | Cov | rel-DCR | cond.acc |",
             "|" + "---|" * 11]
    for c, r in pc.items():
        lines.append(f"| {c}{'' if r['official'] else ' (extra)'} | {r['n_real']} | {r['n_fake']} | {fmt(r.get('fid'))} | "
                     f"{fmt((r.get('kid') or np.nan) * 1e3)} | {fmt(r['prdc']['precision'], 3)} | "
                     f"{fmt(r['prdc']['recall'], 3)} | {fmt(r['prdc']['density'], 3)} | {fmt(r['prdc']['coverage'], 3)} | "
                     f"{fmt(r.get('dcr', {}).get('relative_dcr'), 3)} | {fmt((ca.get('recall') or {}).get(c), 3)} |")
    return "\n".join(lines)


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), indent=1), encoding="utf-8")
