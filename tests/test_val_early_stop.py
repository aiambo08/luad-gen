import math

from luadgen.models.val_early_stop import DEFAULTS, admissible_flags, cooldown_lr, decide


def row(step, fid, rec=0.5, memo=0.05, frac=0.5, final=False):
    return {"step": step, "fid_intra_official": fid, "recall_global": rec, "frac_below_p5": memo, "frac": frac,
            "final": final, "train_minutes": frac * 150}


P = {**DEFAULTS, "patience": 2, "min_frac": 0.25}


def test_improvement_resets_patience():
    h = [row(1, 100, frac=0.1), row(2, 90, frac=0.2), row(3, 89.5, frac=0.3), row(4, 80, frac=0.4)]
    d = decide(h, P)
    assert d["best"]["step"] == 4 and d["bad"] == 0 and not d["stop"]


def test_min_rel_improve_counts_as_no_improvement():
    h = [row(1, 100, frac=0.3), row(2, 99.5, frac=0.4), row(3, 99.2, frac=0.5)]
    d = decide(h, P)  # mejoras < 1 %
    assert d["best"]["step"] == 1 and d["bad"] == 2 and d["stop"]


def test_no_stop_before_min_frac():
    h = [row(1, 100, frac=0.05), row(2, 120, frac=0.1), row(3, 130, frac=0.2)]
    assert not decide(h, P)["stop"]


def test_memorization_guard_rejects_copying_snapshot():
    # FID mejora pero la fracción de copias sube de 0.05 a 0.30: no admisible (sobreajuste/memorización)
    h = [row(1, 100, memo=0.05, frac=0.3), row(2, 70, memo=0.30, frac=0.4), row(3, 65, memo=0.35, frac=0.5)]
    assert admissible_flags(h, P["recall_margin"], P["memo_abs"], P["memo_margin"]) == [True, False, False]
    d = decide(h, P)
    assert d["best"]["step"] == 1 and d["stop"]


def test_memo_abs_floor_allows_small_rise():
    h = [row(1, 100, memo=0.02, frac=0.3), row(2, 90, memo=0.09, frac=0.4)]
    assert decide(h, P)["best"]["step"] == 2  # 0.09 <= max(0.10, 0.02 + 0.05)


def test_recall_guard_rejects_collapse():
    h = [row(1, 100, rec=0.6, frac=0.3), row(2, 80, rec=0.3, frac=0.4)]
    assert decide(h, P)["best"]["step"] == 1


def test_cooldown_lr_shape():
    c = {"start_min": 60.0, "len_min": 15.0}
    assert cooldown_lr(1e-4, 60.0, c) == 1e-4
    assert math.isclose(cooldown_lr(1e-4, 63.75, c), 1e-4 * (1 - 0.5))
    assert cooldown_lr(1e-4, 80.0, c) == 0.0
