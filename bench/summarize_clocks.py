"""Resume el registro de nvidia-smi tomado DURANTE los benchmarks (reloj SM real, potencia,
temperatura y motivos de throttling) por tramo de benchmark → results/bench_clocks.json.

Motivo (reports/Mejoras generativas LUAD con 8 GB.md, §eficiencia): en un portátil el reloj sostenido
(límite de TGP/temperatura) es menor que el máximo; el MFU debe darse DOS veces: contra el pico al
reloj máximo y contra el pico al reloj medido (factor = reloj_max / reloj_mediano).

    python bench/summarize_clocks.py --csv <gpu_clocks.csv> --bench-log <bench.log>
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from datetime import datetime
from pathlib import Path


def parse_csv(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        rd = csv.reader(fh)
        header = None
        for r in rd:
            r = [c.strip() for c in r]
            if not r:
                continue
            if header is None or r[0].startswith("timestamp"):
                header = [h.split(" [")[0] for h in r]
                continue
            d = dict(zip(header, r))
            if "clocks.current.sm" in d:  # nvidia-smi nombra así la columna de clocks.sm
                d["clocks.sm"] = d["clocks.current.sm"]
            try:
                d["_t"] = datetime.strptime(d["timestamp"].split(".")[0], "%Y/%m/%d %H:%M:%S")
            except (KeyError, ValueError):
                continue
            rows.append(d)
    return rows


def num(v):
    if v in (None, "", "[N/A]") or str(v).startswith("0x"):
        return None
    try:
        return float(re.sub(r"[^\d.]+", "", v))
    except ValueError:
        return None


def windows(log: Path, day: datetime) -> list[tuple[str, datetime, datetime]]:
    starts, out = {}, []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\[(\d\d:\d\d:\d\d)\] (START|END) (\S+)", line)
        if not m:
            continue
        t = datetime.combine(day.date(), datetime.strptime(m.group(1), "%H:%M:%S").time())
        if m.group(2) == "START":
            starts[m.group(3)] = t
        elif m.group(3) in starts:
            out.append((m.group(3), starts.pop(m.group(3)), t))
    return out


def summarize(rows: list[dict]) -> dict:
    def med(key):
        v = [x for x in (num(r.get(key)) for r in rows) if x is not None]
        return statistics.median(v) if v else None

    busy = [r for r in rows if (num(r.get("utilization.gpu")) or 0) >= 50]  # solo cuando la GPU trabaja
    base = busy or rows
    clk = [num(r.get("clocks.sm")) for r in base]
    clk = [c for c in clk if c]
    cmax = med("clocks.max.sm")
    reasons = {}
    for r in base:
        k = r.get("clocks_event_reasons.active") or r.get("clocks_throttle_reasons.active")
        if k:
            reasons[k] = reasons.get(k, 0) + 1
    out = {"samples": len(rows), "samples_busy": len(busy),
           "sm_clock_median_mhz": statistics.median(clk) if clk else None,
           "sm_clock_p10_mhz": sorted(clk)[len(clk) // 10] if clk else None,
           "sm_clock_max_mhz": cmax,
           "power_median_w": statistics.median([x for x in (num(r.get("power.draw")) for r in base) if x is not None] or [0]),
           "temp_median_c": statistics.median([x for x in (num(r.get("temperature.gpu")) for r in base) if x is not None] or [0]),
           "throttle_reason_bitmask_counts": reasons}
    if clk and cmax:
        out["mfu_correction_factor"] = cmax / statistics.median(clk)
        out["note"] = ("MFU al reloj medido = MFU (vs pico a reloj máx.) × mfu_correction_factor. "
                       "Bitmask de throttling según NVML (0x1 idle, 0x4 SW power cap, 0x20 SW thermal, ...).")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--bench-log", required=True)
    ap.add_argument("--out", default="results/bench_clocks.json")
    a = ap.parse_args(argv)
    rows = parse_csv(Path(a.csv))
    if not rows:
        raise SystemExit("registro de relojes vacío")
    res = {"type": "bench_clocks", "source": a.csv, "overall": summarize(rows), "per_bench": {}}
    for name, t0, t1 in windows(Path(a.bench_log), rows[0]["_t"]):
        seg = [r for r in rows if t0 <= r["_t"] <= t1]
        if seg:
            res["per_bench"][name] = {"start": t0.isoformat(), "end": t1.isoformat(), **summarize(seg)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v.get("sm_clock_median_mhz") for k, v in res["per_bench"].items()}, indent=1))


if __name__ == "__main__":
    main()
