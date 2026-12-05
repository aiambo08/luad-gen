"""Utilidades comunes de los benchmarks GPU (muestreo, paso de entrenamiento, figuras).

- `device_lock(dev)`: `gpu_lock` solo si el device es CUDA (los smoke tests en CPU no esperan
  al cerrojo de la GPU ni la tocan).
- `CudaTimer`: cronometraje con sincronización (CUDA) o perf_counter (CPU).
- `count_flops(fn)`: FLOPs con `torch.utils.flop_counter.FlopCounterMode` (cuenta matmul/conv/
  SDPA; ignora elementwise, normalizaciones y softmax → cota inferior del trabajo real).
- `gpu_peak()`: picos teóricos de la GPU derivados de propiedades medidas (nº SMs y reloj máximo
  de nvidia-smi) y de la arquitectura (supuestos documentados en el propio JSON).
- `profile_top_kernels(...)`: traza `torch.profiler` (schedule wait/warmup/active) → tabla top-k
  por tiempo de device + chrome trace (fichero pesado, fuera de OneDrive).
- Estilo de figuras coherente con bench/bench_tiling.py (constantes copiadas para no importar
  numba ni el pipeline de datos).
"""
from __future__ import annotations

import contextlib
import json
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from luadgen.utils.common import gpu_lock  # noqa: E402

HEAVY_DIR = Path("C:/Users/niaib/luad_work/bench")  # trazas chrome (pesadas) fuera de OneDrive
CKPT_DIR = Path("C:/Users/niaib/luad_work/ckpt")

# Estilo (idéntico a bench_tiling.py)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
C4, C5 = "#8a5cd1", "#c9a227"
MODEL_COLORS = {"ldm": C1, "flow": C2, "dit": C3, "gan": C4}


def style_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# ----------------------------------------------------------------------------- device
def pick_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        print("[bench] CUDA no disponible → CPU (solo smoke test; los números no son válidos)")
        return torch.device("cpu")
    return torch.device(name)


def device_lock(dev: torch.device, owner: str):
    return gpu_lock(owner) if dev.type == "cuda" else contextlib.nullcontext()


def sync(dev: torch.device | None = None):
    if (dev is None or dev.type == "cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def reset_peak(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_gb(dev: torch.device) -> float | None:
    return torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else None


def timed(fn, reps: int, dev: torch.device) -> dict:
    """Ejecuta fn() `reps` veces (ya calentado fuera) → tiempos por repetición (s)."""
    ts = []
    for _ in range(reps):
        sync(dev)
        t0 = time.perf_counter()
        fn()
        sync(dev)
        ts.append(time.perf_counter() - t0)
    return {"times_s": ts, "mean_s": statistics.fmean(ts),
            "std_s": statistics.stdev(ts) if len(ts) > 1 else 0.0, "min_s": min(ts)}


def is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


# ----------------------------------------------------------------------------- FLOPs
def count_flops(fn) -> int:
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as fc:
        fn()
    return int(fc.get_total_flops())


def gpu_peak(dev: torch.device) -> dict:
    """Picos teóricos. Derivados de medidas (SMs de torch, reloj máx. de nvidia-smi) + supuestos
    de arquitectura Ada (AD107) explicitados; no son una medida."""
    if dev.type != "cuda":
        return {"note": "CPU: sin pico de referencia"}
    props = torch.cuda.get_device_properties(dev)
    sms = props.multi_processor_count
    clk_mhz = None
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20, check=True).stdout
            clk_mhz = float(out.strip().splitlines()[0])
        except Exception:  # pragma: no cover
            clk_mhz = None
    res = {"gpu": props.name, "sm_count": sms, "sm_clock_max_mhz": clk_mhz,
           "compute_capability": f"{props.major}.{props.minor}",
           "vram_total_gb": round(props.total_memory / 2**30, 2)}
    if clk_mhz:
        hz = clk_mhz * 1e6
        res["peak_fp32_tflops"] = round(2 * 128 * sms * hz / 1e12, 2)
        res["peak_bf16_tensor_fp32acc_tflops"] = round(512 * sms * hz / 1e12, 2)
        res["assumptions"] = (
            "FP32: 128 lanes FP32/SM × 2 FLOP (FMA) × reloj máx. SM (nvidia-smi). "
            "BF16 tensor denso con acumulación FP32: 512 FLOP/clk/SM, valor inferido del whitepaper "
            "NVIDIA Ada (RTX 4090: 165 TFLOPS con 128 SMs a 2.52 GHz) — SUPUESTO, verificar. "
            "El reloj sostenido de un portátil (límite de TGP/temperatura) suele ser menor que el máximo, "
            "así que la utilización calculada es conservadora.")
    return res


# ----------------------------------------------------------------------------- profiler
def profile_top_kernels(step_fn, dev: torch.device, trace_path: Path | None, top: int = 15,
                        wait: int = 1, warmup: int = 2, active: int = 3) -> dict:
    """Perfila `step_fn` con torch.profiler y devuelve top-k operaciones por tiempo de device."""
    from torch.profiler import ProfilerActivity, profile, schedule

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev.type == "cuda" else [])
    with profile(activities=acts, schedule=schedule(wait=wait, warmup=warmup, active=active),
                 record_shapes=False, profile_memory=False, with_stack=False) as prof:
        for _ in range(wait + warmup + active):
            step_fn()
            sync(dev)
            prof.step()
    ka_all = prof.key_averages()
    ka = [e for e in ka_all if not e.key.startswith("ProfilerStep")]  # envoltorio, no trabajo
    use_dev = dev.type == "cuda"

    def dev_t(e):  # µs; nombres cambiaron entre versiones (cuda → device)
        for a in ("self_device_time_total", "self_cuda_time_total"):
            if hasattr(e, a):
                return float(getattr(e, a))
        return 0.0

    key = dev_t if use_dev else (lambda e: float(e.self_cpu_time_total))
    rows = sorted(ka, key=key, reverse=True)
    total = sum(key(e) for e in ka) or 1.0
    top_rows = [{"name": e.key, "calls": int(e.count), "self_time_ms": round(key(e) / 1000 / active, 3),
                 "pct": round(100 * key(e) / total, 2)} for e in rows[:top]]
    sort_by = "self_cuda_time_total" if use_dev else "self_cpu_time_total"
    try:
        table = ka_all.table(sort_by=sort_by, row_limit=top)
    except Exception:  # pragma: no cover
        table = ka_all.table(sort_by="self_device_time_total" if use_dev else "self_cpu_time_total",
                             row_limit=top)
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(trace_path))
    return {"time_basis": "device (self)" if use_dev else "cpu (self)",
            "per_step_ms_basis": f"tiempo / {active} pasos activos", "top": top_rows,
            "table": table, "trace": str(trace_path) if trace_path else None}


# ----------------------------------------------------------------------------- env
def env_info(dev: torch.device) -> dict:
    from luadgen.models.train_utils import triton_available

    info = {"torch": torch.__version__, "cuda": torch.version.cuda, "platform": platform.platform(),
            "python": platform.python_version(), "device": str(dev), "triton": triton_available(),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if dev.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(dev)
        info["peak"] = gpu_peak(dev)
    return info


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def default_ckpt(kind: str) -> str | None:
    """Checkpoint por defecto de cada modelo si existe (si no, pesos aleatorios: la velocidad no
    depende de los pesos)."""
    names = {"ldm": "ldm", "flow": "flow", "dit": "dit_s2", "gan": "gan"}
    d = CKPT_DIR / names[kind]
    return str(d) if (d / "config.json").exists() and (d / "ema.safetensors").exists() else None
