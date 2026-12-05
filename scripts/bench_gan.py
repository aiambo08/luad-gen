"""Throughput de inferencia de la GAN (1 forward por imagen) → results/bench_gan_sampling.json.

  C:/Users/niaib/luad_work/env/python.exe scripts/bench_gan.py [--ckpt C:/Users/niaib/luad_work/ckpt/gan]

Sin --ckpt usa un G con pesos aleatorios del tamaño de configs/gan.yaml (el coste no depende de
los pesos). Mide, por batch y dtype: img/s solo GPU (tensor float en GPU) y img/s según contrato
(`sample()` → uint8 en CPU), VRAM pico. Warm-up (cudnn autotune) fuera del cronómetro.
Toda la sección GPU va dentro de gpu_lock("gan_bench").
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from luadgen.models.gan import GANGenerator  # noqa: E402
from luadgen.models.gan.trainer import ckpt_config  # noqa: E402
from luadgen.utils.common import gpu_lock, load_config  # noqa: E402


def bench(gen: GANGenerator, batch: int, n_iter: int, contract: bool) -> float:
    labels = torch.arange(batch) % gen.num_classes
    g = torch.Generator(device="cuda").manual_seed(0)
    for _ in range(3):
        gen.sample(labels, generator=g) if contract else gen.generate(labels, g)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        out = gen.sample(labels, generator=g) if contract else gen.generate(labels, g)
    torch.cuda.synchronize()
    del out
    return batch * n_iter / (time.perf_counter() - t0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "gan.yaml"))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--batches", type=int, nargs="+", default=[64, 128])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "results" / "bench_gan_sampling.json"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    with gpu_lock("gan_bench"):
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if a.ckpt:
            gen = GANGenerator.from_checkpoint(a.ckpt, "cuda")
        else:
            gen = GANGenerator.from_config(ckpt_config(cfg, 0, 0), "cuda").eval().fuse()
            gen.net.to(memory_format=torch.channels_last)
        rows = []
        for dtype in ("bf16", "fp32"):
            gen.amp_dtype = torch.bfloat16 if dtype == "bf16" else None
            for b in a.batches:
                gen.max_batch = b
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    gpu_only = bench(gen, b, a.iters, contract=False)
                    contract = bench(gen, b, a.iters, contract=True)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    r = {"dtype": dtype, "batch": b, "oom": True}
                    print(r, flush=True)
                    rows.append(r)
                    continue
                r = {"dtype": dtype, "batch": b, "img_s_gpu": round(gpu_only, 1),
                     "img_s_uint8_cpu": round(contract, 1),
                     "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
                print(r, flush=True)
                rows.append(r)
        prof = {"model": "gan", "ckpt": a.ckpt, "params_G": sum(p.numel() for p in gen.net.parameters()),
                "steps": 1, "spectral_norm_fused": gen.fused, "channels_last": True,
                "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "results": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(prof, indent=2), encoding="utf-8")
    print(json.dumps(prof, indent=2))
    return prof


if __name__ == "__main__":
    main()
