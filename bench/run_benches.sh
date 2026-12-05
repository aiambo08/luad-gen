#!/usr/bin/env bash
# Benchmarks GPU de profiling (15 % de la nota) tras la cola de entrenamiento.
# Orden: paso de entrenamiento → muestreo (4 modelos) → figuras + tabla resumen → relojes.
# Duración ESTIMADA (no medida; a partir del throughput real del LDM, ~256 img/s fwd+bwd a B=64):
#   bench_train_step ≈ 8–12 min · bench_sampling (grid quick) ≈ 18–25 min · total ≈ 30–40 min GPU
#   (+ compilación de torch.compile la 1.ª vez: ~1 min por modelo y modo).
# v6.1: torch.compile disponible (triton-windows 3.7.1 emparejado con torch 2.11; cachés en rutas
#   CORTAS fuera de OneDrive por el límite de 260 caracteres de Windows) y registro de nvidia-smi
#   cada 500 ms durante todo el bloque → results/bench_clocks.json (reloj SM real, potencia,
#   throttling) para dar el MFU al reloj máximo y al reloj medido.
# Espera a "QUEUE DONE" en la cola de entrenamiento para no robarle la GPU entre dos modelos
# (NO_WAIT=1 lo desactiva). Toda sección CUDA va además dentro de gpu_lock.
# Uso:  bash bench/run_benches.sh            |   NO_WAIT=1 bash bench/run_benches.sh
set -u
cd "$(dirname "$0")/.."
PY=C:/Users/niaib/luad_work/env/python.exe
LOG=C:/Users/niaib/luad_work/logs/bench
QLOG=C:/Users/niaib/luad_work/logs/queue/queue.log
mkdir -p "$LOG" C:/Users/niaib/luad_work/tmp/ind C:/Users/niaib/luad_work/tmp/trc
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR='C:\Users\niaib\luad_work\tmp\ind' TRITON_CACHE_DIR='C:\Users\niaib\luad_work\tmp\trc'

if [ "${NO_WAIT:-0}" != "1" ]; then
  until grep -q "QUEUE DONE" "$QLOG" 2>/dev/null; do sleep 60; done
fi

# registro limpio de esta ejecución (los tramos START/END se cruzan con el CSV de relojes)
[ -f "$LOG/bench.log" ] && mv "$LOG/bench.log" "$LOG/bench_$(date +%Y%m%d_%H%M%S).log.prev"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.max.sm,power.draw,temperature.gpu,clocks_event_reasons.active,utilization.gpu,memory.used \
  --format=csv -lms 500 > "$LOG/gpu_clocks.csv" 2>/dev/null &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT

echo "[$(date +%H:%M:%S)] START bench_train_step" | tee -a "$LOG/bench.log"
$PY -I bench/bench_train_step.py > "$LOG/train_step.out" 2>&1; rc=$?
echo "[$(date +%H:%M:%S)] END bench_train_step rc=$rc" | tee -a "$LOG/bench.log"

echo "[$(date +%H:%M:%S)] START bench_sampling" | tee -a "$LOG/bench.log"
$PY -I bench/bench_sampling.py --grid quick > "$LOG/sampling.out" 2>&1; rc=$?
echo "[$(date +%H:%M:%S)] END bench_sampling rc=$rc" | tee -a "$LOG/bench.log"

kill $SMI 2>/dev/null
$PY -I bench/summarize_clocks.py --csv "$LOG/gpu_clocks.csv" --bench-log "$LOG/bench.log" \
  --out results/bench_clocks.json > "$LOG/clocks.out" 2>&1
echo "[$(date +%H:%M:%S)] clocks rc=$? (results/bench_clocks.json)" | tee -a "$LOG/bench.log"

$PY -I bench/plot_benches.py > "$LOG/plot.out" 2>&1; rc=$?
echo "[$(date +%H:%M:%S)] BENCH DONE rc=$rc (results/bench_*.json, results/bench_gpu_summary.md, report/figures/bench_{sampling_speed,train_opt}.png)" | tee -a "$LOG/bench.log"
