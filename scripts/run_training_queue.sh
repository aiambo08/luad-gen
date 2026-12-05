#!/usr/bin/env bash
# Cola secuencial de entrenamientos (una sola GPU). Mismo presupuesto de reloj por modelo.
# Uso: bash scripts/run_training_queue.sh [MINUTOS] [modelos...]   (por defecto 150, ldm flow dit)
# Etapa 2: modelos dit_v2 flow_v2 (MINUTOS) y gan_v2 (fine-tune LeCam, SIEMPRE 38 min, pre-registrado).
# QUEUE_LOG=nombre → log de la cola en logs/queue/<nombre> (def. queue.log; la v2 usa queue_v2.log para
# no confundir el "QUEUE DONE" antiguo de la Etapa 1).
set -u
cd "$(dirname "$0")/.."
PY=C:/Users/niaib/luad_work/env/python.exe
LOG=C:/Users/niaib/luad_work/logs/queue
QLOG=$LOG/${QUEUE_LOG:-queue.log}
mkdir -p "$LOG" C:/Users/niaib/luad_work/tmp/ind C:/Users/niaib/luad_work/tmp/trc
export TORCHINDUCTOR_CACHE_DIR='C:\Users\niaib\luad_work\tmp\ind' TRITON_CACHE_DIR='C:\Users\niaib\luad_work\tmp\trc'
MIN=${1:-150}; shift || true
MODELS=${*:-ldm flow dit}
for m in $MODELS; do
  mm=$MIN
  case $m in
    ldm)     cmd="scripts/train_ldm.py  --config configs/ldm.yaml" ;;
    flow)    cmd="scripts/train_flow.py --config configs/flow.yaml" ;;
    dit)     cmd="scripts/train_dit.py  --config configs/dit.yaml" ;;
    gan)     cmd="scripts/train_gan.py  --config configs/gan.yaml" ;;
    flow_v2) cmd="scripts/train_flow.py --config configs/flow_v2.yaml" ;;
    dit_v2)  cmd="scripts/train_dit.py  --config configs/dit_v2.yaml" ;;
    gan_v2)  cmd="scripts/train_gan.py  --config configs/gan_v2.yaml"; mm=38 ;;
    flow_v2_slide|flow_v2_slide_f10|flow_v2_slide_f25|flow_v2_slide_f50)   # Etapa 4 (split por lámina)
             cmd="scripts/train_flow.py --config configs/$m.yaml" ;;
    *) echo "modelo desconocido $m"; continue ;;
  esac
  echo "[$(date +%H:%M:%S)] START $m ($mm min)" | tee -a "$QLOG"
  $PY -I $cmd --max-minutes "$mm" > "$LOG/$m.out" 2>&1; rc=$?   # capturar ANTES de $(date): si no, rc=0 siempre
  echo "[$(date +%H:%M:%S)] END $m rc=$rc" | tee -a "$QLOG"
done
echo "[$(date +%H:%M:%S)] QUEUE DONE" | tee -a "$QLOG"
