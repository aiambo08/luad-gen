#!/usr/bin/env bash
# Pipeline post-entrenamiento (todo lo que necesita GPU), serializado y REANUDABLE.
#
#   bash scripts/run_post_training.sh [modelos...]      # por defecto: ldm flow dit gan
#   DRY_RUN=1 bash scripts/run_post_training.sh          # solo imprime los comandos
#   WAIT_QUEUE=0 ...                                      # no esperar a "QUEUE DONE" de la cola de entrenamiento
#   SKIP_DOWNSTREAM=1 ...                                 # omite la fase D (la más larga)
#   LUADGEN_CONFIG=configs/data_slide.yaml ...           # Etapa 4: split por lámina (caché, results/slide y
#                                                          samples_slide propios; sin galería)
#
# Fases (cada paso se salta si su salida ya existe; si un modelo falla se sigue con el siguiente):
#   0. esperar a que termine la cola de entrenamiento; copiar run_config.json junto al ckpt si falta
#   1. features D8 de train (Inception + Phikon) para --dcr-d8 (una vez, cacheadas)
#   A. por modelo: selección de CFG/pasos/truncación SOLO en val → muestreo final 200/clase (seed 0)
#      → evaluate.py contra test UNA vez (--dcr-d8, Inception + Phikon)
#   B. techo VAE: reconstrucciones test/val → evaluate.py contra test
#   C. por modelo: sintéticos extra para rebalancear (seed 1) → downstream.py (3 semillas)
#   D. galería: el mejor modelo según VAL (FID intra 5 oficiales de la selección) → luad-gen/gallery/
#   E. aggregate_results.py (también tras A, para tener tabla parcial pronto)
# Logs: C:/Users/niaib/luad_work/logs/post/{post.log, <paso>_<modelo>.log}
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd -W 2>/dev/null || pwd)   # ruta Windows (C:/...) para python -c
PY=C:/Users/niaib/luad_work/env/python.exe
W=C:/Users/niaib/luad_work
CK=$W/ckpt
S=$W/samples
LOG=$W/logs/post
RES=results
CACHE=$W/cache
GALLERY=${GALLERY:-1}
if [ -n "${LUADGEN_CONFIG:-}" ]; then   # rutas del config alternativo (p. ej. split por lámina)
  CACHE=$("$PY" -I -c "import sys; sys.path.insert(0, r'$ROOT/src'); from luadgen.utils.common import load_config as L; print(L(None)['paths']['cache'].replace(chr(92), '/'))")
  RES=$("$PY" -I -c "import sys; sys.path.insert(0, r'$ROOT/src'); from luadgen.utils.common import load_config as L; print(L(None)['paths']['results'].replace(chr(92), '/'))")
  TAG=$(basename "${LUADGEN_CONFIG%.yaml}")
  S=$W/samples_$TAG
  LOG=$W/logs/post_$TAG
  GALLERY=0
fi
mkdir -p "$LOG" "$S" "$RES"
MODELS=${*:-ldm flow dit gan}
DRY_RUN=${DRY_RUN:-0}
WAIT_QUEUE=${WAIT_QUEUE:-1}
SKIP_DOWNSTREAM=${SKIP_DOWNSTREAM:-0}

ckname() { case $1 in dit) echo dit_s2 ;; *) echo "$1" ;; esac; }   # = model.name de configs/*.yaml
kind() { case $1 in ldm*) echo ldm ;; flow*) echo flow ;; dit*) echo dit ;; gan*) echo gan ;; *) echo "${1%_v2}" ;; esac; }
# v2 (Etapa 2): dit_v2 → kind dit; Etapa 4: flow_v2_slide_f10 → kind flow (ckpt/resultados con su nombre)
# Dir de pesos para INFERENCIA: si el entrenamiento dejó un snapshot elegido en val (parada temprana de la
# GAN: {ckpt}/{name}/best/), se usa ese; si no, el checkpoint final.
ckdir() { local n; n=$(ckname "$1"); if [ -f "$CK/$n/best/config.json" ]; then echo "$CK/$n/best"; else echo "$CK/$n"; fi; }
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG/post.log"; }
run() {  # run <logname> <args...>  (python -I con el intérprete del entorno)
  local lg=$1; shift
  if [ "$DRY_RUN" = 1 ]; then echo "  \$ $PY -I $*"; return 0; fi
  local t0=$SECONDS
  "$PY" -I "$@" > "$LOG/$lg.log" 2>&1
  local rc=$?
  say "    $lg rc=$rc ($(( (SECONDS - t0) / 60 )) min)"
  return $rc
}

say "=== POST-TRAINING START (modelos: $MODELS; dry=$DRY_RUN) ==="

# ---------------------------------------------------------------- 0. esperar a la cola
if [ "$WAIT_QUEUE" = 1 ] && [ "$DRY_RUN" != 1 ]; then
  Q=$W/logs/queue/${QUEUE_LOG:-queue.log}   # Etapa 2: QUEUE_LOG=queue_v2.log
  until tail -n 1 "$Q" 2>/dev/null | grep -q "QUEUE DONE"; do sleep 60; done
  say "cola de entrenamiento terminada: $(tail -n 1 "$Q")"
fi
for m in $MODELS; do
  n=$(ckname "$m")
  if [ ! -f "$CK/$n/run_config.json" ] && [ -f "$W/logs/$n/run_config.json" ] && [ -d "$CK/$n" ]; then
    [ "$DRY_RUN" = 1 ] && echo "  \$ cp $W/logs/$n/run_config.json $CK/$n/" || cp "$W/logs/$n/run_config.json" "$CK/$n/run_config.json"
    say "copiado run_config.json → $CK/$n/"
  fi
done

# ---------------------------------------------------------------- 1. features D8 de train
if [ ! -f "$CACHE/feats/inception_train_d8.npy" ] || [ ! -f "$CACHE/feats/phikon_train_d8.npy" ] \
   || [ ! -f "$CACHE/feats/dinov2_train_d8.npy" ]; then
  say "fase 1: features D8 de train (Inception + Phikon + DINOv2-L, 8×13365 imágenes)"
  run d8_feats -c "
import sys; sys.path.insert(0, r'$ROOT/src')
from luadgen.eval import features as Fe
from luadgen.utils.common import gpu_lock, load_config
cfg = load_config(None); Fe.set_hf_home(cfg)
with gpu_lock('post_d8'):
    for ex in ('inception', 'phikon', 'dinov2'):
        f, _ = Fe.real_features(cfg, 'train', ex, 'cuda', dihedral8=True)
        print(ex, f.shape, flush=True)
" || say "  AVISO: D8 falló; evaluate.py lo reintentará"
fi
# 1a. (Etapa 4) suelo real-vs-real Inception + Phikon si no existe (en la Etapa 1 se calculó aparte)
if [ "$DRY_RUN" = 1 ] || [ ! -f "$RES/real_floor.json" ]; then
  say "fase 1a: suelo real Inception + Phikon (val vs test y train vs test)"
  run real_floor_main scripts/real_floor.py --domain phikon || say "  AVISO: suelo Inception/Phikon falló"
fi
# 1b. (v6.1) suelo real-vs-real en el espacio DINOv2-L; se fusiona en results/real_floor.json
if [ "$DRY_RUN" = 1 ] || ! "$PY" -I -c "import json,sys; sys.exit(0 if 'dinov2' in json.load(open(sys.argv[1]))['spaces'] else 1)" "$RES/real_floor.json" 2>/dev/null; then
  say "fase 1b: suelo real DINOv2 (val vs test: n completo y 200/clase)"
  run real_floor_dinov2 scripts/real_floor.py --no-inception --domain dinov2 || say "  AVISO: suelo DINOv2 falló"
fi

# ---------------------------------------------------------------- A. selección (val) → muestreo → evaluación (test)
for m in $MODELS; do
  n=$(ckname "$m")
  if [ ! -f "$CK/$n/config.json" ]; then say "[$n] SIN checkpoint en $CK/$n → se omite"; continue; fi
  say "[$n] fase A (pesos: $(ckdir "$m"))"
  if [ ! -f "$RES/selection_$n.json" ]; then
    run "select_$n" scripts/select_on_val.py --model "$(kind "$m")" --ckpt "$(ckdir "$m")" --name "$n" \
      || { say "[$n] FALLO selección → siguiente modelo"; continue; }
  fi
  if [ "$DRY_RUN" = 1 ] && [ ! -f "$RES/selection_$n.json" ]; then CHOSEN="<config elegida en val>"
  else CHOSEN=$("$PY" -I -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['chosen_cli']))" "$RES/selection_$n.json"); fi
  say "[$n] config elegida (val): $CHOSEN"
  if [ ! -f "$S/$n/sampling_profile.json" ]; then
    # shellcheck disable=SC2086
    run "sample_$n" scripts/sample.py --model "$(kind "$m")" --ckpt "$(ckdir "$m")" --n-per-class 200 --seed 0 \
      --out "$S/$n" $CHOSEN || { say "[$n] FALLO muestreo → siguiente modelo"; continue; }
  fi
  if [ ! -f "$RES/$n.json" ]; then
    run "eval_$n" scripts/evaluate.py --syn "$S/$n" --real-split test --model-name "$n" \
      --out "$RES/$n.json" --dcr-d8 || say "[$n] FALLO evaluación"
  fi
done
run aggregate_A scripts/aggregate_results.py || true

# ---------------------------------------------------------------- B. techo VAE
if [ ! -f "$RES/vae_recon_stats.json" ]; then
  say "fase B: reconstrucciones VAE"
  run vae_recon scripts/vae_recon_ceiling.py --out-root "$S" || say "FALLO vae_recon"
fi
for sp in test val; do
  if [ -d "$S/vae_recon_$sp" ] && [ ! -f "$RES/vae_recon_$sp.json" ] || [ "$DRY_RUN" = 1 ]; then
    run "eval_vae_recon_$sp" scripts/evaluate.py --syn "$S/vae_recon_$sp" --real-split test \
      --model-name "vae_recon_$sp" --out "$RES/vae_recon_$sp.json" --dcr-d8 || say "FALLO eval vae_recon_$sp"
  fi
done

# ---------------------------------------------------------------- C. downstream
if [ "$SKIP_DOWNSTREAM" != 1 ]; then
  # sintéticos necesarios por clase para rebalancear a la clase mayoritaria de train (modo rebalance)
  NEED=$("$PY" -I -c "
import pandas as pd
c = pd.read_csv(r'$CACHE/patches/train_meta.csv')['label_name'].value_counts()
print(' '.join(f'{k}:{int(c.max()-v)}' for k, v in c.items() if c.max() - v > 0))")
  say "fase C: sintéticos por clase para rebalancear: $NEED"
  for m in $MODELS; do
    n=$(ckname "$m")
    [ -f "$RES/selection_$n.json" ] || [ "$DRY_RUN" = 1 ] || continue
    if [ ! -f "$S/${n}_ds/.done" ]; then
      if [ "$DRY_RUN" = 1 ] && [ ! -f "$RES/selection_$n.json" ]; then CHOSEN="<config elegida en val>"
      else CHOSEN=$("$PY" -I -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['chosen_cli']))" "$RES/selection_$n.json"); fi
      ok=1
      for kv in $NEED; do
        cls=${kv%%:*}; cnt=${kv##*:}
        # shellcheck disable=SC2086
        run "sample_ds_${n}_$cls" scripts/sample.py --model "$(kind "$m")" --ckpt "$(ckdir "$m")" --classes "$cls" \
          --n-per-class "$cnt" --seed 1 --out "$S/${n}_ds" $CHOSEN || ok=0
      done
      if [ $ok = 1 ] && [ "$DRY_RUN" != 1 ]; then touch "$S/${n}_ds/.done"; fi
      [ $ok = 1 ] || { say "[$n] FALLO sintéticos downstream → siguiente"; continue; }
    fi
    if [ ! -f "$RES/downstream_$n.json" ]; then
      run "downstream_$n" scripts/downstream.py --syn "$S/${n}_ds" --model-name "$n" --mode rebalance \
        || say "[$n] FALLO downstream"
    fi
  done
fi

# ---------------------------------------------------------------- D. galería (mejor modelo según VAL)
# Entre TODOS los modelos con selección en results/ (v1 y v2), no solo los de esta ejecución.
BEST=$("$PY" -I -c "
import glob, json, os, sys
best = None
for f in sorted(glob.glob(os.path.join(sys.argv[1], 'selection_*.json'))):
    if f.endswith('.partial.json'): continue
    s = json.load(open(f))
    v = s.get('chosen_val_fid_intra_official')
    if v is not None and (best is None or v < best[1]): best = (s['name'], v)
print(best[0] if best else '')" "$RES")
if [ "$GALLERY" = 1 ] && [ -n "$BEST" ] && [ -d "$S/$BEST" ] && [ ! -f "gallery/$BEST/.done" ]; then
  say "fase D: galería ← $BEST (mejor FID intra 5 oficiales en VAL)"
  run "gallery_$BEST" -c "
import json, shutil, sys
from pathlib import Path
from PIL import Image
src, dst, sel = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
n = 0
for d in sorted(p for p in src.iterdir() if p.is_dir()):
    (dst / d.name).mkdir(parents=True, exist_ok=True)
    for f in sorted(d.glob('*.png')):
        with Image.open(f) as im:   # recompresión PNG sin pérdida (mismos píxeles, menos MB en OneDrive)
            im.save(dst / d.name / f.name, optimize=True, compress_level=9)
        n += 1
shutil.copy(src / 'sampling_profile.json', dst / 'sampling_profile.json')
s = json.load(open(sel))
(dst / 'selection.json').write_text(json.dumps({'model': s['name'], 'chosen': s['chosen'],
    'criterion': s['protocol']['criterion'], 'val_fid_intra_official': s['chosen_val_fid_intra_official']}, indent=1))
print(n, 'imagenes', sum(p.stat().st_size for p in dst.rglob('*.png')) / 2**20, 'MB')
(dst / '.done').write_text('ok')
" "$S/$BEST" "gallery/$BEST" "$RES/selection_$BEST.json" || say "FALLO galería"
fi

# ---------------------------------------------------------------- E. tabla final
run aggregate_final scripts/aggregate_results.py || true
say "=== POST-TRAINING DONE ==="
