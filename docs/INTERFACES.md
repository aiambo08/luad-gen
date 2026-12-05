# Contratos de interfaz entre módulos (fuente de verdad para todos los agentes)

Paquete: `src/luadgen` (instalable con `pip install -e .`). Python 3.11, PyTorch cu128.
Intérprete: `C:/Users/niaib/luad_work/env/python.exe`. Config: `configs/default.yaml`.
Utilidades comunes en `luadgen.utils.common`: `load_config(path)`, `seed_everything(seed)`,
`get_logger(name)`, `Timer`, `CLASSES`, `OFFICIAL`.

## Índices de clase del modelo
`0 lepidic · 1 acinar · 2 papillary · 3 micropapillary · 4 solid · 5 cribriform`
(máscara ANORAK → clase vía `mask_label_map` en config; nunca hardcodear).

## 1. Datos (`luadgen.data`) — agente Data/HPC
Salida en `{cache}/patches/`:
- `{split}_images.npy` — uint8 `(N,256,256,3)` (memmap-able), split ∈ {train,val,test}.
- `{split}_meta.csv` — columnas: `idx,case_id,src_file,x,y,label,label_name,purity,tissue_frac,blur_var`
  (+ `coverage`). `case_id` = DaNNN = **índice de tile dentro de la WSI (proxy)**, NO ID de paciente.
  `x,y` en píxeles nativos (ventana 281 px a 0.456 µm/px → resize a 256 px a 0.5 µm/px).
  `purity` = dominancia sobre píxeles anotados; `coverage` = anotados / ventana.
- `splits.json` — casos por split + hash SHA256 de las listas (casos disjuntos garantizado).
- `stats.json` — nº parches por clase/split, tiempos de cada fase.
API: `luadgen.data.dataset.PatchDataset(split, cache_dir, transform=None)` → `(uint8 HWC→float CHW [-1,1], label)`.
Latentes en `{cache}/latents/{split}_latents.npy` float16 `(N*T,4,32,32)` + `{split}_latent_labels.npy` int64,
T = 8 si dihedral_aug. Orden de filas sample-first: `row = i*8 + k`, `k = rot*2 + flip` (rot ∈0..3, flip ∈{0,1}).
Cada transformación se codifica desde la imagen transformada (rot/flip en latente NO es equivalente: err. rel. 0.71–1.02).
Latentes = media posterior × 0.18215, después normalizados por canal con estadísticas de train (guardadas en config.json
de cada checkpoint y deshechas antes del decode). Script: `scripts/encode_latents.py`.

## 2. Modelos (`luadgen.models`) — agentes Gen-Model
Cada generador implementa `luadgen.models.base.Generator`:
```python
class Generator(nn.Module):
    name: str
    @torch.no_grad()
    def sample(self, labels: LongTensor, steps: int | None = None, cfg: float = 1.0,
               generator: torch.Generator | None = None) -> torch.Tensor: ...
        # devuelve uint8 (N,3,256,256) en CPU
    @classmethod
    def from_checkpoint(cls, path: str, device) -> "Generator": ...
```
Checkpoints: `{ckpt}/{model_name}/ema.safetensors` + `config.json` (sin pickle).
Entrenamiento: `scripts/train_{ldm,flow,dit,gan}.py --config configs/{model}.yaml`.
Cada script registra en `{logs}/{model}/metrics.jsonl`: step, loss, lr, img/s train, VRAM pico, tiempo.

## 3. Muestreo — `scripts/sample.py --model M --ckpt P --n-per-class 200 --steps S --out DIR`
Escribe `DIR/{class_name}/{i:04d}.png` y `DIR/sampling_profile.json` (img/s, VRAM pico, steps, batch).

## 4. Evaluación (`luadgen.eval`) — agente Eval
`scripts/evaluate.py --syn DIR --real-split test --out results/{model}.json`
- Features Inception (clean-fid) cacheadas por split real en `{cache}/feats/`.
- Por clase y global: FID, KID, precision, recall, density, coverage (k=5), DCR relativo,
  accuracy del clasificador de patrones sobre sintéticos.
- `scripts/downstream.py`: clasificador (ResNet18/ConvNeXt-T) real vs real+sintético; F1 macro, recall por clase.

## 5. Benchmarks HPC — `bench/` → `results/bench_*.json` + figuras en `report/figures/`.

## Reglas
- Semilla fija; `torch.backends.cudnn.benchmark=True` solo en train; determinismo documentado.
- Nada de `pickle`/`torch.load` sin `weights_only=True`. Pesos en safetensors.
- Un solo proceso usa la GPU a la vez: **toda sección CUDA va dentro de
  `with luadgen.utils.common.gpu_lock("owner"):`** (cerrojo inter-proceso + `set_per_process_memory_fraction(0.92)`
  para que un exceso de VRAM dé OOM en vez de desbordarse a memoria compartida WDDM, que ralentiza ×50).
- No escribir datos pesados (>50 MB) dentro de OneDrive.
