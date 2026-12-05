"""Registro de generadores con imports perezosos (evita importar diffusers/torch de más).

Añadir un modelo nuevo (p.ej. la GAN de otro agente):
    from luadgen.models import register
    register("gan", "luadgen.models.gan", "GANGenerator")
o editar `_REGISTRY` abajo. La clase debe implementar `luadgen.models.base.Generator`.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

_REGISTRY: dict[str, tuple[str, str]] = {
    "ldm": ("luadgen.models.unet_ddpm", "LDMGenerator"),
    "flow": ("luadgen.models.unet_flow", "FlowUNetGenerator"),
    "dit": ("luadgen.models.dit", "DiTGenerator"),
    # Agente GAN: ajustar módulo/clase si difieren.
    "gan": ("luadgen.models.gan", "GANGenerator"),
}


def register(name: str, module: str, cls_name: str) -> None:
    _REGISTRY[name] = (module, cls_name)


def available() -> list[str]:
    return sorted(_REGISTRY)


def get_generator_class(name: str):
    if name not in _REGISTRY:
        raise KeyError(f"modelo '{name}' no registrado; disponibles: {available()}")
    mod, cls = _REGISTRY[name]
    return getattr(importlib.import_module(mod), cls)


def kind_from_checkpoint(path: str) -> str | None:
    p = Path(path)
    cfg = (p if p.is_dir() else p.parent) / "config.json"
    if cfg.exists():
        return json.loads(cfg.read_text(encoding="utf-8")).get("kind")
    return None


def load_generator(ckpt: str, device="cuda", model: str | None = None):
    """Carga un Generator desde `{ckpt}/{name}` (kind inferido de config.json si no se da)."""
    model = model or kind_from_checkpoint(ckpt)
    if model is None:
        raise ValueError("No se pudo inferir el tipo de modelo; pasa model=...")
    return get_generator_class(model).from_checkpoint(ckpt, device)
