"""PEFT LoRA helpers for custom Flux2 backbone."""

from __future__ import annotations

from typing import Any

from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn

from model.flux2 import Flux2

DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = ("qkv", "proj", "linear1", "linear2")


def lora_section(train_cfg: dict[str, Any]) -> dict[str, Any]:
    """Return the ``lora`` subsection from training config (may be empty)."""
    raw = train_cfg.get("lora")
    return raw if isinstance(raw, dict) else {}


def is_lora_enabled(train_cfg: dict[str, Any]) -> bool:
    """True if LoRA training is enabled."""
    return bool(lora_section(train_cfg).get("enabled", False))


def build_lora_config(lora: dict[str, Any]) -> LoraConfig:
    """Build ``LoraConfig`` from a ``train_config.json`` ``lora`` object."""
    target_modules = lora.get("target_modules")
    if not target_modules:
        target_modules = list(DEFAULT_LORA_TARGET_MODULES)
    if isinstance(target_modules, str):
        target_modules = [target_modules]

    bias = lora.get("bias", "none")
    if bias not in ("none", "all", "lora_only"):
        raise ValueError(f"lora.bias must be one of none|all|lora_only, got {bias!r}")

    init_lora_weights = lora.get("init_lora_weights", True)

    return LoraConfig(
        r=int(lora.get("r", 16)),
        lora_alpha=int(lora.get("lora_alpha", 32)),
        lora_dropout=float(lora.get("lora_dropout", 0.0)),
        target_modules=list(target_modules),
        bias=bias,
        init_lora_weights=init_lora_weights,
        task_type=None,
    )


def get_flux2_backbone(model: nn.Module) -> Flux2:
    """Return the underlying :class:`Flux2` (unwrap PEFT if needed)."""
    if isinstance(model, PeftModel):
        inner = model.base_model.model
        if not isinstance(inner, Flux2):
            raise TypeError(f"Expected Flux2 under PeftModel, got {type(inner)}")
        return inner
    if not isinstance(model, Flux2):
        raise TypeError(f"Expected Flux2 or PeftModel, got {type(model)}")
    return model


def apply_lora(model: Flux2, lora: dict[str, Any], rank: int) -> PeftModel:
    """Wrap ``model`` with PEFT LoRA. Freezes base weights except adapter."""
    peft_config = build_lora_config(lora)
    wrapped = get_peft_model(model, peft_config)
    if rank == 0:
        wrapped.print_trainable_parameters()
    return wrapped


def set_backbone_activation_checkpointing(model: nn.Module, enabled: bool) -> None:
    """Forward ``set_activation_checkpointing`` to the real :class:`Flux2`."""
    get_flux2_backbone(model).set_activation_checkpointing(enabled)


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Parameters with ``requires_grad`` (for DeepSpeed ``model_parameters``)."""
    return [p for p in model.parameters() if p.requires_grad]


def attach_lora_from_dir(base_model: Flux2, adapter_dir: str, is_trainable: bool = False) -> PeftModel:
    """Load a saved adapter directory onto a base :class:`Flux2` (inference or resume)."""
    return PeftModel.from_pretrained(
        base_model,
        adapter_dir,
        is_trainable=is_trainable,
    )
