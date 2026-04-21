"""Qwen3 text encoder for FLUX.2 Klein 4B only."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
from einops import rearrange
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.paths import flux2_models_dir

OUTPUT_LAYERS_QWEN3 = [9, 18, 27]
MAX_LENGTH = 512
_MIN_CC_FOR_QWEN3_FP8 = (8, 9)


def _cuda_device_index(device: str | torch.device) -> int:
    if isinstance(device, torch.device):
        return device.index if device.index is not None else 0
    if isinstance(device, str) and device.startswith("cuda:") and len(device) > 5:
        return int(device.split(":", 1)[1])
    return 0


def _resolve_transformers_path(model_spec: str, *, prefer_fp8: bool | None = None) -> str:
    if os.path.isdir(model_spec):
        return model_spec
    root = flux2_models_dir()
    tail = model_spec.rsplit("/", maxsplit=1)[-1]
    if prefer_fp8 is True:
        order = ("qwen3-4b-fp8", "text_encoder", "qwen3-4b", tail)
    elif prefer_fp8 is False:
        order = ("text_encoder", "qwen3-4b", "qwen3-4b-fp8", tail)
    else:
        order = ("text_encoder", "qwen3-4b", "qwen3-4b-fp8", tail)
    for sub in order:
        candidate = root / sub
        if candidate.is_dir():
            return str(candidate)
    return model_spec


def _fp8_qwen3_supported(device: str | torch.device) -> bool:
    if not torch.cuda.is_available():
        return False
    if isinstance(device, torch.device) and device.type != "cuda":
        return False
    if isinstance(device, str) and not device.startswith("cuda"):
        return False
    idx = _cuda_device_index(device)
    major, minor = torch.cuda.get_device_capability(idx)
    return (major, minor) >= _MIN_CC_FOR_QWEN3_FP8


def _resolve_qwen3_4b_model(device: str | torch.device) -> tuple[str, torch.dtype | None]:
    variant = "4B"
    override = os.environ.get("FLUX2_QWEN3_MODEL", "").strip()
    if override:
        torch_dtype = None if "-FP8" in override else torch.bfloat16
        return (
            _resolve_transformers_path(override, prefer_fp8="-FP8" in override),
            torch_dtype,
        )

    force_fp8 = os.environ.get("FLUX2_QWEN3_FP8", "").strip().lower()
    if force_fp8 in ("1", "true", "yes"):
        return (
            _resolve_transformers_path(f"Qwen/Qwen3-{variant}-FP8", prefer_fp8=True),
            None,
        )
    if force_fp8 in ("0", "false", "no") or not _fp8_qwen3_supported(device):
        return (
            _resolve_transformers_path(f"Qwen/Qwen3-{variant}", prefer_fp8=False),
            torch.bfloat16,
        )
    return (
        _resolve_transformers_path(f"Qwen/Qwen3-{variant}-FP8", prefer_fp8=True),
        None,
    )


class Qwen3Embedder(nn.Module):
    def __init__(
        self,
        model_spec: str,
        device: str | torch.device = "cuda",
        torch_dtype: torch.dtype | None = None,
    ):
        super().__init__()

        load_kwargs: dict[str, object] = {"device_map": str(device)}
        if torch_dtype is not None:
            load_kwargs["torch_dtype"] = torch_dtype
        self.model = AutoModelForCausalLM.from_pretrained(model_spec, **load_kwargs)

        self.tokenizer = AutoTokenizer.from_pretrained(model_spec)
        self.max_length = MAX_LENGTH

    @torch.no_grad()
    def forward(self, txt: list[str]):
        all_input_ids = []
        all_attention_masks = []

        for prompt in txt:
            messages = [{"role": "user", "content": prompt}]
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

            model_inputs = self.tokenizer(
                text,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
            )

            all_input_ids.append(model_inputs["input_ids"])
            all_attention_masks.append(model_inputs["attention_mask"])

        input_ids = torch.cat(all_input_ids, dim=0).to(self.model.device)
        attention_mask = torch.cat(all_attention_masks, dim=0).to(self.model.device)

        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )

        out = torch.stack([output.hidden_states[k] for k in OUTPUT_LAYERS_QWEN3], dim=1)
        return rearrange(out, "b c l d -> b l (c d)")


def load_text_encoder(device: str | torch.device = "cuda") -> Qwen3Embedder:
    model_spec, torch_dtype = _resolve_qwen3_4b_model(device)
    if model_spec.endswith("-FP8"):
        print(
            f"Loading text encoder {model_spec} (FP8). "
            "Requires GPU with compute capability >= 8.9 for this checkpoint."
        )
    else:
        print(
            f"Loading text encoder {model_spec} (bfloat16). "
            "Uses more VRAM than FP8; required on GPUs with compute capability < 8.9."
        )
    return Qwen3Embedder(model_spec=model_spec, device=device, torch_dtype=torch_dtype)
