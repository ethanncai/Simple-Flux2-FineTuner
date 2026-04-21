"""Load FLUX.2 Klein 4B flow checkpoint, Qwen3 text encoder, and VAE."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import huggingface_hub
import torch
from safetensors.torch import load_file as load_sft

from model.flux2 import Flux2, Klein4BParams
from utils.paths import flux2_models_dir
from vae.autoencoder import AutoEncoder, AutoEncoderParams

FLOW_REPO_ID = "black-forest-labs/FLUX.2-klein-4B"
FLOW_FILENAME = "flux-2-klein-4b.safetensors"
FLOW_WEIGHT_ENV = "KLEIN_4B_MODEL_PATH"
FINETUNED_FLOW_ENV = "KLEIN_4B_FINETUNED_PATH"

AE_REPO_ID = "black-forest-labs/FLUX.2-dev"
AE_FILENAME = "ae.safetensors"

# Klein 4B distilled: do not change for correct sampling.
REQUIRED_NUM_STEPS = 4
REQUIRED_GUIDANCE = 1.0


def resolve_flow_weight_path(checkpoint_path: str | None = None) -> str:
    """Resolve path to flow safetensors (finetuned, env, local, or Hub)."""
    if checkpoint_path is not None and str(checkpoint_path).strip():
        p = Path(checkpoint_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"flow checkpoint not found: {p}")
        return str(p)

    finetuned = os.environ.get(FINETUNED_FLOW_ENV, "").strip()
    if finetuned:
        if not os.path.isfile(finetuned):
            raise FileNotFoundError(f"{FINETUNED_FLOW_ENV}={finetuned!r} is not a file")
        return finetuned

    if FLOW_WEIGHT_ENV in os.environ:
        weight_path = os.environ[FLOW_WEIGHT_ENV]
        if not os.path.isfile(weight_path):
            raise FileNotFoundError(f"{FLOW_WEIGHT_ENV}={weight_path!r} is not a file")
        return weight_path

    local_flow = os.path.join(os.fspath(flux2_models_dir()), FLOW_FILENAME)
    if os.path.isfile(local_flow):
        return local_flow

    try:
        return huggingface_hub.hf_hub_download(
            repo_id=FLOW_REPO_ID,
            filename=FLOW_FILENAME,
            repo_type="model",
        )
    except huggingface_hub.errors.RepositoryNotFoundError:
        print(
            f"Failed to access the model repository {FLOW_REPO_ID}. "
            "Check network and Hugging Face access. Stopping."
        )
        sys.exit(1)


def load_flow_model(
    debug_mode: bool = False,
    device: str | torch.device = "cuda",
    checkpoint_path: str | None = None,
    weight_dtype: torch.dtype = torch.bfloat16,
    init_from_meta: bool = True,
    lora_path: str | Path | None = None,
    lora_trainable: bool = False,
) -> torch.nn.Module:
    """Load FLUX.2 Klein 4B weights.

    Args:
        debug_mode: Tiny depth for smoke tests.
        device: Target device.
        checkpoint_path: Optional path to ``.safetensors``; overrides env and defaults.
        weight_dtype: Parameter dtype (bf16 inference, fp16 training).
        init_from_meta: If True, materialize from meta (saves VRAM at load). If False,
            build on CPU then load (used before DeepSpeed).
        lora_path: Optional directory with PEFT adapter (``adapter_config.json`` +
            ``adapter_model.safetensors``). Loaded after base weights.
        lora_trainable: Passed to ``PeftModel.from_pretrained`` (training resumes).
    """
    params = Klein4BParams()

    if debug_mode:
        params.depth = 1
        params.depth_single_blocks = 1
        with torch.device(device):
            model = Flux2(params).to(dtype=weight_dtype)
        if lora_path is not None and str(lora_path).strip():
            raise ValueError("lora_path is not supported when debug_mode=True")
        return model

    weight_path = resolve_flow_weight_path(checkpoint_path)

    if init_from_meta:
        with torch.device("meta"):
            model = Flux2(params).to(weight_dtype)
        print(f"Loading {weight_path} for the FLUX.2 weights")
        sd = load_sft(weight_path, device=str(device))
        model.load_state_dict(sd, strict=True, assign=True)
        model = model.to(device)
    else:
        model = Flux2(params).to(dtype=weight_dtype)
        print(f"Loading {weight_path} for the FLUX.2 weights")
        sd = load_sft(weight_path, device="cpu")
        model.load_state_dict(sd, strict=True, assign=True)
        if isinstance(device, str):
            device = torch.device(device)
        model = model.to(device=device)

    if lora_path is not None and str(lora_path).strip():
        from utils.lora_utils import attach_lora_from_dir

        adapter_dir = str(Path(lora_path).expanduser().resolve())
        if not Path(adapter_dir).is_dir():
            raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_dir}")
        print(f"Loading LoRA adapter from {adapter_dir}")
        model = attach_lora_from_dir(model, adapter_dir, is_trainable=lora_trainable)

    return model


def load_ae(device: str | torch.device = "cuda") -> AutoEncoder:
    if "AE_MODEL_PATH" in os.environ:
        weight_path = os.environ["AE_MODEL_PATH"]
        assert os.path.exists(weight_path), f"Provided weight path {weight_path} does not exist"
    else:
        models_root = os.fspath(flux2_models_dir())
        local_candidates = (
            os.path.join(models_root, AE_FILENAME),
            os.path.join(models_root, "ae", AE_FILENAME),
        )
        weight_path = next((p for p in local_candidates if os.path.isfile(p)), None)
        if weight_path is None:
            try:
                weight_path = huggingface_hub.hf_hub_download(
                    repo_id=AE_REPO_ID,
                    filename=AE_FILENAME,
                    repo_type="model",
                )
            except huggingface_hub.errors.RepositoryNotFoundError:
                print(
                    f"Failed to access Hugging Face repo {AE_REPO_ID!r} for {AE_FILENAME!r}. "
                    "Set AE_MODEL_PATH to a local ae.safetensors. Stopping."
                )
                sys.exit(1)
            except Exception as exc:
                print(
                    f"Failed to download {AE_FILENAME!r} from {AE_REPO_ID!r}: {exc!r}\n"
                    "Set AE_MODEL_PATH or fix credentials. Stopping."
                )
                sys.exit(1)

    if isinstance(device, str):
        device = torch.device(device)
    with torch.device("meta"):
        ae = AutoEncoder(AutoEncoderParams())

    print(f"Loading {weight_path} for the AutoEncoder weights")
    sd = load_sft(weight_path, device=str(device))
    ae.load_state_dict(sd, strict=True, assign=True)

    return ae.to(device)


__all__ = [
    "AE_FILENAME",
    "AE_REPO_ID",
    "FINETUNED_FLOW_ENV",
    "FLOW_FILENAME",
    "FLOW_REPO_ID",
    "FLOW_WEIGHT_ENV",
    "REQUIRED_GUIDANCE",
    "REQUIRED_NUM_STEPS",
    "load_ae",
    "load_flow_model",
    "resolve_flow_weight_path",
]
