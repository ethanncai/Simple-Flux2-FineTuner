"""Load FLUX.2 Klein 4B flow checkpoint, Qwen3 text encoder, and VAE."""

from __future__ import annotations

import os
import sys

import huggingface_hub
import torch
from safetensors.torch import load_file as load_sft

from model.flux2 import Flux2, Klein4BParams
from text_encoder.embedder import load_text_encoder
from utils.paths import flux2_models_dir
from vae.autoencoder import AutoEncoder, AutoEncoderParams

FLOW_REPO_ID = "black-forest-labs/FLUX.2-klein-4B"
FLOW_FILENAME = "flux-2-klein-4b.safetensors"
FLOW_WEIGHT_ENV = "KLEIN_4B_MODEL_PATH"

AE_REPO_ID = "black-forest-labs/FLUX.2-dev"
AE_FILENAME = "ae.safetensors"

# Klein 4B distilled: do not change for correct sampling.
REQUIRED_NUM_STEPS = 4
REQUIRED_GUIDANCE = 1.0


def load_flow_model(debug_mode: bool = False, device: str | torch.device = "cuda") -> Flux2:
    params = Klein4BParams()

    if debug_mode:
        params.depth = 1
        params.depth_single_blocks = 1
    elif FLOW_WEIGHT_ENV in os.environ:
        weight_path = os.environ[FLOW_WEIGHT_ENV]
        assert os.path.exists(weight_path), f"Provided weight path {weight_path} does not exist"
    else:
        local_flow = os.path.join(os.fspath(flux2_models_dir()), FLOW_FILENAME)
        if os.path.isfile(local_flow):
            weight_path = local_flow
        else:
            try:
                weight_path = huggingface_hub.hf_hub_download(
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

    if not debug_mode:
        with torch.device("meta"):
            model = Flux2(params).to(torch.bfloat16)
        print(f"Loading {weight_path} for the FLUX.2 weights")
        sd = load_sft(weight_path, device=str(device))
        model.load_state_dict(sd, strict=True, assign=True)
        return model.to(device)
    with torch.device(device):
        return Flux2(params).to(torch.bfloat16)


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
