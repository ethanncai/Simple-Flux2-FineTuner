#!/usr/bin/env python3
"""FLUX.2 Klein 4B inference: text-to-image or single/multi reference image edit."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import torch
from einops import rearrange
from PIL import ExifTags, Image

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from model.sampling import (  # noqa: E402
    batched_prc_img,
    batched_prc_txt,
    denoise,
    encode_image_refs,
    get_schedule,
    scatter_ids,
)
from text_encoder.embedder import load_text_encoder  # noqa: E402
from utils.loading import (  # noqa: E402
    REQUIRED_GUIDANCE,
    REQUIRED_NUM_STEPS,
    load_ae,
    load_flow_model,
)


def _apply_repo_env() -> None:
    env_path = _REPO_ROOT / "env"
    if not env_path.is_file():
        return
    try:
        contents = env_path.read_text(encoding="utf-8")
    except OSError:
        return
    for line in contents.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _resolve_output_path(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.glob("*"))
    return out_dir / f"sample_{len(existing)}.png"


def main() -> None:
    parser = argparse.ArgumentParser(description="FLUX.2 Klein 4B inference")
    parser.add_argument(
        "--prompt",
        required=True,
        help="Text prompt (not read from config)",
    )
    parser.add_argument(
        "--input-images",
        nargs="*",
        default=[],
        metavar="PATH",
        help="Reference image paths for editing; omit or pass none for text-to-image only",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "config" / "inference.json",
        help="Path to JSON config for non-prompt options (default: config/inference.json)",
    )
    parser.add_argument(
        "--cpu-offloading",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Load flow on CPU and only move to GPU for denoise (lower VRAM). "
        "Default: value from inference config (cpu_offloading).",
    )
    parser.add_argument(
        "--flow-checkpoint",
        type=str,
        default=None,
        help="Path to finetuned flow .safetensors (overrides KLEIN_4B_FINETUNED_PATH / base weights)",
    )
    parser.add_argument(
        "--lora-checkpoint",
        type=str,
        default=None,
        help="Directory with PEFT LoRA adapter (adapter_config.json + adapter_model.safetensors); "
        "overrides inference config lora_checkpoint",
    )
    args = parser.parse_args()

    _apply_repo_env()

    cfg = _load_config(args.config)
    prompt = args.prompt
    input_images = [Path(p) for p in args.input_images]
    seed = cfg.get("seed")
    width = int(cfg["width"])
    height = int(cfg["height"])
    num_steps = int(cfg.get("num_steps", REQUIRED_NUM_STEPS))
    guidance = float(cfg.get("guidance", REQUIRED_GUIDANCE))
    match_image_size = cfg.get("match_image_size")
    output_dir = Path(cfg.get("output_dir", "output"))
    if args.cpu_offloading is not None:
        cpu_offloading = args.cpu_offloading
    else:
        cpu_offloading = bool(cfg.get("cpu_offloading", True))
    debug_mode = bool(cfg.get("debug_mode", False))

    lora_checkpoint = args.lora_checkpoint
    if lora_checkpoint is None:
        cfg_lora = cfg.get("lora_checkpoint")
        if cfg_lora:
            lora_checkpoint = str(Path(cfg_lora).expanduser())
    if lora_checkpoint is not None and not str(lora_checkpoint).strip():
        lora_checkpoint = None
    if lora_checkpoint is not None:
        lora_checkpoint = str(Path(lora_checkpoint).expanduser().resolve())

    if num_steps != REQUIRED_NUM_STEPS or guidance != REQUIRED_GUIDANCE:
        print(
            f"Note: Klein 4B distilled expects num_steps={REQUIRED_NUM_STEPS} "
            f"and guidance={REQUIRED_GUIDANCE}; got {num_steps} and {guidance}. Using required values.",
            file=sys.stderr,
        )
        num_steps = REQUIRED_NUM_STEPS
        guidance = REQUIRED_GUIDANCE

    torch_device = torch.device("cuda")
    text_encoder = load_text_encoder(device=torch_device)
    model = load_flow_model(
        debug_mode=debug_mode,
        device="cpu" if cpu_offloading else torch_device,
        checkpoint_path=args.flow_checkpoint,
        lora_path=lora_checkpoint,
    )
    ae = load_ae(torch_device)
    model.eval()
    ae.eval()
    text_encoder.eval()

    img_ctx = [Image.open(p) for p in input_images]
    w, h = width, height
    if match_image_size is not None:
        idx = int(match_image_size)
        if idx < 0 or idx >= len(img_ctx):
            print(
                f"match_image_size={idx} out of range for {len(img_ctx)} image(s); using config width/height.",
                file=sys.stderr,
            )
        else:
            w, h = img_ctx[idx].size

    rng_seed = int(seed) if seed is not None else random.randrange(2**31)
    out_path = _resolve_output_path(output_dir)

    with torch.no_grad():
        ref_tokens, ref_ids = encode_image_refs(ae, img_ctx)

        ctx = text_encoder([prompt]).to(torch.bfloat16)
        ctx, ctx_ids = batched_prc_txt(ctx)

        if cpu_offloading:
            text_encoder = text_encoder.cpu()
            torch.cuda.empty_cache()
            model = model.to(torch_device)

        shape = (1, 128, h // 16, w // 16)
        generator = torch.Generator(device="cuda").manual_seed(rng_seed)
        randn = torch.randn(shape, generator=generator, dtype=torch.bfloat16, device="cuda")
        x, x_ids = batched_prc_img(randn)

        timesteps = get_schedule(num_steps, x.shape[1])
        x = denoise(
            model,
            x,
            x_ids,
            ctx,
            ctx_ids,
            timesteps=timesteps,
            guidance=guidance,
            img_cond_seq=ref_tokens,
            img_cond_seq_ids=ref_ids,
        )
        x = torch.cat(scatter_ids(x, x_ids)).squeeze(2)

        if cpu_offloading:
            model = model.cpu()
            torch.cuda.empty_cache()

        x = ae.decode(x).float()

        if cpu_offloading:
            torch.cuda.empty_cache()
            text_encoder = text_encoder.to(torch_device)

    x = x.clamp(-1, 1)
    x = rearrange(x[0], "c h w -> h w c")
    img = Image.fromarray((127.5 * (x + 1.0)).cpu().byte().numpy())

    exif_data = Image.Exif()
    exif_data[ExifTags.Base.Software] = "AI generated;flux2-klein-4b"
    exif_data[ExifTags.Base.Make] = "Black Forest Labs"
    img.save(out_path, exif=exif_data, quality=95, subsampling=0)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
