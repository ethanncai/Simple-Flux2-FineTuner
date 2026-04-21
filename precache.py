#!/usr/bin/env python3
"""Distributed precache: write ``{image_stem}.flux2_cache.pt`` next to each image under dataset_root."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from model.sampling import batched_prc_txt  # noqa: E402
from text_encoder.embedder import load_text_encoder  # noqa: E402
from utils.training.data import (  # noqa: E402
    discover_image_text_pairs,
    flux2_cache_path_for_image,
    load_train_config,
)
from utils.image_preprocess import load_and_preprocess_image  # noqa: E402
from utils.loading import load_ae  # noqa: E402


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


def _setup_distributed() -> tuple[int, int, int]:
    if "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank
    return 0, 1, 0


def _cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="Precache latents and text embeddings")
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "config" / "train_config.json",
        help="Training JSON config (default: config/train_config.json)",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing ``.flux2_cache.pt`` sidecars",
    )
    args = parser.parse_args()

    _apply_repo_env()
    rank, world_size, local_rank = _setup_distributed()
    device = torch.device(f"cuda:{local_rank}")

    cfg = load_train_config(args.config.resolve())
    dataset_root = Path(cfg["dataset_root"]).expanduser().resolve()
    image_size = int(cfg.get("image_size", 512))
    exts = list(cfg.get("image_extensions", [".jpg", ".jpeg", ".png", ".webp"]))

    pairs = discover_image_text_pairs(dataset_root, exts)
    if not pairs:
        print(f"No image+txt pairs found under {dataset_root}", file=sys.stderr)
        sys.exit(1)

    text_encoder = load_text_encoder(device=device)
    ae = load_ae(device)
    text_encoder.eval()
    ae.eval()

    my_pairs = [(g, img, txt) for g, img, txt in pairs if g % world_size == rank]
    total_all = len(pairs)
    use_pbar = not args.no_progress
    pbar = tqdm(
        my_pairs,
        desc=f"precache rank {rank}/{world_size}",
        total=len(my_pairs),
        unit="sample",
        dynamic_ncols=True,
        disable=not use_pbar,
        file=sys.stderr,
        **({"position": local_rank, "leave": True} if world_size > 1 else {}),
    )

    my_written = 0
    my_skipped = 0
    t0 = time.perf_counter()
    for global_idx, img_path, txt_path in pbar:
        out_path = flux2_cache_path_for_image(img_path)
        if out_path.is_file() and not args.force:
            my_skipped += 1
            if use_pbar:
                pbar.set_postfix_str(f"skip {img_path.name}", refresh=False)
            continue

        prompt = txt_path.read_text(encoding="utf-8").strip()
        tensor = load_and_preprocess_image(str(img_path), image_size)
        with torch.no_grad():
            x = tensor.unsqueeze(0).to(device=device, dtype=torch.float32)
            z = ae.encode(x)[0]
            # bf16 on disk matches training dtype; halves ``z`` size vs fp32 sidecars.
            z_cpu = z.detach().to(dtype=torch.bfloat16).cpu()

            ctx = text_encoder([prompt]).to(torch.bfloat16)
            ctx, ctx_ids = batched_prc_txt(ctx)
            ctx = ctx.detach().squeeze(0).to(dtype=torch.bfloat16).cpu()
            ctx_ids = ctx_ids.detach().squeeze(0).cpu()

        torch.save(
            {
                "z": z_cpu,
                "ctx": ctx,
                "ctx_ids": ctx_ids,
                "prompt": prompt,
                "image": str(img_path),
            },
            out_path,
        )
        my_written += 1
        if use_pbar:
            pbar.set_postfix_str(f"#{global_idx:04d} {img_path.name}", refresh=False)

    if use_pbar:
        pbar.close()

    if world_size > 1:
        dist.barrier()

    elapsed = time.perf_counter() - t0
    print(
        f"[precache] rank={rank}/{world_size} wrote {my_written}, skipped {my_skipped} "
        f"(dataset shards next to images under {dataset_root}) in {elapsed:.1f}s",
        flush=True,
    )

    del text_encoder, ae
    torch.cuda.empty_cache()
    _cleanup_distributed()


if __name__ == "__main__":
    main()
