"""Discover image–caption pairs and load cached tensors for training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


def _load_flux2_cache(path: Path) -> dict[str, Any]:
    """Load a sidecar ``.pt`` dict; prefer mmap to limit host RSS when scanning shards."""
    try:
        return torch.load(
            path,
            map_location="cpu",
            mmap=True,
            weights_only=False,
        )
    except (OSError, RuntimeError, TypeError):
        return torch.load(path, map_location="cpu", weights_only=False)

# Sidecar cache next to each image: ``{stem}.flux2_cache.pt`` (same directory as the image).
FLUX2_CACHE_SUFFIX = ".flux2_cache.pt"


def flux2_cache_path_for_image(image_path: Path) -> Path:
    """Return path to the latent/cache file for one image (flat dataset layout)."""
    return image_path.parent / f"{image_path.stem}{FLUX2_CACHE_SUFFIX}"


def load_train_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def discover_image_text_pairs(
    dataset_root: Path,
    image_extensions: list[str],
) -> list[tuple[int, Path, Path]]:
    """Return sorted list of (global_index, image_path, caption_path).

    Dataset layout: a **flat** directory (no subfolders). One sample = one image file
    and one ``.txt`` file that share the **same basename without extension** (stem),
    e.g. ``1.JPG`` + ``1.txt``, or ``foo copy 2.png`` + ``foo copy 2.txt``.

    Stems that have an image but no matching ``.txt`` are skipped. Only files directly
    under ``dataset_root`` are considered (``iterdir``, not recursive).
    """
    root = dataset_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset_root is not a directory: {root}")

    ext_set = {e.lower() for e in image_extensions}
    images_by_stem: dict[str, Path] = {}
    text_by_stem: dict[str, Path] = {}

    for f in root.iterdir():
        if not f.is_file():
            continue
        suf = f.suffix
        if suf.lower() == ".txt":
            text_by_stem[f.stem] = f
        elif suf.lower() in ext_set:
            images_by_stem[f.stem] = f

    pairs: list[tuple[Path, Path]] = []
    for stem in sorted(images_by_stem.keys()):
        if stem not in text_by_stem:
            continue
        pairs.append((images_by_stem[stem], text_by_stem[stem]))

    return [(i, img, txt) for i, (img, txt) in enumerate(pairs)]


class CachedLatentsDataset(Dataset):
    """Loads ``{stem}.flux2_cache.pt`` sidecars next to each image (see ``precache.py``)."""

    def __init__(self, dataset_root: Path, image_extensions: list[str]) -> None:
        self.dataset_root = dataset_root.expanduser().resolve()
        if not self.dataset_root.is_dir():
            raise FileNotFoundError(f"dataset_root is not a directory: {self.dataset_root}")
        self._pairs = discover_image_text_pairs(self.dataset_root, image_extensions)
        if not self._pairs:
            raise FileNotFoundError(f"No image+txt pairs under {self.dataset_root}")
        missing: list[str] = []
        for _i, img_path, _txt in self._pairs:
            cache_path = flux2_cache_path_for_image(img_path)
            if not cache_path.is_file():
                missing.append(str(cache_path))
        if missing:
            head = "\n".join(missing[:15])
            more = f"\n... and {len(missing) - 15} more" if len(missing) > 15 else ""
            raise FileNotFoundError(
                f"Missing {len(missing)} cache file(s). Run precache.py first.\n{head}{more}"
            )

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        _g, img_path, _txt_path = self._pairs[idx]
        path = flux2_cache_path_for_image(img_path)
        data = _load_flux2_cache(path)
        try:
            z = data["z"]
            if z.dtype != torch.bfloat16:
                z = z.to(dtype=torch.bfloat16)
            ctx = data["ctx"]
            if ctx.dtype != torch.bfloat16:
                ctx = ctx.to(dtype=torch.bfloat16)
            ctx_ids = data["ctx_ids"].long()
        finally:
            del data
        if ctx.dim() == 3 and ctx.shape[0] == 1:
            ctx = ctx.squeeze(0)
        if ctx_ids.dim() == 3 and ctx_ids.shape[0] == 1:
            ctx_ids = ctx_ids.squeeze(0)
        return {"z": z, "ctx": ctx, "ctx_ids": ctx_ids, "path": str(path)}
