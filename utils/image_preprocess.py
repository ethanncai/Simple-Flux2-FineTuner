"""Image preprocessing for training: cover resize + center crop to fixed square."""

from __future__ import annotations

import torchvision
from PIL import Image
from torch import Tensor


def cover_resize_center_crop(image: Image.Image, size: int) -> Image.Image:
    """Scale so the image fully covers size×size, then center-crop to size×size.

    Preserves aspect ratio; uses cover (max scale) then center crop.

    Args:
        image: RGB or other mode; converted to RGB internally by caller if needed.
        size: Target edge length (e.g. 512).

    Returns:
        PIL Image of size (size, size).
    """
    w, h = image.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image size: {w}x{h}")
    scale = max(size / w, size / h)
    new_w = max(int(round(w * scale)), 1)
    new_h = max(int(round(h * scale)), 1)
    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    right = left + size
    bottom = top + size
    return resized.crop((left, top, right, bottom))


def pil_to_model_input_tensor(image: Image.Image) -> Tensor:
    """Convert RGB PIL image to float tensor in [-1, 1], shape (3, H, W)."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    t = torchvision.transforms.ToTensor()(image)
    return 2.0 * t - 1.0


def load_and_preprocess_image(path: str, size: int) -> Tensor:
    """Load image from path, cover-crop to size×size, return (3, size, size) in [-1, 1]."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        cropped = cover_resize_center_crop(img, size)
    return pil_to_model_input_tensor(cropped)
