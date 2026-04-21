"""Project-local model directory: `<repository>/models` (use a symlink to your store)."""

from pathlib import Path

_TRAINER_ROOT = Path(__file__).resolve().parent.parent


def flux2_models_dir() -> Path:
    """Resolved absolute path to the repository's `models` directory."""
    return (_TRAINER_ROOT / "models").resolve()
