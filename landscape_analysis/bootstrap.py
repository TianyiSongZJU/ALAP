import sys
from pathlib import Path


def ensure_flora_on_path() -> Path:
    """Ensure FLoRA directory is importable and return its path."""
    repo_root = Path(__file__).resolve().parents[1]
    flora_path = repo_root / "FLoRA"
    flora_str = str(flora_path)
    if flora_str not in sys.path:
        sys.path.insert(0, flora_str)
    return flora_path
