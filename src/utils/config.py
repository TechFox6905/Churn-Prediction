"""Configuration loader - reads YAML configs with path resolution."""

from pathlib import Path
from typing import Any

import yaml


def load_yaml(config_path: Path) -> dict[str, Any]:
    """
    Load a YAML configuration file.

    Args:
        config_path: Path to the YAML file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If config file does not exist.
        yaml.YAMLError: If YAML parsing fails.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_project_root() -> Path:
    """Return project root (parent of src/)."""
    return Path(__file__).resolve().parent.parent.parent


def resolve_path(base: Path, path_str: str) -> Path:
    """
    Resolve a path string relative to project root.

    Args:
        base: Base path (typically project root).
        path_str: Path string (e.g., 'data/raw').

    Returns:
        Absolute resolved path.
    """
    path = Path(path_str)
    if not path.is_absolute():
        path = base / path
    return path.resolve()
