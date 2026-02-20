"""
Logging configuration - structured file + console output.

Uses configs/logging.yaml. Falls back to sensible defaults if file missing.
"""

import logging
import logging.config
from pathlib import Path
from typing import Optional

from src.utils.config import get_project_root, load_yaml


def setup_logging(
    config_path: Optional[Path] = None,
    default_level: int = logging.INFO,
) -> None:
    """
    Configure logging from YAML or use defaults.

    Creates logs/ directory if using file handler. Logs to both
    console and rotating file when config is available.

    Args:
        config_path: Path to logging.yaml. Defaults to configs/logging.yaml.
        default_level: Fallback level if config loading fails.
    """
    project_root = get_project_root()
    config_path = config_path or (project_root / "configs" / "logging.yaml")

    try:
        config = load_yaml(config_path)

        # Ensure logs directory exists for file handler
        logs_dir = project_root / "logs"
        if "handlers" in config and "file" in config["handlers"]:
            file_cfg = config["handlers"]["file"]
            if "filename" in file_cfg:
                logs_dir.mkdir(parents=True, exist_ok=True)
                file_cfg["filename"] = str(project_root / file_cfg["filename"])

        logging.config.dictConfig(config)
    except (FileNotFoundError, KeyError) as e:
        logging.basicConfig(
            level=default_level,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        logging.getLogger("src").warning(
            "Logging config not found or invalid, using defaults: %s", e
        )


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger for a module. Call setup_logging() first.

    Args:
        name: Module name, typically __name__.

    Returns:
        Configured logger instance.
    """
    return logging.getLogger(name)
