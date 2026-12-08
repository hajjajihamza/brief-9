from pathlib import Path

import yaml


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Configuration directory
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_config(config_path: str | Path) -> dict:
    """Load and validate a YAML configuration file."""

    path = Path(config_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

    except yaml.YAMLError as error:
        raise ValueError(
            f"Invalid YAML configuration: {path}"
        ) from error

    if not isinstance(config, dict) or not config:
        raise ValueError(
            f"Configuration must be a non-empty dictionary: {path}"
        )

    return config


def load_dataset_config() -> dict:
    """Load the dataset configuration."""

    return load_config(
        CONFIG_DIR / "dataset_config.yaml"
    )


def load_qlora_config() -> dict:
    """Load the QLoRA configuration."""

    return load_config(
        CONFIG_DIR / "qlora_config.yaml"
    )


def get_project_path(relative_path: str | Path) -> Path:
    """Resolve a path relative to the project root."""

    return PROJECT_ROOT / relative_path
    