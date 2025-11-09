from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Tuple

import tomli

_PROJECT_ROOT = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def load_hardware_specs() -> Tuple[Mapping[str, Any], Mapping[str, Any]]:
    """
    Load the system and technology configuration exactly once.

    Returns:
        Tuple of (system_config, tech_config) dictionaries.
    """
    system_path = _PROJECT_ROOT / "HardwareSpec" / "system.toml"
    tech_path = _PROJECT_ROOT / "HardwareSpec" / "tech.toml"

    with open(system_path, "rb") as system_file:
        system = tomli.load(system_file)
    with open(tech_path, "rb") as tech_file:
        tech = tomli.load(tech_file)
    return system, tech
