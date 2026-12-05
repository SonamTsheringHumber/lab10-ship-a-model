"""Settings for stationwatch.

Order of precedence, weakest first:
defaults in this file < YAML file < STATIONWATCH_* environment variables
< values passed on the command line.
"""

from __future__ import annotations

import dataclasses
import difflib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ENV_PREFIX = "STATIONWATCH_"
MODEL_TYPES = ("logreg", "forest")


class ConfigError(ValueError):
    """A setting is unknown or invalid."""


@dataclass(frozen=True)
class Config:
    seed: int = 0
    model_type: str = "logreg"
    # one setting (or more) for each model type
    logreg_c: float = 1.0
    forest_n_estimators: int = 200
    forest_max_depth: int = 8
    forest_min_samples_leaf: int = 5
    # the probability at or above which the app raises a warning
    threshold: float = 0.35
    runs_dir: str = "runs"
    registry_dir: str = "registry"
    reports_dir: str = "reports"

    def __post_init__(self) -> None:
        problems = []
        if not isinstance(self.seed, int) or self.seed < 0:
            problems.append(f"seed must be a whole number >= 0, got {self.seed!r}")
        if self.model_type not in MODEL_TYPES:
            problems.append(
                f"model_type must be one of {MODEL_TYPES}, got {self.model_type!r}"
            )
        if not self.logreg_c > 0:
            problems.append(f"logreg_c must be > 0, got {self.logreg_c!r}")
        if self.forest_n_estimators < 1:
            problems.append("forest_n_estimators must be >= 1")
        if self.forest_max_depth < 1:
            problems.append("forest_max_depth must be >= 1")
        if self.forest_min_samples_leaf < 1:
            problems.append("forest_min_samples_leaf must be >= 1")
        if not 0.0 < self.threshold < 1.0:
            problems.append(f"threshold must be between 0 and 1, got {self.threshold}")
        for name in ("runs_dir", "registry_dir", "reports_dir"):
            if not str(getattr(self, name)).strip():
                problems.append(f"{name} must not be empty")
        if problems:
            raise ConfigError("Invalid configuration: " + "; ".join(problems))

    def model_settings(self) -> dict[str, Any]:
        """The settings that matter for the chosen model type."""
        if self.model_type == "logreg":
            return {"logreg_c": self.logreg_c}
        return {
            "forest_n_estimators": self.forest_n_estimators,
            "forest_max_depth": self.forest_max_depth,
            "forest_min_samples_leaf": self.forest_min_samples_leaf,
        }

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


FIELDS = {f.name: f for f in dataclasses.fields(Config)}


def _convert(name: str, value: Any) -> Any:
    """Turn a value (often a string from env or the command line) into the type."""
    default = FIELDS[name].default
    kind = type(default)
    try:
        if kind is int and not isinstance(value, bool):
            if isinstance(value, float) and not value.is_integer():
                raise ValueError
            return int(value)
        if kind is float:
            return float(value)
        return str(value)
    except (TypeError, ValueError):
        raise ConfigError(
            f"Setting {name!r} must be a {kind.__name__}, got {value!r}"
        ) from None


def _check_names(values: dict[str, Any], source: str) -> None:
    for name in values:
        if name not in FIELDS:
            close = difflib.get_close_matches(name, FIELDS, n=1)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            raise ConfigError(f"Unknown setting {name!r} in {source}.{hint}")


def read_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config file {path} must hold a mapping of settings")
    _check_names(data, str(path))
    return data


def read_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    environ = os.environ if environ is None else environ
    found = {
        key[len(ENV_PREFIX) :].lower(): value
        for key, value in environ.items()
        if key.startswith(ENV_PREFIX)
    }
    _check_names(found, "environment variables (STATIONWATCH_*)")
    return found


def parse_overrides(pairs: list[str] | None) -> dict[str, str]:
    """Turn ['seed=3', 'model_type=forest'] into a dict."""
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ConfigError(f"Override {pair!r} must look like name=value")
        key, value = pair.split("=", 1)
        out[key.strip()] = value.strip()
    _check_names(out, "command-line overrides")
    return out


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    environ: dict[str, str] | None = None,
) -> Config:
    """Build one checked Config from defaults, file, environment and overrides."""
    merged: dict[str, Any] = {}
    if path is not None:
        merged.update(read_yaml(path))
    merged.update(read_env(environ))
    overrides = overrides or {}
    _check_names(overrides, "command-line overrides")
    merged.update(overrides)
    return Config(**{k: _convert(k, v) for k, v in merged.items()})
