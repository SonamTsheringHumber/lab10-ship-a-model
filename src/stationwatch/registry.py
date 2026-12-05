"""Versioned model storage: registry/v0001, v0002, ... never overwritten.

Model files are joblib pickles. Loading a pickle can run code, so only load
files this project saved itself. The hash check catches damage, not malice.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
from pathlib import Path
from typing import Any

import joblib

MODEL_FILE = "model.joblib"
META_FILE = "metadata.json"
CARD_FILE = "MODEL_CARD.md"
VERSION_RE = re.compile(r"^v\d{4}$")


class VersionNotFoundError(LookupError):
    pass


class ModelIntegrityError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def library_versions() -> dict[str, str]:
    import gradio
    import numpy
    import pandas
    import sklearn
    import yaml

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "PyYAML": yaml.__version__,
        "gradio": gradio.__version__,
    }


def list_versions(root: str | Path) -> list[str]:
    root = Path(root)
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if VERSION_RE.match(p.name))


def save_version(
    model, metadata: dict[str, Any], root: str | Path, card_text_fn=None
) -> str:
    """Save to the next free version folder. Never overwrites."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    existing = list_versions(root)
    number = int(existing[-1][1:]) + 1 if existing else 1
    version = f"v{number:04d}"
    folder = root / version
    folder.mkdir(exist_ok=False)  # raises if it somehow exists

    model_path = folder / MODEL_FILE
    joblib.dump(model, model_path)
    meta = dict(metadata)
    meta["version"] = version
    meta["model_file"] = MODEL_FILE
    meta["model_sha256"] = sha256_file(model_path)
    meta.setdefault("library_versions", library_versions())
    (folder / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if card_text_fn is not None:
        (folder / CARD_FILE).write_text(card_text_fn(meta), encoding="utf-8")
    return version


def resolve(root: str | Path, version: str = "latest") -> str:
    available = list_versions(root)
    if not available:
        raise VersionNotFoundError(f"No model versions found in {root!s}.")
    if version == "latest":
        return available[-1]
    if version not in available:
        raise VersionNotFoundError(
            f"Model version {version!r} does not exist in {root!s}. "
            f"Available versions: {', '.join(available)}."
        )
    return version


def load_version(root: str | Path, version: str = "latest"):
    """Load a model and its metadata, refusing a file whose hash has changed."""
    version = resolve(root, version)
    folder = Path(root) / version
    meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
    model_path = folder / meta["model_file"]
    actual = sha256_file(model_path)
    if actual != meta["model_sha256"]:
        raise ModelIntegrityError(
            f"Refusing to load {model_path}: its SHA-256 is {actual[:12]}..., "
            f"but metadata.json records {meta['model_sha256'][:12]}.... "
            "The file was changed or damaged."
        )
    return joblib.load(model_path), meta
