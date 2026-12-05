"""Gradio app. Run from the repository root with: python -m stationwatch.serve

Reads MODEL_ROOT (default: registry) and MODEL_VERSION (default: latest).
"""

from __future__ import annotations

import os
import sys

import pandas as pd

from bike_data import FEATURES

from .registry import ModelIntegrityError, VersionNotFoundError, load_version

# Allowed ranges, matching what the model was trained on.
RANGES = {
    "hour": (5, 22),
    "weekday": (0, 6),
    "temp_c": (-30.0, 45.0),
    "rain_mm": (0.0, 50.0),
    "capacity": (1, 60),
    "bikes_now": (0, 60),
    "event_nearby": (0, 1),
    "minutes_since_restock": (0, 1440),
}
WHOLE = {
    "hour",
    "weekday",
    "capacity",
    "bikes_now",
    "event_nearby",
    "minutes_since_restock",
}


class InputError(ValueError):
    pass


def check_inputs(values: dict) -> dict:
    """Return clean values or raise InputError with a plain message."""
    missing = [f for f in FEATURES if values.get(f) is None or values.get(f) == ""]
    if missing:
        raise InputError("Please fill in: " + ", ".join(missing) + ".")
    clean = {}
    for name in FEATURES:
        try:
            x = float(values[name])
        except (TypeError, ValueError):
            raise InputError(f"{name} must be a number.") from None
        lo, hi = RANGES[name]
        if not lo <= x <= hi:
            raise InputError(f"{name} must be between {lo} and {hi}; you gave {x:g}.")
        if name in WHOLE:
            if not x.is_integer():
                raise InputError(f"{name} must be a whole number; you gave {x:g}.")
            x = int(x)
        clean[name] = x
    if clean["bikes_now"] > clean["capacity"]:
        raise InputError("bikes_now cannot be more than capacity.")
    return clean


def predict_proba(model, values: dict) -> float:
    clean = check_inputs(values)
    row = pd.DataFrame([clean], columns=FEATURES)
    return float(model.predict_proba(row)[:, 1][0])


def make_predict_fn(model, threshold: float):
    def predict(*args):
        values = dict(zip(FEATURES, args, strict=True))
        try:
            p = predict_proba(model, values)
        except InputError as err:
            return f"Input problem: {err}"
        flag = "WARNING: send a van" if p >= threshold else "OK: no warning"
        return f"Chance of running empty next hour: {p:.1%}  ->  {flag}"

    return predict


def build_app(model, meta):
    import gradio as gr

    threshold = meta["settings"]["threshold"]
    inputs = [
        gr.Number(label="hour (5-22)", value=8),
        gr.Number(label="weekday (0=Mon ... 6=Sun)", value=1),
        gr.Number(label="temp_c", value=15),
        gr.Number(label="rain_mm", value=0),
        gr.Number(label="capacity (docks)", value=23),
        gr.Number(label="bikes_now", value=3),
        gr.Number(label="event_nearby (0 or 1)", value=0),
        gr.Number(label="minutes_since_restock", value=300),
    ]
    return gr.Interface(
        fn=make_predict_fn(model, threshold),
        inputs=inputs,
        outputs=gr.Textbox(label="Result"),
        title=f"StationWatch {meta['version']}",
        description=f"Warning threshold: {threshold:.2f}. Invented data only.",
        flagging_mode="never",
    )


def main() -> int:
    root = os.environ.get("MODEL_ROOT", "registry")
    version = os.environ.get("MODEL_VERSION", "latest")
    try:
        model, meta = load_version(root, version)
    except (VersionNotFoundError, ModelIntegrityError) as err:
        print(f"Cannot start StationWatch: {err}", file=sys.stderr)
        return 1
    port = int(os.environ.get("PORT", "7860"))
    print(
        f"StationWatch serving model {meta['version']} from {root} "
        f"on http://127.0.0.1:{port}",
        flush=True,
    )
    build_app(model, meta).launch(server_name="127.0.0.1", server_port=port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
