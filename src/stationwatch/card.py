"""Write MODEL_CARD.md from a version's saved metadata."""

from __future__ import annotations

from typing import Any

REQUIRED_HEADINGS = ("Intended use", "Model", "Data", "Results", "Limits")


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _row(name: str, m: dict[str, Any]) -> str:
    return (
        f"| {name} | {m['average_precision']:.3f} | {m['roc_auc']:.3f} | "
        f"{_pct(m['recall'])} | {_pct(m['precision'])} | {_pct(m['accuracy'])} | "
        f"{m['missed_empty']} of {m['empty_stations']} | {m['false_alarms']} |"
    )


def render_card(meta: dict[str, Any]) -> str:
    s = meta["settings"]
    thr = s["threshold"]
    valid, base = meta["valid_metrics"], meta["baseline_valid_metrics"]
    test, base_test = meta.get("test_metrics"), meta.get("baseline_test_metrics")
    split = meta["split_sizes"]
    model_desc = (
        f"Logistic regression on standardised inputs (C = {s['logreg_c']})"
        if s["model_type"] == "logreg"
        else (
            f"Random forest ({s['forest_n_estimators']} trees, max depth "
            f"{s['forest_max_depth']}, min {s['forest_min_samples_leaf']} rows "
            "per leaf)"
        )
    )
    header = (
        "| Model | Avg precision | ROC AUC | Recall | Precision | Accuracy | "
        "Missed empty | False alarms |\n|---|---|---|---|---|---|---|---|"
    )
    lines = [
        f"# Model card: stationwatch {meta['version']}",
        "",
        "## Intended use",
        "",
        "Estimates the chance that a Lakeshore Bike Share station runs out of "
        "bikes in the next hour, so the operations team can send a van early. "
        f"The app raises a warning at a chance of {thr:.2f} or more. It supports "
        "a dispatcher's decision; it does not replace one. Not for pricing, "
        "staff assessment or any use on real riders' data.",
        "",
        "## Model",
        "",
        f"- {model_desc}, seed {s['seed']}.",
        f"- Chosen on validation **{meta['chosen_on']}** (average precision), "
        "because about one station-hour in four runs empty and accuracy "
        "rewards a model that never warns.",
        f"- Model file SHA-256: `{meta['model_sha256']}`",
        f"- Code version: `{meta['code_version']}`",
        "- Libraries: "
        + ", ".join(f"{k} {v}" for k, v in meta["library_versions"].items()),
        "",
        "## Data",
        "",
        "- 6,000 **invented** station-hours from `bike_data.make_station_hours()` "
        "with default arguments; label `runs_empty`.",
        f"- Stratified 60/20/20 split with seed {s['seed']}: {split['train']} "
        f"training, {split['valid']} validation, {split['test']} test rows.",
        f"- Training-row fingerprint (SHA-256): `{meta['data_fingerprint']}`",
        "",
        "## Results",
        "",
        f"Validation rows (warning threshold {thr:.2f}):",
        "",
        header,
        _row("Most-common-label baseline", base),
        _row(f"This model ({meta['version']})", valid),
        "",
    ]
    if test is not None:
        lines += [
            "Test rows, **scored once**, after the model was chosen on validation:",
            "",
            header,
            _row("Most-common-label baseline", base_test),
            _row(f"This model ({meta['version']})", test),
            "",
            f"Where it does worst: on the test rows it misses "
            f"{test['missed_empty']} of {test['empty_stations']} stations that "
            f"ran empty ({_pct(1 - test['recall'])}) and raises "
            f"{test['false_alarms']} false alarms. The baseline has "
            f"{_pct(base_test['accuracy'])} accuracy yet catches no empty "
            "station at all.",
        ]
    else:
        lines += [
            "Test rows: **not scored** for this version. It was not the chosen "
            "model, and the test rows are scored once, for the chosen model only.",
            "",
            f"Where it does worst: on validation it misses {valid['missed_empty']} "
            f"of {valid['empty_stations']} stations that ran empty and raises "
            f"{valid['false_alarms']} false alarms.",
        ]
    lines += [
        "",
        "## Limits",
        "",
        "- Trained and tested only on invented data. It has not seen a real "
        "station, a real rider or a real day.",
        "- It has not seen hours before 05:00 or after 22:00, temperatures far "
        "outside about -15 to 45 C, more than a few mm of rain, or station "
        "sizes other than 15, 19, 23, 27 and 35 docks.",
        "- It does not know about holidays, seasons, station location, nearby "
        "stations or how many vans are free.",
        "- One-hour horizon only. Probabilities have not been checked for "
        "calibration over time, and drift is not monitored.",
        "- The app checks inputs are in range but cannot tell if they are true.",
        "",
    ]
    return "\n".join(lines)
