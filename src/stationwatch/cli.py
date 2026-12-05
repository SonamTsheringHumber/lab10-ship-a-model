"""Command line.

python -m stationwatch.cli sweep --config configs/base.yaml
python -m stationwatch.cli save  --config configs/base.yaml --set model_type=forest
python -m stationwatch.cli show  --config configs/base.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean

from .card import render_card
from .config import Config, ConfigError, load_config, parse_overrides
from .data import fingerprint, load_data, split_data
from .registry import library_versions, save_version
from .tracking import RunLog, git_commit
from .train import CHOOSE_ON, baseline_score, fit_and_score, score

# The sweep: 4 logistic regressions and 4 random forests.
CANDIDATES = [
    {"model_type": "logreg", "logreg_c": 0.01},
    {"model_type": "logreg", "logreg_c": 0.1},
    {"model_type": "logreg", "logreg_c": 1.0},
    {"model_type": "logreg", "logreg_c": 10.0},
    {
        "model_type": "forest",
        "forest_n_estimators": 100,
        "forest_max_depth": 4,
        "forest_min_samples_leaf": 10,
    },
    {
        "model_type": "forest",
        "forest_n_estimators": 200,
        "forest_max_depth": 8,
        "forest_min_samples_leaf": 5,
    },
    {
        "model_type": "forest",
        "forest_n_estimators": 300,
        "forest_max_depth": 12,
        "forest_min_samples_leaf": 2,
    },
    {
        "model_type": "forest",
        "forest_n_estimators": 300,
        "forest_max_depth": 20,
        "forest_min_samples_leaf": 1,
    },
]
SEEDS = (0, 1, 2)
TOP_K = 3


def describe(cfg: Config) -> str:
    if cfg.model_type == "logreg":
        return f"logreg C={cfg.logreg_c:g}"
    return (
        f"forest n={cfg.forest_n_estimators} depth={cfg.forest_max_depth} "
        f"leaf={cfg.forest_min_samples_leaf}"
    )


def complexity(cfg: Config) -> tuple:
    """Smaller is simpler. Used only to break ties."""
    if cfg.model_type == "logreg":
        return (0, 0, 0)
    return (1, cfg.forest_max_depth, cfg.forest_n_estimators)


def run_sweep(base: Config, log: RunLog | None = None) -> dict:
    """Run baseline + candidates on validation rows, repeat top ones over seeds,
    choose, then score the test rows once for the chosen model."""
    log = log or RunLog(base.runs_dir)
    reports = Path(base.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    df = load_data()
    split = split_data(df, base.seed)
    fp = fingerprint(split.train)

    rows = []
    _, bmetrics = baseline_score(split, base.threshold)
    rec = log.log(
        "baseline",
        {"model_type": "baseline", "seed": base.seed, "threshold": base.threshold},
        fp,
        bmetrics,
    )
    rows.append(
        {
            "run_id": rec["run_id"],
            "name": "baseline",
            "seed": base.seed,
            "stage": "sweep",
            **bmetrics,
        }
    )

    results = []
    for cand in CANDIDATES:
        cfg = replace(base, **cand)
        _, m = fit_and_score(cfg, split)
        name = describe(cfg)
        settings = {
            "model_type": cfg.model_type,
            "seed": cfg.seed,
            "threshold": cfg.threshold,
            **cfg.model_settings(),
        }
        rec = log.log(name, settings, fp, m)
        rows.append(
            {
                "run_id": rec["run_id"],
                "name": name,
                "seed": cfg.seed,
                "stage": "sweep",
                **m,
            }
        )
        results.append((cfg, m))
        print(f"{name:40s} {CHOOSE_ON}={m[CHOOSE_ON]:.4f}")

    # Repeat the top candidates on three seeds (new split and new model each time).
    results.sort(key=lambda r: r[1][CHOOSE_ON], reverse=True)
    seed_summary = []
    repeat = [r[0] for r in results[:TOP_K]]
    for kind in ("logreg", "forest"):  # also the best of each kind
        best_kind = next(c for c, _ in results if c.model_type == kind)
        if best_kind not in repeat:
            repeat.append(best_kind)
    for cfg in repeat:
        vals = []
        for s in SEEDS:
            scfg = replace(cfg, seed=s)
            ssplit = split_data(df, s)
            sfp = fingerprint(ssplit.train)
            _, m = fit_and_score(scfg, ssplit)
            vals.append(m[CHOOSE_ON])
            name = describe(scfg)
            settings = {
                "model_type": scfg.model_type,
                "seed": s,
                "threshold": scfg.threshold,
                **scfg.model_settings(),
            }
            rec = log.log(f"{name} [seed {s}]", settings, sfp, m)
            rows.append(
                {
                    "run_id": rec["run_id"],
                    "name": name,
                    "seed": s,
                    "stage": "seed-repeat",
                    **m,
                }
            )
        seed_summary.append(
            {
                "name": describe(cfg),
                "cfg": cfg,
                "mean": round(mean(vals), 6),
                "min": min(vals),
                "max": max(vals),
                "values": vals,
            }
        )

    # Choice: highest seed-mean. Candidates whose seed range overlaps the top
    # one's range are effectively tied; among those take the simplest.
    seed_summary.sort(key=lambda r: r["mean"], reverse=True)
    top = seed_summary[0]
    tied = [r for r in seed_summary if r["max"] >= top["min"]]
    chosen = min(tied, key=lambda r: (complexity(r["cfg"]), -r["mean"]))
    ccfg = chosen["cfg"]

    # Test rows: scored ONCE, for the chosen model only.
    model, valid_m = fit_and_score(ccfg, split)
    test_m = score(model, *split.xy("test"), ccfg.threshold)
    _, base_test = baseline_score(split, ccfg.threshold, part="test")

    fields = list(rows[0].keys())
    with (reports / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    final = {
        "chosen": chosen["name"],
        "chosen_on": CHOOSE_ON,
        "chosen_settings": {"model_type": ccfg.model_type, **ccfg.model_settings()},
        "seed": ccfg.seed,
        "threshold": ccfg.threshold,
        "data_fingerprint": fp,
        "tie_break": "highest mean over seeds; candidates whose seed range "
        "overlaps the top range are tied; the simplest tied model is chosen",
        "seed_repeats": [
            {k: r[k] for k in ("name", "mean", "min", "max", "values")}
            | {"tied_with_top": r in tied}
            for r in seed_summary
        ],
        "baseline_valid": bmetrics,
        "valid": valid_m,
        "test_scored_once": True,
        "test": test_m,
        "baseline_test": base_test,
    }
    (reports / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"\nChosen: {chosen['name']}  ({CHOOSE_ON} seed mean {chosen['mean']:.4f})")
    print(f"Test {CHOOSE_ON} (scored once): {test_m[CHOOSE_ON]:.4f}")
    return final


def save_model(cfg: Config) -> str:
    """Fit cfg on the training rows and save it as the next version.

    Test metrics are copied from reports/final.json only when cfg is the chosen
    model; the test rows are never scored again here.
    """
    split = split_data(load_data(), cfg.seed)
    model, valid_m = fit_and_score(cfg, split)
    _, base_valid = baseline_score(split, cfg.threshold)
    final_path = Path(cfg.reports_dir) / "final.json"
    test_m = base_test = None
    if final_path.exists():
        final = json.loads(final_path.read_text(encoding="utf-8"))
        mine = {"model_type": cfg.model_type, **cfg.model_settings()}
        if (
            final["chosen_settings"] == mine
            and final["seed"] == cfg.seed
            and final["threshold"] == cfg.threshold
        ):
            test_m, base_test = final["test"], final["baseline_test"]
    meta = {
        "name": describe(cfg),
        "settings": cfg.to_dict(),
        "chosen_on": CHOOSE_ON,
        "data_fingerprint": fingerprint(split.train),
        "split_sizes": {p: len(getattr(split, p)) for p in ("train", "valid", "test")},
        "code_version": git_commit(),
        "library_versions": library_versions(),
        "valid_metrics": valid_m,
        "baseline_valid_metrics": base_valid,
        "test_metrics": test_m,
        "baseline_test_metrics": base_test,
    }
    version = save_version(model, meta, cfg.registry_dir, card_text_fn=render_card)
    print(f"Saved {describe(cfg)} as {cfg.registry_dir}/{version}")
    return version


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="stationwatch")
    p.add_argument("command", choices=["sweep", "save", "show"])
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE")
    args = p.parse_args(argv)
    try:
        cfg = load_config(args.config, parse_overrides(args.set))
    except ConfigError as err:
        print(f"Configuration error: {err}", file=sys.stderr)
        return 2
    if args.command == "show":
        print(json.dumps(cfg.to_dict(), indent=2))
    elif args.command == "sweep":
        run_sweep(cfg)
    else:
        save_model(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
