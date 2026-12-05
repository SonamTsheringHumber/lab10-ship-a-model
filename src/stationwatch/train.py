"""Build, fit and score models. The measure we choose on is average precision."""

from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config
from .data import Split

CHOOSE_ON = "average_precision"


def build_model(cfg: Config):
    if cfg.model_type == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=cfg.logreg_c, max_iter=2000, random_state=cfg.seed),
        )
    return RandomForestClassifier(
        n_estimators=cfg.forest_n_estimators,
        max_depth=cfg.forest_max_depth,
        min_samples_leaf=cfg.forest_min_samples_leaf,
        random_state=cfg.seed,
        n_jobs=1,
    )


def build_baseline():
    return DummyClassifier(strategy="most_frequent")


def score(model, X, y, threshold: float) -> dict[str, float]:
    """Metrics for one set of rows. Rounded so reruns compare exactly."""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(y)) == 2
    return {
        "average_precision": round(float(average_precision_score(y, proba)), 6),
        "roc_auc": round(float(roc_auc_score(y, proba)), 6) if has_both else 0.5,
        "recall": round(float(recall_score(y, pred, zero_division=0)), 6),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 6),
        "accuracy": round(float(accuracy_score(y, pred)), 6),
        "empty_stations": int(tp + fn),
        "missed_empty": int(fn),
        "false_alarms": int(fp),
        "caught_empty": int(tp),
    }


def fit_and_score(cfg: Config, split: Split, part: str = "valid"):
    """Fit on training rows, score on `part` (validation unless told otherwise)."""
    model = build_model(cfg)
    X, y = split.xy("train")
    model.fit(X, y)
    return model, score(model, *split.xy(part), cfg.threshold)


def baseline_score(split: Split, threshold: float, part: str = "valid"):
    model = build_baseline()
    model.fit(*split.xy("train"))
    return model, score(model, *split.xy(part), threshold)
