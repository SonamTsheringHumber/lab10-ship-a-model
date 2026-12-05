"""Tests for stationwatch. Each one runs in a few seconds."""

from dataclasses import replace

import pytest

from bike_data import FEATURES
from stationwatch.card import REQUIRED_HEADINGS, render_card
from stationwatch.config import Config, ConfigError, load_config
from stationwatch.data import fingerprint, load_data, split_data
from stationwatch.registry import (
    ModelIntegrityError,
    VersionNotFoundError,
    library_versions,
    list_versions,
    load_version,
    save_version,
)
from stationwatch.serve import InputError, make_predict_fn, predict_proba
from stationwatch.tracking import RunLog
from stationwatch.train import CHOOSE_ON, baseline_score, fit_and_score

GOOD_INPUT = {
    "hour": 8,
    "weekday": 1,
    "temp_c": 15.0,
    "rain_mm": 0.0,
    "capacity": 23,
    "bikes_now": 3,
    "event_nearby": 0,
    "minutes_since_restock": 300,
}


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def split(data):
    return split_data(data, seed=0)


@pytest.fixture
def small_cfg(tmp_path):
    return Config(
        model_type="logreg",
        runs_dir=str(tmp_path / "runs"),
        registry_dir=str(tmp_path / "registry"),
    )


def _meta(cfg, split, model_metrics, base_metrics):
    return {
        "name": "test",
        "settings": cfg.to_dict(),
        "chosen_on": CHOOSE_ON,
        "data_fingerprint": fingerprint(split.train),
        "split_sizes": {"train": 3600, "valid": 1200, "test": 1200},
        "code_version": "unknown",
        "library_versions": library_versions(),
        "valid_metrics": model_metrics,
        "baseline_valid_metrics": base_metrics,
        "test_metrics": None,
        "baseline_test_metrics": None,
    }


# 1. Configuration precedence (parametrized): file < env < override.
@pytest.mark.parametrize(
    ("env", "override", "expected"),
    [
        ({}, {}, 7),  # file only
        ({"STATIONWATCH_SEED": "11"}, {}, 11),  # env beats file
        ({"STATIONWATCH_SEED": "11"}, {"seed": "23"}, 23),  # override beats env
    ],
)
def test_config_precedence(tmp_path, env, override, expected):
    path = tmp_path / "c.yaml"
    path.write_text("seed: 7\nmodel_type: forest\n")
    cfg = load_config(path, overrides=override, environ=env)
    assert cfg.seed == expected
    assert cfg.model_type == "forest"  # from the file, untouched
    assert Config().seed == 0  # defaults are the weakest layer


# 2. Invalid and misspelled settings stop with a clear message.
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"model_typ": "forest"}, "Did you mean 'model_type'"),
        ({"threshold": "1.5"}, "threshold must be between 0 and 1"),
        ({"model_type": "svm"}, "model_type must be one of"),
        ({"seed": "abc"}, "must be a int"),
    ],
)
def test_bad_settings_stop(overrides, message):
    with pytest.raises(ConfigError, match=message):
        load_config(None, overrides=overrides, environ={})


def test_misspelled_env_variable_stops():
    with pytest.raises(ConfigError, match="Unknown setting 'seeed'"):
        load_config(None, environ={"STATIONWATCH_SEEED": "1"})


# 3. Split sizes and no overlap.
def test_split_sizes_and_no_overlap(data, split):
    assert (len(split.train), len(split.valid), len(split.test)) == (3600, 1200, 1200)
    tr, va, te = (set(p.index) for p in (split.train, split.valid, split.test))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr | va | te) == len(data)
    # stratified: label share nearly identical in each part
    shares = [p["runs_empty"].mean() for p in (split.train, split.valid, split.test)]
    assert max(shares) - min(shares) < 0.01


# 4. Same config -> identical metrics and fingerprint; new seed -> new fingerprint.
def test_reproducible_and_seed_changes_fingerprint(data):
    cfg = Config(model_type="forest", forest_n_estimators=30, forest_max_depth=5)
    a, b = split_data(data, cfg.seed), split_data(data, cfg.seed)
    assert fingerprint(a.train) == fingerprint(b.train)
    assert fit_and_score(cfg, a)[1] == fit_and_score(cfg, b)[1]  # identical
    assert fingerprint(split_data(data, 1).train) != fingerprint(a.train)


# 5. The chosen kind of model beats the most-common-label baseline.
def test_model_beats_baseline(split):
    _, model_m = fit_and_score(Config(model_type="logreg", logreg_c=0.1), split)
    _, base_m = baseline_score(split, 0.35)
    assert model_m[CHOOSE_ON] > base_m[CHOOSE_ON] + 0.3
    assert base_m["recall"] == 0.0 and model_m["recall"] > 0.5


# 6. The run log records runs and finds the best one.
def test_run_log_records_and_finds_best(tmp_path):
    log = RunLog(tmp_path)
    log.log("baseline", {"model_type": "baseline"}, "fp", {CHOOSE_ON: 0.25})
    log.log("a", {"model_type": "logreg"}, "fp", {CHOOSE_ON: 0.70})
    log.log("b", {"model_type": "forest"}, "fp", {CHOOSE_ON: 0.74})
    runs = log.read()
    assert len(runs) == 3
    assert {"data_fingerprint", "code_version", "settings"} <= runs[0].keys()
    assert log.best(CHOOSE_ON)["name"] == "b"


# 7. Two saves -> two versions, no overwrite; load by name and latest.
def test_versions_never_overwrite(small_cfg, split):
    root = small_cfg.registry_dir
    m1, met1 = fit_and_score(small_cfg, split)
    _, base = baseline_score(split, small_cfg.threshold)
    v1 = save_version(m1, _meta(small_cfg, split, met1, base), root)
    cfg2 = replace(small_cfg, logreg_c=0.01)
    m2, met2 = fit_and_score(cfg2, split)
    v2 = save_version(m2, _meta(cfg2, split, met2, base), root)
    assert (v1, v2) == ("v0001", "v0002")
    assert list_versions(root) == ["v0001", "v0002"]
    _, meta1 = load_version(root, "v0001")
    _, latest = load_version(root)
    assert meta1["settings"]["logreg_c"] == 1.0  # v0001 was not overwritten
    assert latest["version"] == "v0002"
    with pytest.raises(VersionNotFoundError, match="v9999.*Available versions"):
        load_version(root, "v9999")


# 8. A damaged model file is refused.
def test_damaged_model_is_refused(small_cfg, split, tmp_path):
    model, met = fit_and_score(small_cfg, split)
    _, base = baseline_score(split, small_cfg.threshold)
    root = small_cfg.registry_dir
    v = save_version(model, _meta(small_cfg, split, met, base), root)
    path = tmp_path / "registry" / v / "model.joblib"
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF  # flip one byte; the file may still unpickle
    path.write_bytes(bytes(data))
    with pytest.raises(ModelIntegrityError, match="Refusing to load"):
        load_version(root, v)


# 9. The model card has the headings and shows the baseline.
def test_model_card(small_cfg, split):
    model, met = fit_and_score(small_cfg, split)
    _, base = baseline_score(split, small_cfg.threshold)
    meta = _meta(small_cfg, split, met, base)
    meta.update(version="v0001", model_sha256="abc")
    text = render_card(meta)
    for heading in REQUIRED_HEADINGS:
        assert f"## {heading}\n" in text
    assert "Most-common-label baseline" in text
    assert "not seen" in text


# 10. The app: a probability for good input, a clear message for bad input.
def test_app_predicts_and_rejects_bad_input(split):
    model, _ = fit_and_score(Config(logreg_c=0.1), split)
    p = predict_proba(model, GOOD_INPUT)
    assert 0.0 <= p <= 1.0
    with pytest.raises(InputError, match="hour must be between 5 and 22"):
        predict_proba(model, GOOD_INPUT | {"hour": 30})
    with pytest.raises(InputError, match="Please fill in: rain_mm"):
        predict_proba(model, GOOD_INPUT | {"rain_mm": None})
    predict = make_predict_fn(model, 0.35)
    assert predict(*[GOOD_INPUT[f] for f in FEATURES]).startswith("Chance")
    bad = GOOD_INPUT | {"bikes_now": 99}
    assert predict(*[bad[f] for f in FEATURES]).startswith("Input problem")
