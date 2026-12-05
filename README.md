# stationwatch: will this station run out of bikes?

Model card: [registry/v0002/MODEL_CARD.md](registry/v0002/MODEL_CARD.md)

Run: `MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve`
(PowerShell: `$env:MODEL_ROOT = "registry"; $env:MODEL_VERSION = "v0002"; python -m stationwatch.serve`)

## What it does

StationWatch estimates the chance that a Lakeshore Bike Share station runs out
of bikes in the next hour, so the operations team can send a van early. It is
trained on 6,000 invented station-hours from `bike_data.py` and served as a
Gradio app on port 7860. The shipped version is **v0002**, a logistic regression.

## How to run it (conda, the sweep, the app, pytest)

Run every command from the repository root (`bike_data.py` lives there).

```bash
conda env create -f environment.yml
conda activate lab10-ship-a-model

# recreate reports/results.csv and reports/final.json
python -m stationwatch.cli sweep --config configs/base.yaml

# save a new version (never overwrites; becomes the next vNNNN)
python -m stationwatch.cli save --config configs/base.yaml --set logreg_c=0.1

# the app
MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve

# checks
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

## Configuration (the order of precedence, and .env.example)

All settings live in one frozen `Config` dataclass (`src/stationwatch/config.py`)
that is checked when it is built. Settings are read in this order, weakest first:

1. defaults in the code
2. a YAML file (`configs/base.yaml`, `configs/forest.yaml`)
3. `STATIONWATCH_*` environment variables, e.g. `STATIONWATCH_SEED=1`
4. command-line values, e.g. `--set seed=2 model_type=forest`

Settings: `seed`, `model_type` (`logreg` or `forest`), `logreg_c`,
`forest_n_estimators`, `forest_max_depth`, `forest_min_samples_leaf`,
`threshold`, `runs_dir`, `registry_dir`, `reports_dir`. A misspelled or invalid
setting stops the run with a clear message, for example
`Unknown setting 'model_typ' in command-line overrides. Did you mean 'model_type'?`
Use `python -m stationwatch.cli show` to print the final settings.

`.env.example` names the app's settings (`MODEL_ROOT`, `MODEL_VERSION`) with no
secret values. Copy it to `.env` if you like; `.env` is ignored by Git. This
project needs no tokens or passwords.

## Data and split

`make_station_hours()` is called with its default arguments: 6,000 rows, eight
inputs, label `runs_empty`. About 25.2% of rows are labelled 1. The rows are split
once, stratified 60/20/20 (3,600 / 1,200 / 1,200) with the seed from the Config,
before anything is fitted. A SHA-256 fingerprint of the training rows is stored
with every run and every version (seed 0:
`6e28c6912b45adad5135e08efe1519377bdf38d8db447b1f12512bdd1218627f`).

## Experiments (what you tried, how you chose, the seeds)

**Measure.** I choose on validation **average precision** (area under the
precision-recall curve). Only a quarter of rows run empty, so a model that always
says "no" gets 74.8% accuracy while catching no empty station. Average precision
for that baseline is 0.252, the share of positives, so it cannot flatter it.

**Sweep.** The most-common-label baseline, then 8 runs: logistic regression with
C = 0.01, 0.1, 1, 10 and four random forests (depth 4 to 20). Every run is
appended to `runs/runs.jsonl` with its settings, data fingerprint, Git commit and
validation metrics. The full table is in `reports/results.csv`.

| Candidate (seed 0) | Validation avg precision |
|---|---|
| Baseline (most common label) | 0.252 |
| logreg C=0.1 | 0.744 |
| logreg C=0.01 | 0.743 |
| logreg C=1 | 0.743 |
| logreg C=10 | 0.743 |
| forest n=200 depth=8 leaf=5 | 0.732 |
| forest n=300 depth=12 leaf=2 | 0.727 |
| forest n=300 depth=20 leaf=1 | 0.724 |
| forest n=100 depth=4 leaf=10 | 0.719 |

**Seeds.** The top three and the best forest were repeated on seeds 0, 1 and 2
(each seed gives a new split and a new model):

| Candidate | Mean | Range |
|---|---|---|
| logreg C=0.1 | 0.757 | 0.740 – 0.787 |
| logreg C=1 | 0.756 | 0.739 – 0.786 |
| logreg C=0.01 | 0.756 | 0.738 – 0.786 |
| forest depth=8 | 0.741 | 0.732 – 0.754 |

All four ranges overlap, so they are **effectively tied**. Tie-break rule, fixed
before the test rows were scored: prefer the simplest tied model, then the highest
mean. That gives logistic regression with C = 0.1. The test rows were then scored
once, for this model only (`reports/final.json`): average precision 0.794,
recall 80.8%, 58 of 302 empty stations missed, 110 false alarms.

## Versions (what each version is, and the pickle warning)

| Version | Model | Validation avg precision | Test |
|---|---|---|---|
| v0001 | random forest, 200 trees, depth 8 (runner-up kind) | 0.732 | not scored |
| v0002 | logistic regression, C = 0.1 (**chosen, shipped**) | 0.744 | 0.794, scored once |

Each `registry/vNNNN/` holds `model.joblib`, `metadata.json` (settings, metrics,
data fingerprint, library versions, SHA-256 of the model file) and `MODEL_CARD.md`.
A save always creates the next folder and never overwrites. Loading refuses a
model file whose hash does not match `metadata.json`.

**Pickle warning.** `model.joblib` files are pickles, and loading a pickle can run
any code inside it. Only load model files this project saved itself. Never load a
`.joblib` file from another person or the internet: the hash check catches a
damaged file, but anyone who can change the file can also change the hash.

## Running the app (environment variables, which version you ship)

The app reads `MODEL_ROOT` (default `registry`) and `MODEL_VERSION` (default
`latest`). **The shipped version is v0002.** Always set `MODEL_VERSION=v0002`
explicitly: if you save a new version and forget to change it, the app keeps
serving the old one without telling you. A version that does not exist stops the
app with a message that names the available versions. Out-of-range or missing
inputs give a plain message, not an error trace. Evidence is in
`reports/app_check.txt`.

## Tests

`python -m pytest` runs 16 tests (in `tests/`, about 3 seconds), including
parametrized tests. They cover: config precedence (file, env, override); invalid
and misspelled settings; split sizes and no overlap; identical metrics and
fingerprint for the same seed and a different fingerprint for a new seed; the
model beating the baseline; the run log and best run; two saves giving two
versions with load by name and latest; a damaged model file being refused; the
model card headings and baseline; and the app's probability and clear errors.

## Limitations

- Invented data only. Nothing here has been checked on a real station.
- It misses about one empty station in five on the test rows and raises roughly
  one false alarm for every two correct warnings at the 0.35 threshold.
- It has not seen hours outside 05:00–22:00, unusual weather, other station
  sizes, holidays, seasons, station location or neighbouring stations.
- Probabilities have not been checked for calibration over time, and there is no
  drift monitoring.
