# Model card: stationwatch v0002

## Intended use

Estimates the chance that a Lakeshore Bike Share station runs out of bikes in the next hour, so the operations team can send a van early. The app raises a warning at a chance of 0.35 or more. It supports a dispatcher's decision; it does not replace one. Not for pricing, staff assessment or any use on real riders' data.

## Model

- Logistic regression on standardised inputs (C = 0.1), seed 0.
- Chosen on validation **average_precision** (average precision), because about one station-hour in four runs empty and accuracy rewards a model that never warns.
- Model file SHA-256: `5523f2c1807d3f54a99dce90a5b6f019d883dc7834091b8f592758ab83976f01`
- Code version: `cfc37293c207ba08c59d16b75774b7b52b098a0e`
- Libraries: python 3.12.16, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, joblib 1.6.0, PyYAML 6.0.3, gradio 6.33.0

## Data

- 6,000 **invented** station-hours from `bike_data.make_station_hours()` with default arguments; label `runs_empty`.
- Stratified 60/20/20 split with seed 0: 3600 training, 1200 validation, 1200 test rows.
- Training-row fingerprint (SHA-256): `6e28c6912b45adad5135e08efe1519377bdf38d8db447b1f12512bdd1218627f`

## Results

Validation rows (warning threshold 0.35):

| Model | Avg precision | ROC AUC | Recall | Precision | Accuracy | Missed empty | False alarms |
|---|---|---|---|---|---|---|---|
| Most-common-label baseline | 0.252 | 0.500 | 0.0% | 0.0% | 74.8% | 302 of 302 | 0 |
| This model (v0002) | 0.744 | 0.898 | 74.5% | 61.8% | 82.0% | 77 of 302 | 139 |

Test rows, **scored once**, after the model was chosen on validation:

| Model | Avg precision | ROC AUC | Recall | Precision | Accuracy | Missed empty | False alarms |
|---|---|---|---|---|---|---|---|
| Most-common-label baseline | 0.252 | 0.500 | 0.0% | 0.0% | 74.8% | 302 of 302 | 0 |
| This model (v0002) | 0.794 | 0.921 | 80.8% | 68.9% | 86.0% | 58 of 302 | 110 |

Where it does worst: on the test rows it misses 58 of 302 stations that ran empty (19.2%) and raises 110 false alarms. The baseline has 74.8% accuracy yet catches no empty station at all.

## Limits

- Trained and tested only on invented data. It has not seen a real station, a real rider or a real day.
- It has not seen hours before 05:00 or after 22:00, temperatures far outside about -15 to 45 C, more than a few mm of rain, or station sizes other than 15, 19, 23, 27 and 35 docks.
- It does not know about holidays, seasons, station location, nearby stations or how many vans are free.
- One-hour horizon only. Probabilities have not been checked for calibration over time, and drift is not monitored.
- The app checks inputs are in range but cannot tell if they are true.
