# StationWatch hand-over note

**To:** Operations lead, Lakeshore Bike Share

## What it is

StationWatch gives the chance that a station runs out of bikes in the next hour.
At 0.35 or more it shows "send a van". I am shipping **v0002**, a logistic
regression (C = 0.1). Start it from the repository root with:

`MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve`

## How I chose it

About one station-hour in four runs empty, so a model that always says "no" is
74.8% accurate and catches none. I chose on validation **average precision**,
where that baseline scores 0.252. I tried four logistic regressions and four
random forests. The best logistic regression scored 0.744 and the best forest
0.732. Over three seeds, the top three logistic regressions and the best forest
all have overlapping ranges, so they are effectively tied. I broke the tie by
taking the simplest model, then the highest mean.

## What it scores

Validation average precision over seeds 0–2: mean 0.757, range 0.740 to 0.787.
On the test rows, scored once after the choice: average precision 0.794, ROC AUC
0.921, recall 80.8%. The figure accuracy hides: the do-nothing baseline is 74.8%
accurate but misses **all 302** empty stations; StationWatch misses 58.

## How to trace and repeat it

Settings are in `configs/` and each version's `metadata.json`, which also records
the training-row fingerprint, the library versions and the model file's hash.
Every run is in `runs/runs.jsonl`. `python -m stationwatch.cli sweep` recreates
`reports/` with the same numbers.

## Where it fails, and what I did not test

- It misses about one empty station in five (58 of 302 on the test rows).
  Do not stop routine checks.
- It gives about one false alarm for every two correct warnings (110 against
  244). Raising the threshold cuts false alarms but misses more empty stations;
  tell me which costs you more.
- It is trained on **invented** data only. I have not tested it on real stations,
  holidays, special seasons, unusual weather, hours outside 05:00–22:00, or
  station sizes other than 15–35 docks.
- It looks at one station at a time and does not know where your vans are.
- I did not check it over time, so its accuracy could drift. Watch its warnings
  against what happens for the first weeks.
