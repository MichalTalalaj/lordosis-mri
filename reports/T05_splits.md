# Dataset and validation plan

Of 173 folders, 115 scans met the inclusion rules. The team can use 92 scans for model development and has reserved 23 for final testing.

## Participant flow

![Participant flow](final/figures/T05_flow.png)

Each excluded scan counts once, under its first recorded geometry flag where applicable.
The optional review recorded 0 explicit verdicts and removed 0 additional scans.
Blank or absent verdicts leave eligibility unchanged and cannot confirm that a scan was reviewed.

We used all eligible data without a formal sample-size calculation.
**[TEAM TO FILL: any justification required by the course]**

## Allocation

We divided subject groups into quintiles by mean lumbar lordosis (LL) and reserved 20% of groups by stratified random sampling.
StratifiedGroupKFold used the same quintiles to divide the remaining groups into 5 folds.
Both steps used seed 42. Each fold serves once as validation while the others supply training data.
The [frozen assignments](../splits/splits.csv) label development rows as train.

## Characteristics

Counts refer to scans unless marked as groups. Age brackets show the lower and upper quartiles.
Missing values are omitted from numerical summaries.

| Characteristic | Overall | Development | Test |
|---|---:|---:|---:|
| Volumes | 115 | 92 | 23 |
| Subject groups | 115 | 92 | 23 |
| Age in years, median (IQR) | 57.0 (41.5–68.0) | 58.0 (45.0–68.0) | 43.0 (37.5–61.0) |
| Age missing | 5 | 5 | 0 |
| Sex · F | 55 | 41 | 14 |
| Sex · M | 60 | 51 | 9 |
| Sex missing | 0 | 0 | 0 |
| Manufacturer · Philips Healthcare | 108 | 87 | 21 |
| Manufacturer missing | 7 | 5 | 2 |
| Scanner · Ingenia | 108 | 87 | 21 |
| Scanner missing | 7 | 5 | 2 |
| Field strength (T) · 1.5 | 114 | 92 | 22 |
| Field strength (T) · 3.0 | 1 | 0 | 1 |
| Field strength (T) missing | 0 | 0 | 0 |
| Study years | 2013–2018 | 2013–2018 | 2013–2018 |
| Study year missing | 0 | 0 | 0 |
| LL in degrees, mean (SD) | 46.5 (9.2) | 46.8 (8.7) | 45.2 (10.9) |
| LL in degrees, range | 12.9–69.9 | 26.1–69.9 | 12.9–59.1 |

![Reference angle distributions](final/figures/T05_angles.png)

Regenerate with `uv run python -m lordosis.splits`.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Eligible aliases present exactly once with original group | PASS | 115 of 115 |
| Groups confined to one partition and fold | PASS | 115 of 115 |
| Test groups held out | PASS | 23 of 115 |
| Test aliases without a fold | PASS | 23 of 23 |
| Development aliases with valid folds | PASS | 92 across 5 folds |
| Saved assignments match regeneration | PASS | 115 rows |
