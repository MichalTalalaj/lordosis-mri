# Sagittal MRI manifest

Of 173 folders, 160 have a sagittal image and mask after removing duplicates. These scans still need an anatomy check before angle measurement.

T01 · TRIPOD+AI items 5a, 5b, 6b, 11, 20a

## Filtering

| Stage | Remaining |
|---|---:|
| Folders | 173 |
| Sagittal image | 169 |
| Mask also present | 161 |
| Non-duplicate | 160 |

| Excluded alias | Reason |
|---|---|
| P005 | missing mask |
| P014 | missing mask |
| P020 | missing sagittal image |
| P023 | missing mask |
| P047 | duplicate image P036 |
| P068 | missing sagittal image |
| P088 | missing mask |
| P097 | missing mask |
| P100 | missing mask |
| P107 | missing mask |
| P111 | missing mask |
| P119 | missing sagittal image |
| P172 | missing sagittal image |

## Metadata

Study years span 2013–2018 across available sagittal headers. Missing totals include absent scans and discarded values. Unknown weighting counts as missing.

| Field | Missing across folders | Discarded | Missing among usable |
|---|---:|---:|---:|
| age | 13 | 1 | 7 |
| sex | 5 | 1 | 0 |
| manufacturer | 13 | 9 | 9 |
| model | 13 | 9 | 9 |
| field_strength_T | 4 | 0 | 0 |
| study_year | 4 | 0 | 0 |
| weighting | 13 | 0 | 9 |

Age and sex were cleared for P047 because DATASET_REPORT.md documents conflicting identities. Anonymized scanner names and models were treated as missing. Only sagittal headers were read. Year-only dates were accepted. Weighting requires an explicit sequence, protocol or series label.

Sagittal headers with recorded field strength include 168 folders at 1.5 T and 1 folder at 3.0 T.

## Subject groups

172 groups across all folders. 171 groups of size 1, 1 group of size 2.

- PatientID shared by P036, P047
- StudyInstanceUID shared by P036, P047
- image_hash shared by P036, P047

Study identifiers were compared in full, including those flagged by pydicom for excess length. The shared placeholder PatientID was ignored. The following lists compare its members with the anonymized scanner records.

- Shared ID — P001, P006, P008, P009, P015, P109, P137, P162, P173
- Anonymized manufacturer — P001, P006, P008, P009, P015, P109, P137, P162, P173

## Verification

| Check | Result | Evidence |
|---|---|---|
| Duplicate and group | PASS | P047 → P036, group P036 |
| Stable alias mapping | PASS | 173 folders |
| Placeholder matches anonymized manufacturer | PASS | 9 shared, 9 anonymized |
| missing sagittal image | PASS | 173 − 4 = 169 |
| missing mask | PASS | 169 − 8 = 161 |
| duplicate image | PASS | 161 − 1 = 160 |
| Usable rows | PASS | 160 |
| Automated tests | PASS | 42 of 42 passed |
| Private paths ignored by Git | PASS | 4 of 4 ignored |
