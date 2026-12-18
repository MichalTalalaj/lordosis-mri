# Results package

Of 173 folders, 115 scans qualified, with 92 for development and 23 for testing. ResNet-18 had the lowest test MAE at 5.2° compared with 7.4° for the training mean. The [checklist](final/TRIPOD_AI_CHECKLIST.md) identifies missing study details.

Rebuild with `uv run python -m lordosis.report` using the saved task reports, test metrics, final configuration and local figure archive in `cache/report_figures`. The first build archives the existing exports, including private panels. Keep that archive when rebuilding from an empty output folder.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Checklist coverage and uniqueness | PASS | 52 items in official order |
| Rendered estimates and bounds against metrics.json | PASS | 10 seeded spot checks and all 93 displayed overall values across results and headlines |
| Test count against saved metrics | PASS | 23 scans |
| Table exports | PASS | 16 CSV and Markdown pairs |
| Catalogued figure pairs | PASS | 53 PNG and PDF pairs |
| Local links | PASS | 195 destinations resolved |
| Saved pytest suite including clean build and tampering checks | PASS | 74 tests |
