# Presentation figures

The [presenter guide](final/FIGURES.md) pairs each slide with a figure and a sentence to say. The plots use saved predictions and scores. The original MRI panels remain private and retain their original embedded titles.

Rebuild with `uv run python -m lordosis.report`. Keep the saved task summaries and figure archive for the existing package. The slide data come from saved CSV and JSON exports. The independent audit remains a record of the earlier package.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Slide exports and guide | PASS | 8 widescreen PNG/PDF pairs and 11 speaking prompts |
| Plotted data and table agreement | PASS | 734 coordinates and values checked against saved predictions, trial records and verified summary data |
| Text bounds and font sizes | PASS | 342 text boxes across both formats, no collisions or clipping |
| Test isolation | PASS | Image and checkpoint guard active, no model imports, all 4 test log entries unchanged by SHA-256 |
| Audit item 7 · numerical consistency | PASS | Overall estimates, paired intervals, map scores and subgroup MAEs checked against saved exports |
| Audit item 8 · clean build | PASS | 159 package files identical byte for byte, excluding the independent audit |
| Audit item 9 · privacy | PASS | 217 tracked and pending paths checked for private directories, file types, identifiers and figure inventory. Only the synthetic schematic embeds a raster in its PDF. |
| Saved report and metrics tests | PASS | 8 tests including tampering and layout checks |
