# Automatic reference angles

The masks yielded a lower-back curve angle for 152 of 160 usable scans. The automatic checks retained 115 and excluded 45. These angles come from the shapes in the masks and have no independent radiologist measurement for comparison.

## How the angle was measured

Within ±3 slices of the geometric centre, the algorithm selects the largest canal area. If the canal is absent, it uses the largest labelled area. Ties favour the nearest slice to the centre, then the lower index.

Bone and disc regions are separated using 8-neighbour connectivity. Regions smaller than 20 mm² are discarded. The remaining regions are ordered by the height of their centres. A link requires a unique disc between consecutive bones that touches both, including diagonal contact.

Starting from the bottom, the first link with a lower bone at least 0.8 times the median bone area defines S1. The algorithm follows successive links up to L1. If this chain is incomplete, it tries the remaining slices in the same window in ranked order. It stops at the first complete chain and applies all checks there, including comparison with its immediate neighbours. If no chain is complete, the original slice stays in the gallery as excluded.

The algorithm fits the upper edge touching the disc above each target bone. If the upper disc cannot be identified at L1, the first bone pixel in each column supplies that edge.

The fit uses the central 80% of each edge in millimetres and minimises perpendicular distances. Tilt is positive when the front is lower. Lumbar lordosis (LL) equals S1 tilt minus L1 tilt. The masks do not independently verify level numbering.

![Artificial example of the two endplate fits](final/figures/T03_schematic.png)

## Automatic exclusions

Any flag excludes a volume. Counts can overlap. A failed chain on either neighbouring slice prevents confirmation of the selected measurement. Fit error, angle range, merged bones and distance from the image edge refer to the selected slice only.

| Flag | Rule | Volumes |
|---|---|---:|
| chain_broken | Missing link, incomplete chain or unmeasurable edge | 14 |
| s1_not_sacrum_like | Links exist but no lower bone meets the size rule | 0 |
| high_residual | Either root mean square fit error exceeds 1.5 mm | 2 |
| slice_unstable | Either adjacent angle differs by more than 5.0° | 27 |
| out_of_range | LL outside 0.0° to 90.0° | 2 |
| truncated_at_border | Any pixel used in the final L1 or S1 fit lies within 2 pixels of any image edge, inclusive | 2 |
| merged_bone | Any L1–L5 height exceeds 1.5 times the median of the others, or an internal disc fragment is present | 5 |

Of 9 scans missing a complete chain on the preferred slice, 1 had a complete chain elsewhere in the search window and 0 passed all checks. The list of slice changes includes P096 (slice 7 to 9, chain_broken, high_residual, out_of_range).

A merged bone can shift the level count. The check compares superior-to-inferior heights in millimetres and looks for a retained disc component outside the chain whose entire vertical span lies strictly inside a lumbar bone’s span. The flag caught P003, P053, P072, P092, P093. Height alone accounted for 0, a fragment alone for 2 and both for 3.

The border check measures the shortest distance from the points remaining after trimming to the outermost row or column. A cut-off bone can make the image frame look like a straight endplate. The scans flagged by this check were P053, P173. The border flag alone excluded 1 of them.

The sacrum reached the bottom edge in 69 scans. Contact elsewhere on a bone can leave the fitted edge fully visible. Of the retained scans, 60 had such contact and would have been excluded by the previous whole-bone rule.

Of 155 scans with an S1 assignment, 68 selected a different bone from the lowest retained bone on the same slice. This includes 46 retained scans. There was no anchor to compare in 5 scans. The upper-edge fallback was used in 3 selected slices.

## Included angles under the specified rules

Median LL was 46.0° with an interquartile range of 41.0° to 51.8°. The full range was 12.9° to 69.9°. The median absolute difference from a neighbour was 1.7° across all measurable pairs and 1.6° after exclusions. Each available neighbour contributes separately.

![Distribution of included reference angles](final/figures/T03_distribution.png)

Regenerate from the saved CSV and JSON with `uv run python -m lordosis.labels_report`.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Aligned sagittal PIR pairs with spacing in mm | PASS | 160/160 |
| Saved thresholds match the configuration | PASS | 9 settings |
| Exactly one row per usable alias | PASS | 160 rows for 160 usable volumes |
| Readable QC PNGs for usable aliases | PASS | 160/160 |
| Slice ranking and first complete chain, keeping original if none | PASS | 160/160 choices reproduced |
| Lumbar heights and internal disc levels from independent component bounds | PASS | 152 complete chains, 0 disagreements |
| Gallery covers the same aliases, flagged first | PASS | 160 thumbnails |
| Exclusion reasons recomputed from saved measurements | PASS | 160/160 rows agree across 7 rules |
| Inclusion agrees with absence of flags | PASS | 160/160 |
| Finite included angles | PASS | 115/115 |
| Both neighbours measured for included volumes | PASS | 230/230 pairs, median absolute change 1.6° |
| Neighbour agreement across all measurable pairs | PASS | 296/320 pairs, median absolute change 1.7° |
| Pytest including the original geometry tests | PASS | 47 passed, including 9 geometry tests |
| Independent bounding boxes confirm whole-bone contact for comparison | PASS | 307 assigned bones, 0 disagreements |
| Fit margins reconstructed from separately labelled masks | PASS | 304 fits, 0 disagreements |
| Border flag agrees with L1 and S1 fit margins on the measurement slice | PASS | 160/160 flags correct, both levels checked in 115/115 retained, 0 retained within the border margin |
| L1 fits entirely on the top image edge excluded | PASS | 0 retained of 2 such fits |
