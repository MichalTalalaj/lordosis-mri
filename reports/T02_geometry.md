# Synthetic endplate geometry

Across 6 artificial masks, the largest error in the curve angle was 0.2°. These tests check how the measurement works on known shapes. They cannot establish accuracy on patient scans.

The curve angle (LL) is the sacral tilt minus the upper lumbar tilt. A negative result indicates a curve in the opposite direction. Each angle cell shows the known value followed by the measured value in degrees.

| Case | AP × SI (mm) | L1 tilt | S1 tilt | LL |
|---|---:|---:|---:|---:|
| Reference | 0.5 × 0.5 | -5.0 → -5.0 | 40.0 → 40.0 | 45.0 → 45.0 |
| Unequal spacing | 0.5 × 0.9 | -5.0 → -5.0 | 40.0 → 40.0 | 45.0 → 45.0 |
| Kyphosis | 0.5 × 0.5 | 20.0 → 20.1 | -10.0 → -10.0 | -30.0 → -30.0 |
| Jagged edges | 0.5 × 0.5 | -5.0 → -5.0 | 40.0 → 39.9 | 45.0 → 44.9 |
| Rotation +15° | 0.5 × 0.5 | -20.0 → -20.0 | 25.0 → 25.0 | 45.0 → 45.0 |
| Rotation -15° | 0.5 × 0.5 | 10.0 → 9.9 | 55.0 → 55.0 | 45.0 → 45.2 |

## Verification

| Check | Result | Evidence |
|---|---|---|
| Reference maximum tilt or LL error | PASS | 0.0° ≤ 1.0° |
| Unequal spacing maximum tilt or LL error | PASS | 0.0° ≤ 1.0° |
| Kyphosis maximum tilt or LL error | PASS | 0.1° ≤ 1.0° |
| Jagged edges maximum tilt or LL error | PASS | 0.1° ≤ 2.0° |
| Rotation +15° maximum tilt or LL error | PASS | 0.0° ≤ 1.0° |
| Rotation +15° change in LL | PASS | 0.0° ≤ 1.0° |
| Rotation -15° maximum tilt or LL error | PASS | 0.2° ≤ 1.0° |
| Rotation -15° change in LL | PASS | 0.1° ≤ 1.0° |
| Full pytest suite including contact, fallback, trimming, RMS and invalid inputs | PASS | 16 passed |
