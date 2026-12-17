# Preprocessing and training images

Each model sees a single side view of the lower spine. All required landmarks stayed in view. We kept the planned movement and zoom limits.

## Predictor and preparation

We use the sagittal T2 slice saved as `slice_idx` during reference measurement. Within 3 slices of the middle, candidates are ranked by spinal canal area (total labelled area if the canal is absent throughout), then proximity to the middle and lower index. The first complete vertebral chain is used. This selection depends on the reference masks. The model receives only MRI intensities.

Header spacing determines a centred 280 × 280 mm square sampled bilinearly at 0.8 mm in both directions. Outside the scan we pad with zeros. We clip each resulting slice at its own 0.5th and 99.5th percentiles, map to [0, 1] and cache as float16. We resize bilinearly to 448 × 448 for ResNet or 518 × 518 for DINOv2, repeat grayscale across three channels and apply fixed ImageNet means and standard deviations in float32.

## Training variation

Training defaults to `augment: light` and can use `none`. Independent uniform draws vary brightness and contrast by ±10%, gamma from 0.9 to 1.1, isotropic scale from 0.95 to 1.05 and translation by ±3% per axis. This mimics small changes in appearance and positioning while preserving angles. Validation and test skip augmentation. Test behaviour was checked with synthetic data only.

For each development slice we applied 20 paired draws (seed 42) with nearest-neighbour mask sampling. We also tracked every original L1 pixel centre and each S1 superior-endplate point used in the fit, in millimetres before and after movement. Lower sacral pixels may leave the frame. The private grid shows training examples with fold zero held out.

Regenerate from saved outputs with `uv run python -m lordosis.preprocess_audit`.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Frozen groups and folds checked before loading development images | PASS | 92 development volumes |
| Image and mask alignment, reference angles reproduced | PASS | 92/92 |
| Cached shape, precision and intensity range | PASS | 92/92 at 350 pixels per side |
| All required pixels visible in every draw | PASS | 92/92 (100.00%) |
| Paired transformations including original crop | PASS | 1840/1840 (100.00%), minimum clearance 12.19 mm |
| Worst possible simultaneous zoom and shift | PASS | At least 10.30 mm clearance |
| Private training grid exported in both formats | PASS | 16 slices |
| Synthetic endplate angle preserved | PASS | Maximum error 0.029° against ±1° |
| Full suite including paired mapping, tensor shapes, dtype, channels and no validation or test augmentation | PASS | 55/55 tests |
