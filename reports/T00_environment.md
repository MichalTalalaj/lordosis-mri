# Environment check

PyTorch detected the graphics card and the project found the dataset. The check counted folders without opening scans.

Regenerate with `uv run python -m lordosis.env_report`.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Python and PyTorch | PASS | 3.11.17 and 2.11.0+cu128 |
| GPU and CUDA | PASS | NVIDIA GeForce RTX 5070, CUDA 12.8, available: True |
| Data root found | PASS | 173 subject folders |
| Project tests | PASS | 41 passed |
| Private files in Git status or index | PASS | 0 |
