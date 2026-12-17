# Lumbar lordosis from MRI

This course project estimates the L1–S1 angle from a single sagittal T2 MRI slice.

## Windows setup

Use 64-bit Windows with uv and an NVIDIA driver compatible with CUDA 12.8.
From the repository root in PowerShell, run

```powershell
uv python install 3.11
uv sync --locked
```

Set the path to the folder directly containing the subject directories.
Replace the example with your local path. This setting lasts for the current shell.

```powershell
$env:LORDOSIS_DATA_ROOT = 'D:\datasets\lumbar'
uv run python -m lordosis.env_check
uv run pytest
```

For a persistent setting, copy `configs/paths.example.yaml` to
`configs/paths.yaml` and edit `data_root`. Existing local settings can be
edited directly. The environment variable takes priority. Relative paths
start at the repository root.

The check prints the local path, GPU, CUDA and Python package details, and
the number of subject folders. Keep the output private. It counts directories
without opening images. Tests use temporary folders and require no patient data.
Keep raw files read-only and outside Git, under `data/` or outside this repository.
