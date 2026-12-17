"""Check the local GPU and dataset without reading any images."""

import platform

import torch
import yaml

from lordosis.config import get_data_root


def main() -> int:
    """Show environment details and fail if the GPU or dataset is unavailable."""
    print(f"Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__}")
    available = torch.cuda.is_available()
    print(f"CUDA: {torch.version.cuda}, available: {available}")
    print("GPU:", torch.cuda.get_device_name() if available else "unavailable")

    try:
        root = get_data_root()
        count = sum(path.is_dir() for path in root.iterdir())
    except (OSError, ValueError, yaml.YAMLError):
        print("Check LORDOSIS_DATA_ROOT or data_root in configs/paths.yaml")
        return 1
    print("Data root found:", root)
    print("Subject folders:", count)
    return 0 if available and count else 1


if __name__ == "__main__":
    raise SystemExit(main())
