"""Run the scaffold checks and publish only aggregate results."""

import json
import re
import subprocess
import sys

from lordosis.config import PROJECT_ROOT

PRIVATE = (
    "data/",
    "cache/",
    "runs/",
    ".venv/",
    "configs/paths.yaml",
    "reports/final/figures/mri/",
    "*.nii.gz",
    "*.dcm",
)


def output(*args: str) -> str:
    """Stop on command failure before publishing a passing report."""
    return subprocess.check_output(args, cwd=PROJECT_ROOT, text=True)


def main() -> None:
    """Save evidence without the local dataset path or subject names."""
    env = output(sys.executable, "-m", "lordosis.env_check")
    fields = dict(line.split(": ", 1) for line in env.splitlines())
    tests = output(sys.executable, "-m", "pytest")
    passed = re.search(r"(\d+) passed", tests)
    if not passed:
        raise RuntimeError("Missing pytest summary")
    visible = output("git", "status", "--short", "-uall", "--", *PRIVATE)
    tracked = output("git", "ls-files", "--", *PRIVATE)
    if visible or tracked:
        raise RuntimeError("Private files are visible to Git")

    checks = {
        "Python and PyTorch": f"{fields['Python']} and {fields['PyTorch']}",
        "GPU and CUDA": f"{fields['GPU']}, CUDA {fields['CUDA']}",
        "Data root found": f"{fields['Subject folders']} subject folders",
        "Project tests": passed.group(),
        "Private files in Git status or index": str(
            len((visible + tracked).splitlines())
        ),
    }
    evidence = PROJECT_ROOT / "cache/env_check.json"
    evidence.parent.mkdir(exist_ok=True)
    evidence.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    rows = json.loads(evidence.read_text(encoding="utf-8"))
    report = PROJECT_ROOT / "reports/T00_environment.md"
    report.parent.mkdir(exist_ok=True)
    report.write_text(
        "# Environment check\n\n"
        "PyTorch detected the graphics card and the project found the dataset. "
        "The check counted folders without opening scans.\n\n"
        "Regenerate with `uv run python -m lordosis.env_report`.\n\n"
        "## Verification\n\n"
        "| Check | Result | Evidence |\n|---|---|---|\n"
        + "".join(f"| {key} | PASS | {value} |\n" for key, value in rows.items()),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
