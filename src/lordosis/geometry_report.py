"""Generate the synthetic geometry report from saved test measurements."""

import argparse
import json
import subprocess
from xml.etree import ElementTree

from lordosis.config import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "runs" / "t02_geometry.json"
REPORT = PROJECT_ROOT / "reports" / "T02_geometry.md"


def verify() -> None:
    """Collect measurements from the same cases that pytest asserts."""
    RESULTS.parent.mkdir(exist_ok=True)
    xml = RESULTS.with_suffix(".xml")
    subprocess.run(
        ["uv", "run", "pytest", "-o", "junit_family=legacy", f"--junitxml={xml}"],
        cwd=PROJECT_ROOT,
        check=True,
    )
    root = ElementTree.parse(xml)
    tests = root.findall(".//testcase")
    cases = [
        json.loads(p.attrib["value"])
        for p in root.findall(".//property[@name='geometry']")
    ]
    if root.findall(".//skipped") or len(cases) != 6:
        raise SystemExit("Incomplete test results")
    results = {"cases": cases, "passed": len(tests)}
    RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")


def render() -> None:
    """Build the angle comparison and verification tables."""
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    cases = data["cases"]
    worst = max(abs(c["actual"][2] - c["expected"][2]) for c in cases)
    lines = [
        "# Synthetic endplate geometry",
        "",
        (
            f"Across {len(cases)} artificial masks, the largest error in the curve angle was {worst:.1f}°. "
            "These tests check how the measurement works on known shapes. "
            "They cannot establish accuracy on patient scans."
        ),
        "",
        (
            "The curve angle (LL) is the sacral tilt minus the upper lumbar tilt. "
            "A negative result indicates a curve in the opposite direction. "
            "Each angle cell shows the known value followed by the measured value in degrees."
        ),
        "",
        "| Case | AP × SI (mm) | L1 tilt | S1 tilt | LL |",
        "|---|---:|---:|---:|---:|",
    ]
    checks = []
    for case in cases:
        pairs = list(zip(case["expected"], case["actual"], strict=True))
        cells = " | ".join(f"{true:.1f} → {actual:.1f}" for true, actual in pairs)
        ap, si = case["spacing"]
        name = case["name"]
        lines.append(f"| {name} | {ap} × {si} | {cells} |")
        error = max(abs(a - b) for a, b in pairs)
        limit = case["tolerance"]
        checks.append(
            (
                name + " maximum tilt or LL error",
                error <= limit,
                f"{error:.1f}° ≤ {limit:.1f}°",
            )
        )
        if case["rotation"]:
            change = case["change"]
            checks.append(
                (
                    name + " change in LL",
                    change <= limit,
                    f"{change:.1f}° ≤ {limit:.1f}°",
                )
            )
    checks.append(
        (
            "Full pytest suite including contact, fallback, trimming, RMS and invalid inputs",
            data["passed"] > 0,
            f"{data['passed']} passed",
        )
    )
    lines.extend(
        ["", "## Verification", "", "| Check | Result | Evidence |", "|---|---|---|"]
    )
    for label, ok, evidence in checks:
        lines.append(f"| {label} | {'PASS' if ok else 'FAIL'} | {evidence} |")
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not all(ok for _, ok, _ in checks):
        raise SystemExit("Geometry verification failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Refresh saved measurements"
    )
    if parser.parse_args().verify:
        verify()
    render()
