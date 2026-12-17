"""Render the alias-only manifest report from saved results."""

import argparse
import csv
import json
import subprocess
from collections import Counter
from xml.etree import ElementTree

from lordosis.config import PROJECT_ROOT
from lordosis.manifest import AUDIT, CSV, FIELDS, REPORT


def verify_project() -> None:
    """Save supporting checks alongside the current manifest audit."""

    def run(*args: str) -> str:
        return subprocess.check_output(args, cwd=PROJECT_ROOT, text=True)

    results = PROJECT_ROOT / "runs" / "t01_tests.xml"
    results.parent.mkdir(exist_ok=True)
    run("uv", "run", "pytest", f"--junitxml={results}")
    cases = ElementTree.parse(results).findall(".//testcase")
    passed = sum(case.find("skipped") is None for case in cases)
    paths = ["data/", "cache/", "runs/", "configs/paths.yaml"]
    ignored = run("git", "check-ignore", *paths).splitlines()
    checks = [
        (
            "Automated tests",
            passed == len(cases) > 0,
            f"{passed} of {len(cases)} passed",
        ),
        (
            "Private paths ignored by Git",
            ignored == paths,
            f"{len(ignored)} of {len(paths)} ignored",
        ),
    ]
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    audit["project_checks"] = checks
    AUDIT.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if not all(ok for _, ok, _ in checks):
        raise SystemExit("Project verification failed")


def missing(records: list[dict], field: str) -> int:
    """Count absent metadata, including unconfirmed weighting."""
    return sum(r[field] in ("", "unknown") for r in records)


def render() -> None:
    """Summarize the saved inventory without exposing private fields."""
    with CSV.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    checks = audit["checks"] + audit.get("project_checks", [])
    usable = [r for r in rows if r["usable"] == "True"]
    years = [int(r["study_year"]) for r in rows if r["study_year"]]
    strengths = Counter(r["field_strength_T"] for r in rows if r["field_strength_T"])
    groups = Counter(r["subject_group"] for r in rows)
    sizes = Counter(groups.values())
    lines = [
        "# Sagittal MRI manifest",
        "",
        (
            f"Of {len(rows)} folders, {len(usable)} have a sagittal image and mask after removing duplicates. "
            "These scans still need an anatomy check before angle measurement."
        ),
        "",
        audit["scope"],
        "",
        "## Filtering",
        "",
        "| Stage | Remaining |",
        "|---|---:|",
        f"| Folders | {len(rows)} |",
        f"| Sagittal image | {sum(bool(r['image_path']) for r in rows)} |",
        f"| Mask also present | {sum(bool(r['image_path'] and r['mask_path']) for r in rows)} |",
        f"| Non-duplicate | {len(usable)} |",
        "",
        "| Excluded alias | Reason |",
        "|---|---|",
        *[
            f"| {r['alias']} | {(r['exclude_reason'] + ' ' + r['duplicate_of']).strip()} |"
            for r in rows
            if r["exclude_reason"]
        ],
        "",
        "## Metadata",
        "",
        (
            f"Study years span {min(years)}–{max(years)} across available sagittal headers. "
            "Missing totals include absent scans and discarded values. Unknown weighting counts as missing."
        ),
        "",
        "| Field | Missing across folders | Discarded | Missing among usable |",
        "|---|---:|---:|---:|",
    ]
    for field in [*FIELDS, "weighting"]:
        lines.append(
            f"| {field} | {missing(rows, field)} | {audit['removed'].get(field, 0)} | {missing(usable, field)} |"
        )
    lines.extend(
        [
            "",
            (
                f"Age and sex were cleared for {audit['conflict']} because DATASET_REPORT.md documents conflicting identities. "
                "Anonymized scanner names and models were treated as missing. "
                "Only sagittal headers were read. Year-only dates were accepted. Weighting requires an explicit sequence, protocol or series label."
            ),
            "",
            "Sagittal headers with recorded field strength include "
            + " and ".join(
                f"{n} {'folder' if n == 1 else 'folders'} at {t} T"
                for t, n in sorted(strengths.items())
            )
            + ".",
            "",
            "## Subject groups",
            "",
            f"{len(groups)} groups across all folders. "
            + ", ".join(
                f"{n} {'group' if n == 1 else 'groups'} of size {size}"
                for size, n in sorted(sizes.items())
            )
            + ".",
            "",
            *[f"- {s}" for s in audit["merges"]],
            "",
            (
                "Study identifiers were compared in full, including those flagged by pydicom for excess length. "
                "The shared placeholder PatientID was ignored. The following lists compare its members with the anonymized scanner records."
            ),
            "",
            "- Shared ID — " + ", ".join(audit["shared"]),
            "- Anonymized manufacturer — " + ", ".join(audit["anonymized"]),
            "",
            "## Verification",
            "",
            "| Check | Result | Evidence |",
            "|---|---|---|",
            *[
                f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |"
                for name, ok, detail in checks
            ],
        ]
    )
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Refresh project checks")
    if parser.parse_args().verify:
        verify_project()
    render()
