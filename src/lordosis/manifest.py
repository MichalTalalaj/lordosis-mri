"""Build the private sagittal inventory and an alias-only audit."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom

from lordosis.config import PROJECT_ROOT, get_data_root

CACHE = PROJECT_ROOT / "cache"
CSV = CACHE / "manifest.csv"
AUDIT = CACHE / "manifest_audit.json"
REPORT = PROJECT_ROOT / "reports" / "T01_manifest.md"
FIELDS = {
    "age": "PatientAge",
    "sex": "PatientSex",
    "manufacturer": "Manufacturer",
    "model": "ManufacturerModelName",
    "field_strength_T": "MagneticFieldStrength",
    "study_year": "StudyDate",
}
LINKS = ("PatientID", "StudyInstanceUID", "image_hash")
PLACEHOLDERS = {"anonymized", "anonymous", "anon", "0", "unknown"}
REASONS = ("missing sagittal image", "missing mask", "duplicate image")


def folders(root: Path) -> dict[str, Path]:
    """Assign aliases before filtering."""
    return {
        f"P{i:03d}": p
        for i, p in enumerate(
            sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name), 1
        )
    }


def volume(directory: Path) -> Path | None:
    paths = list(directory.glob("*.nii.gz"))
    if not paths:
        return None
    (path,) = paths
    return path


def geometry(path: Path | None) -> dict:
    """Hash decoded voxel values in storage order and the full affine."""
    shape = ap = si = lr = slices = digest = None
    if path:
        image = nib.load(path)
        shape = image.shape
        ap, si, lr = map(float, image.header.get_zooms())
        slices = shape[2]
        h = hashlib.sha256(str(shape).encode())
        h.update(np.asarray(image.dataobj, dtype="<f8").tobytes(order="F"))
        h.update(image.affine.astype("<f8").tobytes())
        digest = h.hexdigest()
    return {
        "shape": shape,
        "spacing_ap_mm": ap,
        "spacing_si_mm": si,
        "spacing_lr_mm": lr,
        "n_slices": slices,
        "image_hash": digest,
    }


def clean(field: str, value: str) -> str | int | float | None:
    if field == "age":
        if re.fullmatch(r"\d{3}Y", value) and int(value[:3]) <= 120:
            return int(value[:3])
        return None
    if field == "sex":
        return value if value in ("M", "F", "O") else None
    if field == "field_strength_T":
        try:
            strength = float(value)
        except ValueError:
            return None
        return strength if 0 < strength < 100 else None
    if field == "study_year":
        return (
            int(value[:4])
            if re.fullmatch(r"\d{4}(?:\d{4})?", value) and value[:4] != "0000"
            else None
        )
    return None if value.casefold() in PLACEHOLDERS else value


def metadata(directory: Path, alias: str, removed: Counter, links: dict) -> dict:
    """Compare all sagittal headers. Keep identifiers in memory only."""
    tags = [
        *FIELDS.values(),
        *LINKS[:2],
        "SeriesDescription",
        "ProtocolName",
        "SequenceName",
    ]
    values = defaultdict(set)
    for path in directory.glob("*"):
        if path.is_file():
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=tags)
            for tag in tags:
                value = str(ds.get(tag, "") or "").strip()
                if value:
                    values[tag].add(value)
    for tag in LINKS[:2]:
        for value in values[tag]:
            links[tag][value].add(alias)
    if any(v.casefold() == "anonymized" for v in values["Manufacturer"]):
        links["manufacturer"]["anonymized"].add(alias)
    result = {}
    for field, tag in FIELDS.items():
        raw = values[tag]
        value = clean(field, next(iter(raw))) if len(raw) == 1 else None
        # DATASET_REPORT.md documents a cross-view identity conflict.
        if alias == "P047" and field in ("age", "sex"):
            value = None
        if raw and value is None:
            removed[field] += 1
        result[field] = value
    result["weighting"] = (
        "T2"
        if any("T2" in v.upper() for tag in tags[-3:] for v in values[tag])
        else "unknown"
    )
    return result


def group(rows: list[dict], links: dict) -> list[str]:
    """Union all shared keys except placeholder patient identifiers."""
    parent = {r["alias"]: r["alias"] for r in rows}

    def find(a: str) -> str:
        while a != parent[a]:
            a = parent[a]
        return a

    evidence = []
    for tag in LINKS:
        for key, members in links[tag].items():
            if len(members) < 2 or (
                tag == "PatientID" and key.casefold() in PLACEHOLDERS
            ):
                continue
            first, *others = sorted(members)
            for other in others:
                a, b = find(first), find(other)
                parent[max(a, b)] = min(a, b)
            evidence.append(f"{tag} shared by {', '.join(sorted(members))}")
    for row in rows:
        row["subject_group"] = find(row["alias"])
    return evidence


def build(mapping: dict[str, Path]) -> tuple[list[dict], dict]:
    rows = []
    removed = Counter()
    links = defaultdict(lambda: defaultdict(set))
    for alias, folder in mapping.items():
        view = folder / "SAGITTAL"
        image = volume(view / "images_nii")
        mask = volume(view / "labels")
        row = dict(
            alias=alias,
            subject_folder=folder.name,
            image_path=image,
            mask_path=mask,
            **geometry(image),
        )
        duplicate = None
        if image:
            matches = links["image_hash"][row["image_hash"]]
            duplicate = min(matches, default=None)
            matches.add(alias)
        reason = (
            REASONS[0]
            if not image
            else REASONS[1]
            if not mask
            else REASONS[2]
            if duplicate
            else ""
        )
        row.update(duplicate_of=duplicate, subject_group=None)
        row.update(metadata(view / "images", alias, removed, links))
        row.update(usable=not reason, exclude_reason=reason)
        rows.append(row)
    (shared,) = [
        sorted(v)
        for k, v in links["PatientID"].items()
        if len(v) == 9 and k.casefold() in PLACEHOLDERS
    ]
    return rows, {
        "removed": removed,
        "merges": group(rows, links),
        "shared": shared,
        "anonymized": sorted(links["manufacturer"]["anonymized"]),
    }


def verify(rows: list[dict], audit: dict, stable: bool) -> list[tuple[str, bool, str]]:
    by_alias = {r["alias"]: r for r in rows}
    a, b = by_alias["P036"], by_alias["P047"]
    checks = [
        (
            "Duplicate and group",
            a["subject_group"] == b["subject_group"]
            and b["duplicate_of"] == a["alias"]
            and a["image_hash"] == b["image_hash"] != ""
            and b["usable"] == "False"
            and a["usable"] == "True",
            f"{b['alias']} → {b['duplicate_of']}, group {b['subject_group']}",
        ),
        ("Stable alias mapping", stable, f"{len(rows)} folders"),
        (
            "Placeholder matches anonymized manufacturer",
            audit["shared"] == audit["anonymized"],
            f"{len(audit['shared'])} shared, {len(audit['anonymized'])} anonymized",
        ),
    ]
    remaining = rows
    for field, reason in zip(("image_path", "mask_path", "duplicate_of"), REASONS):
        kept = [r for r in remaining if bool(r[field]) == (field != "duplicate_of")]
        excluded = sum(r["exclude_reason"] == reason for r in rows)
        checks.append(
            (
                reason,
                len(remaining) == excluded + len(kept),
                f"{len(remaining)} − {excluded} = {len(kept)}",
            )
        )
        remaining = kept
    usable = [r for r in rows if r["usable"] == "True"]
    checks.append(
        (
            "Usable rows",
            usable == remaining and all(not r["exclude_reason"] for r in usable),
            str(len(usable)),
        )
    )
    return checks


def main() -> None:
    """Rebuild the manifest and verify the serialized records."""
    from lordosis.manifest_report import render

    root = get_data_root()
    CACHE.mkdir(exist_ok=True)
    mapping = folders(root)
    expected = {a: p.name for a, p in mapping.items()}
    stable = True
    if CSV.exists():
        with CSV.open(encoding="utf-8", newline="") as stream:
            stable = {
                r["alias"]: r["subject_folder"] for r in csv.DictReader(stream)
            } == expected
    rows, audit = build(mapping)
    candidate = CSV.with_suffix(".tmp")
    with candidate.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with candidate.open(encoding="utf-8", newline="") as stream:
        saved = list(csv.DictReader(stream))
    stable = (
        stable
        and mapping == folders(root)
        and expected == {r["alias"]: r["subject_folder"] for r in saved}
    )
    checks = verify(saved, audit, stable)
    audit.update(
        checks=checks,
        scope="T01 · TRIPOD+AI items 5a, 5b, 6b, 11, 20a",
        conflict="P047",
    )
    print("Shared placeholder:", audit["shared"])
    print("Anonymized manufacturer:", audit["anonymized"])
    for name, ok, detail in checks:
        print(name, "PASS" if ok else "FAIL", detail)
    if not all(ok for _, ok, _ in checks):
        raise SystemExit("Manifest checks failed")
    candidate.replace(CSV)
    AUDIT.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    render()


if __name__ == "__main__":
    main()
