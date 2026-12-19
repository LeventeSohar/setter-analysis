"""
Write the thesis's evaluation set, ``corpus/reviewed_features.csv``.

The 90 reviewed sets of the developer's net-shoulders study, one row each: the
clip, its match, the reviewed direction, the setter's net distance and his
shoulder line's angle to the net at the study's primary 100 ms cutoff (the
``paired`` estimator). Read from ``pose-results/net-shoulders-90/results/``,
which is gitignored, so this table is what puts the evaluation set in git.
Decided by the developer 2026-12-19: the 90 are the thesis's evaluation set.

A missing value is an empty cell. The angle is in degrees, -90 to 90, 0
parallel to the net; FR-34 turns it into the doubled angle's cosine and sine.

    python -m tools.export_reviewed
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "pose-results" / "net-shoulders-90" / "results" / "measurements.csv"
TABLE = ROOT / "corpus" / "reviewed_features.csv"
CUTOFF_MS = "100"
SOURCE = "paired"
COLUMNS = ("clip_id", "match_id", "review_id", "direction", "net_distance", "shoulder_angle")


def number(text: str) -> str:
    """Return a finite number as written, or an empty cell."""
    if text == "" or not math.isfinite(float(text)):
        return ""
    return text


def main() -> int:
    """Write the table from the study's measurements; 0 when written, 1 on a bad cell."""
    try:
        return _write()
    except ValueError as error:
        print(f"error: {STUDY.relative_to(ROOT)} holds a cell that is not a number: {error}")
        return 1


def _write() -> int:
    """Write the table; raises ValueError on a cell that is not a number."""
    with STUDY.open(newline="") as handle:
        rows = [
            r for r in csv.DictReader(handle)
            if r["ms"] == CUTOFF_MS and r["source"] == SOURCE
        ]
    # Every cell is read before the table is opened, so a bad one leaves the
    # existing table as it was.
    table = [
        [
            r["clip"], r["clip"].split("/")[0], r["id"], r["direction"],
            number(r["distance_m"]), number(r["angle_deg"]),
        ]
        for r in sorted(rows, key=lambda r: r["clip"])
    ]
    with TABLE.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(table)
    print(f"wrote {len(rows)} rows to {TABLE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
