"""
Write the thesis's evaluation set, ``corpus/reviewed_features.csv``.

The 90 reviewed sets of the developer's net-shoulders study, one row each: the
clip, its match, the reviewed direction, the setter's net distance, his
lateral position and his shoulder line's angle to the net at the study's
primary 100 ms cutoff (the ``paired`` estimator). Read from
``pose-results/net-shoulders-90/results/`` and, for the lateral position (the
flight-90 study's ``court_x``, the court's x of his footpoint, which is the
distance from his team's left sideline because the analysed team is always the
near one), ``pose-results/flight-90/results/``. Both are gitignored, so this
table is what puts the evaluation set in git.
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
FLIGHT = ROOT / "pose-results" / "flight-90" / "results" / "rally_features.csv"
TABLE = ROOT / "corpus" / "reviewed_features.csv"
CUTOFF_MS = "100"
SOURCE = "paired"
COLUMNS = (
    "clip_id", "match_id", "review_id", "direction", "net_distance", "lateral_position",
    "shoulder_angle",
)


def number(text: str) -> str:
    """Return a finite number as written, or an empty cell."""
    if text == "" or not math.isfinite(float(text)):
        return ""
    return text


class ExportError(Exception):
    """A study file the table cannot be written from; the message names the file."""


def main() -> int:
    """Write the table from the study's files; 0 when written, 1 when a file is unusable."""
    try:
        return _write()
    except ExportError as error:
        print(f"error: {error}")
        return 1


def _write() -> int:
    """Write the table; raise ``ExportError`` naming the file at fault."""
    with STUDY.open(newline="") as handle:
        rows = [
            r for r in csv.DictReader(handle)
            if r["ms"] == CUTOFF_MS and r["source"] == SOURCE
        ]
    clips = {r["clip"] for r in rows}
    lateral: dict[str, str] = {}
    with FLIGHT.open(newline="") as handle:
        for r in csv.DictReader(handle):
            if r["ms"] != CUTOFF_MS or r["clip"] not in clips:
                continue
            if r["clip"] in lateral:
                raise ExportError(
                    f"{FLIGHT.relative_to(ROOT)} has two {CUTOFF_MS} ms rows for {r['clip']}"
                )
            lateral[r["clip"]] = _cell(FLIGHT, r["court_x"])
    missing = sorted(clips - lateral.keys())
    if missing:
        raise ExportError(
            f"{FLIGHT.relative_to(ROOT)} has no {CUTOFF_MS} ms row for {', '.join(missing)}"
        )
    # Every cell is read before the table is opened, so a bad one leaves the
    # existing table as it was.
    table = [
        [
            r["clip"], r["clip"].split("/")[0], r["id"], r["direction"],
            _cell(STUDY, r["distance_m"]), lateral[r["clip"]], _cell(STUDY, r["angle_deg"]),
        ]
        for r in sorted(rows, key=lambda r: r["clip"])
    ]
    with TABLE.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(table)
    print(f"wrote {len(rows)} rows to {TABLE.relative_to(ROOT)}")
    return 0


def _cell(path: Path, text: str) -> str:
    """Return ``number(text)``, naming the file when the cell is not a number."""
    try:
        return number(text)
    except ValueError as error:
        raise ExportError(
            f"{path.relative_to(ROOT)} holds a cell that is not a number: {error}"
        ) from error


if __name__ == "__main__":
    raise SystemExit(main())
