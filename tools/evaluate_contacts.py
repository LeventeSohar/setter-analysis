"""
How well the pipeline finds the set contact, against the reference contacts.

Compares FR-30's set contact in ``data/derived/corpus_run.csv`` with two
references, both in git:

- ``corpus/reviewed_features.csv``'s ``contact_frame``: the 90 reviewed sets'
  contact frames. They were proposed by the review's ball-based screen and
  watched, not corrected, while the developer approved the directions, so they
  share FR-3's ball detections and are not a fully independent reference.
- ``corpus/no_contact_reference.csv``: clips with no setter contact, each with
  who judged it (``developer``, or ``assistant`` by eye from a contact sheet).

For the reviewed sets it reports how far the pipeline got on each clip (the
stage it stopped at, FR-30 unresolved, FR-30 saying no setter contact, or a
contact found; FR-30's ``setter_touched`` of exactly ``True`` or ``False``
decides before any status, and a status the labels do not name is reported as
``stopped earlier: <status>``), the share within each of ``TOLERANCES`` frames of the
reference with every clip in the denominator (a clip without a found contact
counts as a miss), the same share of the contacts found, and the median
absolute error of those (an int for an odd count, a float for an even one).
A found contact whose reference frame is empty counts as a miss and adds no
error; not live, since every reviewed row has a frame. Frames are checked only
where used, and a clip listed twice is counted twice (the run's last row
wins). For the no-contact clips it reports, per judge, how many FR-30 called
"no setter contact", how many it gave a false contact, and how many it left
unresolved or never reached, zeros included.

Added 2026-12-19, the external review's suggestion to evaluate contact timing
apart from the direction, by the developer's go-ahead.

    python -m tools.evaluate_contacts [--output summary.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data" / "derived" / "corpus_run.csv"
REVIEWED = ROOT / "corpus" / "reviewed_features.csv"
NO_CONTACT = ROOT / "corpus" / "no_contact_reference.csv"
TOLERANCES = (0, 1, 2, 3, 5)
FPS = 30.0

FOUND = "contact found"
NO_SETTER_CONTACT = "FR-30: no setter contact"
UNRESOLVED = "FR-30 unresolved"
NO_SETTER = "stopped at FR-10 (no setter)"
NO_SERVE = "stopped at FR-29 (no serve)"
NO_CALIBRATION = "stopped at FR-4 or FR-6/7 (no calibration)"
NOT_RUN = "not in the run"


class EvaluationError(Exception):
    """An input file is missing or malformed; the message names it."""


def outcome(row: Optional[dict[str, str]]) -> str:
    """Return how far the pipeline got on one clip's ``corpus_run.csv`` row."""
    if row is None:
        return NOT_RUN
    if row["setter_touched"] == "True":
        return FOUND
    if row["setter_touched"] == "False":
        return NO_SETTER_CONTACT
    if row["setter_track"]:
        return UNRESOLVED
    if row["serve_contact"]:
        return NO_SETTER
    if row["status"] == "ok":
        return NO_SERVE
    if row["status"].startswith("no calibration"):
        return NO_CALIBRATION
    return f"stopped earlier: {row['status']}"


def evaluate(
    run: dict[str, dict[str, str]],
    reviewed: Sequence[dict[str, str]],
    no_contact: Sequence[dict[str, str]],
) -> dict[str, Any]:
    """Return the summary: outcomes, tolerances, errors, and the no-contact clips."""
    outcomes: Counter[str] = Counter()
    errors = []
    for row in reviewed:
        clip = row["clip_id"]
        result = outcome(run.get(clip))
        outcomes[result] += 1
        if result == FOUND and row["contact_frame"]:
            errors.append(
                _frame(RUN, clip, run[clip]["set_contact"])
                - _frame(REVIEWED, clip, row["contact_frame"])
            )
    total = len(reviewed)
    within = {
        str(t): {
            "count": sum(abs(e) <= t for e in errors),
            "ofAll": sum(abs(e) <= t for e in errors) / total if total else None,
            "ofFound": sum(abs(e) <= t for e in errors) / len(errors) if errors else None,
        }
        for t in TOLERANCES
    }
    verdicts = ("no setter contact", "false contact", "unresolved or not reached")
    judged: dict[str, Counter[str]] = {}
    for row in no_contact:
        result = outcome(run.get(row["clip_id"]))
        verdict = (
            "no setter contact" if result == NO_SETTER_CONTACT
            else "false contact" if result == FOUND
            else "unresolved or not reached"
        )
        judged.setdefault(row["judged_by"], Counter({v: 0 for v in verdicts}))[verdict] += 1
    return {
        "reviewedSets": total,
        "outcomes": dict(outcomes.most_common()),
        "withinFrames": within,
        "errorsFrames": sorted(errors),
        "medianAbsoluteError": statistics.median(abs(e) for e in errors) if errors else None,
        "medianAbsoluteErrorMs": (
            1000 * statistics.median(abs(e) for e in errors) / FPS if errors else None
        ),
        "noContactClips": {judge: dict(counts) for judge, counts in judged.items()},
    }


def _frame(path: Path, clip: str, text: str) -> int:
    """Return a frame index, raising ``EvaluationError`` naming the file and clip."""
    try:
        return int(text)
    except ValueError as error:
        raise EvaluationError(f"{path}: {clip} has frame {text!r}, not a whole number") from error


def _read(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    """Return a CSV's rows; raise ``EvaluationError`` naming it when unusable."""
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = [c for c in columns if c not in (reader.fieldnames or [])]
            if missing:
                raise EvaluationError(f"{path} lacks the column(s) {', '.join(missing)}")
            return list(reader)
    except OSError as error:
        raise EvaluationError(f"{path} cannot be read: {error}") from error


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Print the evaluation; 0 when evaluated, 1 when an input is unusable."""
    parser = argparse.ArgumentParser(prog="python -m tools.evaluate_contacts")
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    try:
        run = {
            r["clip_id"]: r
            for r in _read(
                RUN, ("clip_id", "status", "serve_contact", "setter_track", "set_contact", "setter_touched")
            )
        }
        reviewed = _read(REVIEWED, ("clip_id", "contact_frame"))
        no_contact = _read(NO_CONTACT, ("clip_id", "judged_by"))
        summary = evaluate(run, reviewed, no_contact)
    except EvaluationError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    text = json.dumps(summary, indent=2)
    print(text)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
