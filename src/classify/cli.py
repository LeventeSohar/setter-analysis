"""
Command-line entry for FR-34, and the component's composition root.

The only module in ``src/classify`` that imports the config loader. ``main``
lives here rather than in ``__main__.py`` so the tests can call it with an argv
list instead of a subprocess (NFR-R1).

The input is a table with the columns ``clip_id``, ``match_id``, ``direction``,
``net_distance`` and ``shoulder_angle`` (degrees), and optionally
``lateral_position`` (missing throughout when absent), an empty cell meaning
missing: by default the thesis's evaluation set, ``corpus/reviewed_features.csv``
(``python -m tools.export_reviewed``). Every feature set is evaluated unless
``--features`` names some.

Exit codes: 0 when the table was evaluated, 1 when the table or the config
would not load or the rows cannot be evaluated, 2 (argparse's) for an unknown
argument or feature set.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from src.classify.classifier import (
    DIRECTIONS,
    FEATURE_SETS,
    ClassifyError,
    DirectionClassifier,
    Evaluation,
    FeatureRow,
    Scores,
)

EXIT_EVALUATED = 0
EXIT_FAILED = 1
DEFAULT_TABLE = Path(__file__).resolve().parents[2] / "corpus" / "reviewed_features.csv"
COLUMNS = ("clip_id", "match_id", "direction", "net_distance", "shoulder_angle")


def read_rows(path: Path) -> list[FeatureRow]:
    """Read the feature table; raise ``ClassifyError`` naming a bad row or column."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ClassifyError(f"{path} lacks the column(s) {', '.join(missing)}")
        rows = []
        for number, record in enumerate(reader, start=2):
            try:
                rows.append(
                    FeatureRow(
                        clip_id=record["clip_id"],
                        match_id=record["match_id"],
                        direction=record["direction"],
                        net_distance=_number(record["net_distance"]),
                        shoulder_angle=_number(record["shoulder_angle"]),
                        lateral_position=_number(record.get("lateral_position") or ""),
                    )
                )
            except ValueError as error:
                raise ClassifyError(f"{path} line {number}: {error}") from error
    if not rows:
        raise ClassifyError(f"{path} holds no rows")
    return rows


def describe_scores(scores: Scores) -> dict[str, Any]:
    """Return one set of scores. camelCase keys, as the schema uses."""
    return {
        "correct": scores.correct,
        "total": scores.total,
        "accuracy": scores.accuracy,
        "balanced": scores.balanced,
        "macroF1": scores.macro_f1,
        "confusion": {
            truth: dict(zip(DIRECTIONS, row)) for truth, row in zip(DIRECTIONS, scores.confusion)
        },
    }


def describe(evaluation: Evaluation) -> dict[str, Any]:
    """Return a summary of one feature set's evaluation."""
    return {
        "featureSet": evaluation.feature_set,
        "pooled": describe_scores(evaluation.pooled),
        "byMatch": {m: describe_scores(s) for m, s in evaluation.by_match.items()},
        "predictions": dict(evaluation.predictions),
    }


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser, kept separate so a test can inspect it."""
    parser = argparse.ArgumentParser(
        prog="python -m src.classify",
        description="Evaluate set-direction predictors holding out one match at a time.",
    )
    parser.add_argument("table", type=Path, nargs="?", default=DEFAULT_TABLE)
    parser.add_argument(
        "--features", nargs="+", choices=list(FEATURE_SETS), default=list(FEATURE_SETS)
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--output", type=Path, default=None, help="also write the summary to this file"
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Evaluate the named feature sets on one table, report by exit code."""
    from src.config.loader import DEFAULT_CONFIG_PATH, ConfigError, load_config

    arguments = build_parser().parse_args(argv)
    path = DEFAULT_CONFIG_PATH if arguments.config is None else arguments.config
    try:
        rows = read_rows(arguments.table)
        classifier = DirectionClassifier(load_config(path))
        summary = [describe(classifier.evaluate(rows, name)) for name in arguments.features]
    except (OSError, ConfigError, ClassifyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    text = json.dumps(summary, indent=2)
    print(text)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text + "\n", encoding="utf-8")
    return EXIT_EVALUATED


def _number(text: str) -> Optional[float]:
    """Return a cell as a number, None when empty; a non-finite number is refused.

    NaN would pass through the fill and the scaling into every output, and the
    prediction would quietly become LEFT.
    """
    if text.strip() == "":
        return None
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text!r} is not a finite number; leave the cell empty for missing")
    return value
