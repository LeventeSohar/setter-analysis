"""
Command-line entry for the coach's rules (FR-35).

Validates a rules file and lists its rules. With ``--net-distance`` and
``--lateral-position`` it evaluates them on one rally's features; with
``--table`` it counts, per rule, the rows of a feature table (FR-33's columns
``net_distance`` and ``lateral_position``) it fires on, deliberately without
showing any direction, so rules can be checked for reach without looking at
the answers.

Exit codes: 0 when the file is valid, 1 when the file or the table is
unusable, 2 (argparse's) for a bad argument.

    python -m src.coach [corpus/coach_rules.csv] [--net-distance M]
        [--lateral-position M] [--table corpus/reviewed_features.csv]
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Optional, Sequence

from src.coach.rules import DIRECTIONS, FEATURES, CoachPrior, RuleError, read_rules

DEFAULT_RULES = Path("corpus/coach_rules.csv")


def describe(prior: CoachPrior) -> str:
    """Return the rules as text: id, ranges and distribution."""
    if not prior.rules:
        return "no rules"
    lines = []
    for rule in prior.rules:
        ranges = [
            f"{low if low is not None else '-inf'} <= {feature} < {high if high is not None else 'inf'}"
            for feature, (low, high) in rule.bounds.items()
            if low is not None or high is not None
        ]
        weights = ", ".join(f"{d} {rule.distribution[d]:.2f}" for d in DIRECTIONS)
        lines.append(f"{rule.rule_id}: {' and '.join(ranges)} -> {weights}  {rule.description}".rstrip())
    return "\n".join(lines)


def reach(prior: CoachPrior, path: Path) -> str:
    """Return how many rows of a feature table each rule fires on, without directions."""
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = [f for f in FEATURES if f not in (reader.fieldnames or [])]
            if missing:
                raise RuleError(f"{path} lacks the column(s) {', '.join(missing)}")
            rows = list(reader)
    except OSError as error:
        raise RuleError(f"{path} cannot be read: {error}") from error
    counts = {rule.rule_id: 0 for rule in prior.rules}
    any_fired = 0
    for number, row in enumerate(rows, start=2):
        features = {}
        for feature in FEATURES:
            text = (row.get(feature) or "").strip()
            try:
                features[feature] = float(text) if text else None
            except ValueError as error:
                raise RuleError(f"{path} row {number}: {feature} is {text!r}, not a number") from error
            value = features[feature]
            if value is not None and not math.isfinite(value):
                raise RuleError(f"{path} row {number}: {feature} is {text!r}, not a finite number")
        result = prior.evaluate(features)
        any_fired += bool(result.fired)
        for rule_id in result.fired:
            counts[rule_id] += 1
    lines = [f"{rule_id}: fires on {n} of {len(rows)} rows" for rule_id, n in counts.items()]
    lines.append(f"any rule: {any_fired} of {len(rows)} rows")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Validate, list and optionally evaluate the rules; 0 valid, 1 unusable."""
    parser = argparse.ArgumentParser(prog="python -m src.coach")
    parser.add_argument("rules", type=Path, nargs="?", default=DEFAULT_RULES)
    parser.add_argument("--net-distance", type=float, default=None)
    parser.add_argument("--lateral-position", type=float, default=None)
    parser.add_argument("--table", type=Path, default=None)
    arguments = parser.parse_args(argv)
    try:
        prior = read_rules(arguments.rules)
        print(describe(prior))
        if arguments.net_distance is not None or arguments.lateral_position is not None:
            result = prior.evaluate(
                {"net_distance": arguments.net_distance, "lateral_position": arguments.lateral_position}
            )
            if result.distribution is None:
                print("no rule fires")
            else:
                weights = ", ".join(f"{d} {result.distribution[d]:.2f}" for d in DIRECTIONS)
                print(f"fired {', '.join(result.fired)} -> {weights}")
        if arguments.table is not None:
            print(reach(prior, arguments.table))
    except RuleError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
