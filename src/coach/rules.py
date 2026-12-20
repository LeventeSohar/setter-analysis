"""
The coach's rules: a set direction distribution for situations the developer
knows from coaching (FR-35, the rules file; 2026-12-20).

A rule is a condition on the setter's features before the set, as FR-33
measures them, and the distribution over LEFT, MIDDLE and RIGHT a coach
expects when it holds. The rules are the developer's knowledge, written into
``corpus/coach_rules.csv`` rather than learned, and blended with the model's
probabilities by a later stage.

The file
--------
A CSV with the columns in ``COLUMNS``:

- ``rule_id``: unique, not empty.
- ``description``: free text.
- ``<feature>_min`` and ``<feature>_max`` for each feature in ``FEATURES``:
  a range the feature must lie in, min included, max excluded, in the
  feature's own units; an empty cell is no bound. ``net_distance`` is metres
  short of the net (the attack line is 3; negative past the net) and
  ``lateral_position`` metres from the analysed team's own left sideline (0
  to 9), both FR-33's.
- ``left``, ``middle``, ``right``: non-negative weights in any scale (0.5, 0.1,
  0.4 and 50, 10, 40 are the same rule), normalised to sum to one, so no
  tolerance on their sum is needed.

A rule with no bound at all, a duplicate or empty id, a weight that is not a
non-negative number, weights all zero, a bound that is not a number, and a min
not below its max are refused with ``RuleError``, naming the file's row and
rule.

Firing
------
A rule fires on a rally when every feature it bounds was measured and lies in
its range; a feature it does not bound is not looked at. The prior is the mean
of the distributions of the rules that fire, and there is none when no rule
fires: the rules then say nothing, rather than pulling every rally towards a
default.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

DIRECTIONS = ("LEFT", "MIDDLE", "RIGHT")
FEATURES = ("net_distance", "lateral_position")
COLUMNS = (
    ("rule_id", "description")
    + tuple(f"{feature}_{end}" for feature in FEATURES for end in ("min", "max"))
    + tuple(direction.lower() for direction in DIRECTIONS)
)


class RuleError(Exception):
    """A rules file or rule is unusable; the message names the file, row and rule."""


@dataclass(frozen=True)
class CoachRule:
    """One rule: ranges on features (None is no bound) and a normalised distribution."""

    rule_id: str
    description: str
    bounds: Mapping[str, tuple[Optional[float], Optional[float]]]
    distribution: Mapping[str, float]

    def fires(self, features: Mapping[str, Optional[float]]) -> bool:
        """Return whether every bounded feature is measured and within its range."""
        for feature, (low, high) in self.bounds.items():
            if low is None and high is None:
                continue
            value = features.get(feature)
            if value is None:
                return False
            if low is not None and value < low:
                return False
            if high is not None and value >= high:
                return False
        return True


@dataclass(frozen=True)
class PriorResult:
    """The rules that fired on one rally and their mean distribution (None when none fired)."""

    fired: tuple[str, ...]
    distribution: Optional[Mapping[str, float]]


class CoachPrior:
    """The coach's rules, evaluated on a rally's features."""

    def __init__(self, rules: Sequence[CoachRule]) -> None:
        """Hold the rules; ids must be unique."""
        ids = [rule.rule_id for rule in rules]
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        if repeated:
            raise RuleError(f"rule ids repeated: {', '.join(repeated)}")
        self.rules = tuple(rules)

    def evaluate(self, features: Mapping[str, Optional[float]]) -> PriorResult:
        """Return the rules that fire on ``features`` and the mean of their distributions.

        A feature that is not a finite number is refused: NaN lies in no range's
        complement, so it would fire every rule that bounds it.
        """
        unknown = sorted(set(features) - set(FEATURES))
        if unknown:
            raise RuleError(f"unknown feature(s) {', '.join(unknown)}; the rules know {', '.join(FEATURES)}")
        bad = sorted(f for f, v in features.items() if v is not None and not math.isfinite(v))
        if bad:
            raise RuleError(f"feature(s) {', '.join(bad)} not a finite number; None means not measured")
        fired = [rule for rule in self.rules if rule.fires(features)]
        if not fired:
            return PriorResult(fired=(), distribution=None)
        return PriorResult(
            fired=tuple(rule.rule_id for rule in fired),
            distribution={
                d: sum(rule.distribution[d] for rule in fired) / len(fired) for d in DIRECTIONS
            },
        )


def read_rules(path: Path) -> CoachPrior:
    """Read and validate a rules file; raise ``RuleError`` naming the file on any fault."""
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                raise RuleError(f"{path} lacks the column(s) {', '.join(missing)}")
            rows = list(reader)
    except OSError as error:
        raise RuleError(f"{path} cannot be read: {error}") from error
    rules = []
    first_row: dict[str, int] = {}
    for number, row in enumerate(rows, start=2):
        rule = _rule(path, number, row)
        if rule.rule_id in first_row:
            raise RuleError(
                f"{path} row {number} ({rule.rule_id}): the rule_id repeats row {first_row[rule.rule_id]}'s"
            )
        first_row[rule.rule_id] = number
        rules.append(rule)
    try:
        return CoachPrior(rules)
    except RuleError as error:
        raise RuleError(f"{path}: {error}") from error


def _rule(path: Path, number: int, row: Mapping[str, Optional[str]]) -> CoachRule:
    """Return one row as a rule, or raise ``RuleError`` naming the row and rule."""
    rule_id = (row.get("rule_id") or "").strip()
    where = f"{path} row {number}" + (f" ({rule_id})" if rule_id else "")
    if not rule_id:
        raise RuleError(f"{where}: the rule_id is empty")
    bounds = {}
    for feature in FEATURES:
        low = _number(where, row, f"{feature}_min")
        high = _number(where, row, f"{feature}_max")
        if low is not None and high is not None and not low < high:
            raise RuleError(f"{where}: {feature}_min {low:g} is not below {feature}_max {high:g}")
        bounds[feature] = (low, high)
    if all(low is None and high is None for low, high in bounds.values()):
        raise RuleError(f"{where}: no bound on any feature, so it would fire on every rally")
    weights = {}
    for direction in DIRECTIONS:
        weight = _number(where, row, direction.lower())
        if weight is None or weight < 0:
            raise RuleError(f"{where}: {direction.lower()} must be a non-negative number")
        weights[direction] = weight
    total = sum(weights.values())
    if total <= 0:
        raise RuleError(f"{where}: the weights are all zero")
    return CoachRule(
        rule_id=rule_id,
        description=(row.get("description") or "").strip(),
        bounds=bounds,
        distribution={d: w / total for d, w in weights.items()},
    )


def _number(where: str, row: Mapping[str, Optional[str]], column: str) -> Optional[float]:
    """Return a cell as a finite float, None when empty; raise ``RuleError`` otherwise."""
    text = (row.get(column) or "").strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError as error:
        raise RuleError(f"{where}: {column} is {text!r}, not a number") from error
    if not math.isfinite(value):
        raise RuleError(f"{where}: {column} is {text!r}, not a finite number")
    return value
