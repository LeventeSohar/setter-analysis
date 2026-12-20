"""
The model with and without the coach's rules, on the 90 reviewed sets.

Prints, for FR-34's ``position`` set held out one match at a time: the ridge
(the study's estimator, the runner's model until 2026-12-20), the logistic
estimator alone, and the logistic estimator blended with the coach's rules
(FR-35, ``corpus/coach_rules.csv``, ``classify.coach_weight`` to the rules):
correct counts overall and per direction, how many rows a rule fired on, and
how many predictions the rules changed.

For information only, by the developer's decision 2026-12-20: the rules and the
weight are fixed from coaching experience, and nothing is chosen from these
numbers. The test is the held-out Japan - USA evaluation (CONTEXT.md section 6).

This is a tool, not a stage: it composes FR-34 and FR-35, which no stage may.

    python -m tools.evaluate_blend [--rules corpus/coach_rules.csv]
        [--table corpus/reviewed_features.csv] [--config path] [--output summary.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "corpus" / "coach_rules.csv"
TABLE = ROOT / "corpus" / "reviewed_features.csv"
FEATURE_SET = "position"


def priors_for(rows: Sequence[Any], prior: Any) -> dict[str, Optional[Mapping[str, float]]]:
    """Return the coach's distribution per clip id (None where no rule fired)."""
    return {
        row.clip_id: prior.evaluate(
            {"net_distance": row.net_distance, "lateral_position": row.lateral_position}
        ).distribution
        for row in rows
    }


def summarise(evaluation: Any) -> dict[str, Any]:
    """Return an evaluation's correct count, total and correct per direction."""
    from src.classify.classifier import DIRECTIONS

    confusion = evaluation.pooled.confusion
    return {
        "correct": evaluation.pooled.correct,
        "total": evaluation.pooled.total,
        "balanced": round(evaluation.pooled.balanced, 3),
        "byDirection": {
            d: f"{confusion[k][k]}/{sum(confusion[k])}" for k, d in enumerate(DIRECTIONS)
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Print the three evaluations; 0 when evaluated, 1 when an input is unusable."""
    from src.classify.classifier import ClassifyError, DirectionClassifier
    from src.classify.cli import read_rows
    from src.coach.rules import RuleError, read_rules
    from src.config.loader import DEFAULT_CONFIG_PATH, ConfigError, load_config

    parser = argparse.ArgumentParser(prog="python -m tools.evaluate_blend")
    parser.add_argument("--rules", type=Path, default=RULES)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    try:
        config = load_config(DEFAULT_CONFIG_PATH if arguments.config is None else arguments.config)
        classifier = DirectionClassifier(config)
        rows = read_rows(arguments.table)
        priors = priors_for(rows, read_rules(arguments.rules))
        ridge = classifier.evaluate(rows, FEATURE_SET, "ridge")
        logistic = classifier.evaluate(rows, FEATURE_SET, "logistic")
        blended = classifier.evaluate(rows, FEATURE_SET, "logistic", priors)
    except (OSError, ConfigError, ClassifyError, RuleError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    summary = {
        "featureSet": FEATURE_SET,
        "coachWeight": classifier.coach_weight,
        "rulesFiredOn": sum(p is not None for p in priors.values()),
        "changedByRules": sum(
            logistic.predictions[c] != blended.predictions[c] for c in logistic.predictions
        ),
        "ridge": summarise(ridge),
        "logistic": summarise(logistic),
        "logisticWithRules": summarise(blended),
    }
    text = json.dumps(summary, indent=2)
    print(text)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
