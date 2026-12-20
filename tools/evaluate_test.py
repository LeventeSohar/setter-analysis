"""
The held-out evaluation on Japan - USA: run once (CONTEXT.md section 6).

Declared 2026-12-20, before it was run, with the developer's labels
(``corpus/test_labels.csv``) and rules (``corpus/coach_rules.csv``) committed:

- **Rallies scored**: those labelled LEFT, MIDDLE or RIGHT. NO_SET,
  OTHER_SETTER and EXCLUDE are counted and not scored.
- **Predictors**, each trained on the 90 reviewed sets
  (``corpus/reviewed_features.csv``) with FR-34's ``position`` set:
  ``logistic`` and ``logistic_with_rules`` (the declared comparison, the
  rules blended at ``classify.coach_weight``), ``ridge`` (the rally runner's
  model when the labels were frozen; the logistic estimator was chosen after,
  without any result on this match), and ``majority`` (the 90's most common
  direction) as the baseline.
- **Features** are the pipeline's own, from ``data/derived/corpus_run.csv``:
  a rally gets a prediction when the chain reaches the setter's position, by
  the rally runner's rule (``tools.analyse_rally.stopped``).
- **Scores**, for each predictor: end to end, correct of every scored rally,
  a rally the chain does not reach counted as a miss; and model only, correct
  of the rallies it reaches. Each with a 95% Wilson interval, and correct per
  direction. Where the chain stopped on the others, and which rules fired.

It refuses to run while the labels, the rules, the training table, the
shipped config or ``src/classify`` and ``src/coach`` have uncommitted changes,
and records the commit and the checksums of the labels, the rules, the
training table and the run file (gitignored, so a checksum is its only
record), so the result names what produced it. A labelled clip must be from
the held-out match and not in the training table, and its id not empty; a
run cell that is not a finite number is refused naming the run and clip.

    python -m tools.evaluate_test [--output corpus/test_evaluation.json]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "corpus" / "test_labels.csv"
RULES = ROOT / "corpus" / "coach_rules.csv"
REVIEWED = ROOT / "corpus" / "reviewed_features.csv"
RUN = ROOT / "data" / "derived" / "corpus_run.csv"
CONFIG = ROOT / "config" / "default.yaml"
FROZEN = ("corpus/test_labels.csv", "corpus/coach_rules.csv", "corpus/reviewed_features.csv",
          "config/default.yaml",
          "src/classify", "src/coach", "tools/evaluate_test.py", "tools/analyse_rally.py")
MATCH = "jpn-usa-vnl2026"
FEATURE_SET = "position"
DIRECTIONS = ("LEFT", "MIDDLE", "RIGHT")
PREDICTORS = ("logistic", "logistic_with_rules", "ridge", "majority")
Z_95 = 1.959964  # the normal quantile for a two-sided 95% interval


class EvaluationError(Exception):
    """An input is missing, malformed or uncommitted; the message names it."""


def wilson(correct: int, total: int) -> Optional[tuple[float, float]]:
    """Return the 95% Wilson score interval for ``correct`` of ``total``, None for no rallies."""
    if total == 0:
        return None
    p = correct / total
    denominator = 1 + Z_95 ** 2 / total
    centre = (p + Z_95 ** 2 / (2 * total)) / denominator
    half = Z_95 * math.sqrt(p * (1 - p) / total + Z_95 ** 2 / (4 * total ** 2)) / denominator
    return (round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3))


def summary_of(row: Mapping[str, str]) -> dict[str, Any]:
    """Return a ``corpus_run.csv`` row as the summary the rally runner's ``stopped`` reads."""
    def number(key: str) -> Optional[float]:
        text = (row.get(key) or "").strip()
        try:
            value = float(text) if text else None
        except ValueError as error:
            raise EvaluationError(f"{RUN}: {row.get('clip_id')} has {key} {text!r}, not a number") from error
        if value is not None and not math.isfinite(value):
            raise EvaluationError(f"{RUN}: {row.get('clip_id')} has {key} {text!r}, not a finite number")
        return value

    touched = (row.get("setter_touched") or "").strip()
    return {
        "clip_id": row.get("clip_id"),
        "status": row.get("status"),
        "serve_contact": number("serve_contact"),
        "setter_track": number("setter_track"),
        "setter_touched": {"True": True, "False": False}.get(touched),
        "set_contact": number("set_contact"),
        "net_distance": number("net_distance"),
        "lateral_position": number("lateral_position"),
    }


def score(results: Sequence[Mapping[str, Any]], predictor: str) -> dict[str, Any]:
    """Return one predictor's end-to-end and model-only scores over the scored rallies."""
    reached = [r for r in results if r["reason"] is None]
    hits = [r for r in reached if r["predictions"][predictor] == r["label"]]
    by_direction = {
        d: f"{sum(1 for r in hits if r['label'] == d)}/{sum(1 for r in results if r['label'] == d)}"
        for d in DIRECTIONS
    }
    return {
        "endToEnd": {"correct": len(hits), "total": len(results),
                     "interval95": wilson(len(hits), len(results)), "byDirection": by_direction},
        "modelOnly": {"correct": len(hits), "total": len(reached),
                      "interval95": wilson(len(hits), len(reached))},
    }


def evaluate(
    labels: Sequence[Mapping[str, str]],
    run: Mapping[str, Mapping[str, str]],
    reviewed: Sequence[Any],
    rules: Any,
    classifier: Any,
) -> dict[str, Any]:
    """Return the evaluation: every scored rally's outcome and each predictor's scores."""
    from src.classify.classifier import FeatureRow, most_likely
    from tools.analyse_rally import stopped

    counts = Counter(row["label"] for row in labels)
    scored = [row for row in labels if row["label"] in DIRECTIONS]
    logistic = classifier.fit(reviewed, FEATURE_SET, "logistic")
    ridge = classifier.fit(reviewed, FEATURE_SET, "ridge")
    majority = classifier.fit(reviewed, "majority").majority
    results = []
    for row in scored:
        clip = row["clip_id"]
        if clip not in run:
            results.append({"clip_id": clip, "label": row["label"], "reason": "not in the run"})
            continue
        summary = summary_of(run[clip])
        reason = stopped(summary)
        if reason is not None:
            results.append({"clip_id": clip, "label": row["label"], "reason": reason})
            continue
        features = {"net_distance": summary["net_distance"], "lateral_position": summary["lateral_position"]}
        feature_row = FeatureRow(clip_id=clip, match_id=MATCH, direction=row["label"],
                                 net_distance=features["net_distance"], shoulder_angle=None,
                                 lateral_position=features["lateral_position"])
        prior = rules.evaluate(features)
        model = logistic.probabilities(feature_row)
        blended = classifier.blend(model, prior.distribution)
        results.append({
            "clip_id": clip, "label": row["label"], "reason": None,
            "features": features, "rulesFired": list(prior.fired),
            "predictions": {
                "logistic": most_likely(model),
                "logistic_with_rules": most_likely(blended),
                "ridge": ridge.predict(feature_row),
                "majority": majority,
            },
        })
    return {
        "labels": dict(counts),
        "scored": len(results),
        "reached": sum(1 for r in results if r["reason"] is None),
        "stoppedBecause": dict(Counter(r["reason"] for r in results if r["reason"] is not None).most_common()),
        "rulesFiredOn": sum(1 for r in results if r.get("rulesFired")),
        "scores": {p: score(results, p) for p in PREDICTORS},
        "rallies": results,
    }


def uncommitted(paths: Sequence[str]) -> list[str]:
    """Return the paths among ``paths`` with uncommitted changes, by ``git status``."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise EvaluationError(f"git status failed: {error}") from error
    return [line[3:] for line in out.splitlines() if line.strip()]


def head() -> str:
    """Return the current commit's hash."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise EvaluationError(f"git rev-parse failed: {error}") from error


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


def _sha256(path: Path) -> str:
    """Return a file's SHA-256 as hex."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the held-out evaluation; 0 when evaluated, 1 when an input is unusable or uncommitted."""
    from src.classify.classifier import ClassifyError, DirectionClassifier
    from src.classify.cli import read_rows
    from src.coach.rules import RuleError, read_rules
    from src.config.loader import ConfigError, load_config

    parser = argparse.ArgumentParser(prog="python -m tools.evaluate_test")
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    try:
        dirty = uncommitted(FROZEN)
        if dirty:
            raise EvaluationError(f"commit these before the evaluation: {', '.join(dirty)}")
        labels = _read(LABELS, ("clip_id", "label"))
        bad = sorted({r["label"] for r in labels} - set(DIRECTIONS + ("NO_SET", "OTHER_SETTER", "EXCLUDE")))
        if bad:
            raise EvaluationError(f"{LABELS} has unknown label(s) {', '.join(bad)}")
        ids = [(r["clip_id"] or "").strip() for r in labels]
        if "" in ids:
            raise EvaluationError(f"{LABELS} has a row with an empty clip_id")
        padded = sorted(i for i, r in zip(ids, labels) if r["clip_id"] != i)
        if padded:
            raise EvaluationError(f"{LABELS} has clip ids with spaces around them: {', '.join(padded)}")
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        if repeated:
            raise EvaluationError(f"{LABELS} labels {', '.join(repeated)} more than once")
        foreign = sorted(i for i in ids if not i.startswith(MATCH + "/"))
        if foreign:
            raise EvaluationError(f"{LABELS} labels clips outside {MATCH}: {', '.join(foreign)}")
        reviewed = read_rows(REVIEWED)
        overlap = sorted(set(ids) & {row.clip_id for row in reviewed})
        if overlap:
            raise EvaluationError(f"{LABELS} labels clips in the training table {REVIEWED}: {', '.join(overlap)}")
        run = {r["clip_id"]: r for r in _read(RUN, ("clip_id", "status"))}
        classifier = DirectionClassifier(load_config(CONFIG))
        result = evaluate(labels, run, reviewed, read_rules(RULES), classifier)
        result = {
            "commit": head(),
            "labelsSha256": _sha256(LABELS),
            "rulesSha256": _sha256(RULES),
            "reviewedSha256": _sha256(REVIEWED),
            "runSha256": _sha256(RUN),
            "coachWeight": classifier.coach_weight,
            "featureSet": FEATURE_SET,
            **result,
        }
    except (EvaluationError, ClassifyError, RuleError, ConfigError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    text = json.dumps(result, indent=2)
    print(text)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
