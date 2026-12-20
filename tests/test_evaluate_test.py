"""
Tests for ``tools/evaluate_test.py``: the held-out evaluation on Japan - USA.

The tool is to be run exactly once on the real data, so nothing here reads the
real labels, run table, rules, reviewed table or config, and nothing here asks
the repository's own git for its state: every test points ``LABELS``,
``RULES``, ``REVIEWED``, ``RUN`` and ``CONFIG`` at files under ``tmp_path`` and
replaces ``uncommitted`` and ``head``. The tests of those two git helpers run
git in a repository they create under ``tmp_path``.

Every expected number is computed outside the tool: the Wilson interval from
its formula with the normal quantile from ``statistics``; predictions from
FR-34's classifier fitted here, the blend written out from its definition, the
rules' prior from the test rule's own statement, and the majority by counting
the table. No video, no model, no OpenCV, no other stage's output (NFR-R8).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from statistics import NormalDist
from typing import Any, Optional

import pytest

from src.classify.classifier import (
    CONFIG_KEY_COACH_WEIGHT,
    CONFIG_KEY_LOGISTIC_PENALTY,
    CONFIG_KEY_MAX_ITERATIONS,
    CONFIG_KEY_PENALTY,
    CONFIG_KEY_TOLERANCE,
    DIRECTIONS,
    DirectionClassifier,
    FeatureRow,
)
from tools import evaluate_test
from tools.analyse_rally import stopped
from tools.evaluate_test import MATCH, EvaluationError, evaluate, main, summary_of, wilson

LEFT, MIDDLE, RIGHT = DIRECTIONS
# The paths as the module declares them, read (never opened) before any test
# points them elsewhere.
DEFAULTS = {name: getattr(evaluate_test, name) for name in ("LABELS", "RULES", "REVIEWED", "RUN", "CONFIG")}
REPO_ROOT = Path(__file__).resolve().parents[1]
NOT_SCORED = ("NO_SET", "OTHER_SETTER", "EXCLUDE")

# Chosen for the tests, not read from the shipped config (test_config.py pins
# that). The weight is high enough that the test rule flips the logistic
# model's LEFT to MIDDLE where it fires, so the blend is visible.
PENALTY = 10.0
LOGISTIC_PENALTY = 1.0
MAX_ITERATIONS = 100
TOLERANCE_YAML = "1.0e-10"  # PyYAML reads "1e-10", with no point, as a string
COACH_WEIGHT = 0.6

# The reviewed table: three matches, every direction in each, MIDDLE the most
# common so the majority is unique. Lateral position separates the directions.
REVIEWED_COLUMNS = (
    "clip_id", "match_id", "direction", "net_distance", "shoulder_angle", "lateral_position",
)
REVIEWED = [
    ("a/1", "a", LEFT, 0.5, 1.0), ("a/2", "a", LEFT, 1.0, 1.5), ("a/3", "a", MIDDLE, 0.3, 4.5),
    ("a/4", "a", MIDDLE, 0.8, 4.0), ("a/5", "a", RIGHT, 1.2, 8.0),
    ("b/1", "b", LEFT, 0.7, 1.2), ("b/2", "b", MIDDLE, 0.4, 4.4), ("b/3", "b", RIGHT, 0.9, 7.8),
    ("b/4", "b", MIDDLE, 2.5, 5.0),
    ("c/1", "c", LEFT, 1.5, 2.5), ("c/2", "c", MIDDLE, 0.6, 5.5), ("c/3", "c", RIGHT, 0.8, 6.5),
    ("c/4", "c", MIDDLE, 1.1, 3.5),
]

# One rule: below RULE_MAX_LATERAL metres from the left sideline the coach
# expects the middle.
RULE_ID = "left_side_goes_middle"
RULE_MAX_LATERAL = 2.0
RULE_DISTRIBUTION = {LEFT: 0.0, MIDDLE: 1.0, RIGHT: 0.0}
RULES_HEADER = (
    "rule_id,description,net_distance_min,net_distance_max,"
    "lateral_position_min,lateral_position_max,left,middle,right"
)
RULE_LINE = f"{RULE_ID},test rule,,,,{RULE_MAX_LATERAL},0,1,0"

RUN_COLUMNS = (
    "clip_id", "status", "fr67_confidence", "serve_contact", "setter_track", "setter_touched",
    "set_contact", "net_distance", "lateral_position",
)
COMPLETE = {
    "status": "ok", "fr67_confidence": "0.8", "serve_contact": "131", "setter_track": "4",
    "setter_touched": "True", "set_contact": "194",
}


def clip(n: int) -> str:
    return f"jpn-usa-vnl2026/rally_{n:04d}"


# The rallies reached: (clip, label, net distance, lateral position, extra run cells).
REACHED = [
    (clip(1), LEFT, 0.6, 1.4, {}),
    (clip(2), MIDDLE, 1.0, 1.8, {}),
    (clip(3), MIDDLE, 0.7, 4.6, {}),
    (clip(4), RIGHT, 0.9, 7.5, {}),
    (clip(5), LEFT, 0.5, 3.0, {}),
    # An unknown touch is not "no touch": the rally is reached.
    (clip(6), RIGHT, 2.0, 6.0, {"setter_touched": ""}),
]
# The rallies the chain stops on, one per reason, with the run cells that stop it.
STOPPED = [
    (clip(7), LEFT, {"status": "failed: decoder"}),
    (clip(8), MIDDLE, {"serve_contact": ""}),
    (clip(9), RIGHT, {"setter_track": ""}),
    (clip(10), LEFT, {"setter_touched": "False"}),
    (clip(11), MIDDLE, {"set_contact": ""}),
    (clip(12), RIGHT, {"lateral_position": ""}),
]
NOT_IN_RUN = (clip(13), LEFT)
# Labelled but not scored, each with a full run row, so only the label keeps it out.
UNSCORED = [(clip(14), "NO_SET"), (clip(15), "OTHER_SETTER"), (clip(16), "EXCLUDE")]


class StubConfig:
    """A config object with no loader behind it and no defaults."""

    def __init__(self, values: dict[str, object]) -> None:
        self._values = dict(values)

    def get(self, key: str) -> object:
        if key not in self._values:
            raise KeyError(f"{key} is not set")
        return self._values[key]


def stage(weight: float = COACH_WEIGHT) -> DirectionClassifier:
    return DirectionClassifier(StubConfig({
        CONFIG_KEY_PENALTY: PENALTY,
        CONFIG_KEY_LOGISTIC_PENALTY: LOGISTIC_PENALTY,
        CONFIG_KEY_MAX_ITERATIONS: MAX_ITERATIONS,
        CONFIG_KEY_TOLERANCE: float(TOLERANCE_YAML),
        CONFIG_KEY_COACH_WEIGHT: weight,
    }))


def config_text(weight: object = COACH_WEIGHT) -> str:
    return (
        f"classify:\n  ridge_penalty: {PENALTY}\n  logistic_penalty: {LOGISTIC_PENALTY}\n"
        f"  logistic_max_iterations: {MAX_ITERATIONS}\n  logistic_tolerance: {TOLERANCE_YAML}\n"
        f"  coach_weight: {weight}\n"
    )


def reviewed_rows() -> list[FeatureRow]:
    return [FeatureRow(c, m, d, n, None, lat) for c, m, d, n, lat in REVIEWED]


def run_row(clip_id: str, net: float = 1.0, lateral: float = 4.5, **changes: str) -> dict[str, str]:
    row = {"clip_id": clip_id, **COMPLETE, "net_distance": str(net), "lateral_position": str(lateral)}
    row.update(changes)
    return row


def run_rows() -> list[dict[str, str]]:
    rows = [run_row(c, n, lat, **extra) for c, _, n, lat, extra in REACHED]
    rows += [run_row(c, **extra) for c, _, extra in STOPPED]
    rows += [run_row(c) for c, _ in UNSCORED]
    return rows


def label_rows() -> list[dict[str, str]]:
    pairs = [(c, label) for c, label, *_ in REACHED] + [(c, label) for c, label, _ in STOPPED]
    pairs += [NOT_IN_RUN, *UNSCORED]
    return [{"clip_id": c, "label": label} for c, label in pairs]


def write_csv(path: Path, columns, rows) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def write_reviewed(path: Path) -> Path:
    rows = [dict(zip(REVIEWED_COLUMNS, (c, m, d, n, "", lat))) for c, m, d, n, lat in REVIEWED]
    return write_csv(path, REVIEWED_COLUMNS, rows)


def write_rules(path: Path, *lines: str) -> Path:
    path.write_text("\n".join((RULES_HEADER, *lines)) + "\n", encoding="utf-8")
    return path


def read_rules_file(path: Path):
    from src.coach.rules import read_rules

    return read_rules(path)


# ----------------------------------------------------------------------------
# Independent references
# ----------------------------------------------------------------------------


def reference_wilson(correct: int, total: int) -> Optional[list[float]]:
    """The Wilson score interval, from its textbook form, rounded to 3 places."""
    if total == 0:
        return None
    z = NormalDist().inv_cdf(0.975)
    p = correct / total
    n = total
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(min(1.0, max(0.0, centre - half)), 3), round(min(1.0, max(0.0, centre + half)), 3)]


def argmax(distribution: dict[str, float]) -> str:
    best = LEFT
    for d in DIRECTIONS:
        if distribution[d] > distribution[best]:
            best = d
    return best


def rule_prior(lateral: float) -> Optional[dict[str, float]]:
    """The test rule's prior, from its statement: below the bound, the rule's distribution."""
    return RULE_DISTRIBUTION if lateral < RULE_MAX_LATERAL else None


def expected_predictions(weight: float = COACH_WEIGHT) -> dict[str, dict[str, str]]:
    """Every reached rally's predictions, from FR-34 fitted here on the reviewed rows."""
    classifier = stage(weight)
    rows = reviewed_rows()
    logistic = classifier.fit(rows, "position", "logistic")
    ridge = classifier.fit(rows, "position", "ridge")
    counts = Counter(d for _, _, d, _, _ in REVIEWED)
    majority = max(DIRECTIONS, key=lambda d: counts[d])
    out = {}
    for c, _, net, lateral, _ in REACHED:
        row = FeatureRow(c, "jpn-usa-vnl2026", LEFT, net, None, lateral)
        model = logistic.probabilities(row)
        prior = rule_prior(lateral)
        blended = model if prior is None else {
            d: (1 - weight) * model[d] + weight * prior[d] for d in DIRECTIONS
        }
        out[c] = {
            "logistic": argmax(model),
            "logistic_with_rules": argmax(blended),
            "ridge": ridge.predict(row),
            "majority": majority,
        }
    return out


def expected_reason(changes: dict[str, str]) -> str:
    """The rally runner's reason for a summary built by hand from the changed cells."""
    summary: dict[str, Any] = {
        "status": "ok", "serve_contact": 131.0, "setter_track": 4.0, "setter_touched": True,
        "set_contact": 194.0, "net_distance": 1.0, "lateral_position": 4.5,
    }
    for key, value in changes.items():
        if key == "status":
            summary[key] = value
        elif key == "setter_touched":
            summary[key] = {"True": True, "False": False}.get(value)
        else:
            summary[key] = None if value == "" else float(value)
    reason = stopped(summary)
    assert reason is not None
    return reason


# ----------------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------------

# Kept before any test replaces them; only the tests in a repository of their
# own call these.
REAL_UNCOMMITTED = evaluate_test.uncommitted
REAL_HEAD = evaluate_test.head


@pytest.fixture(autouse=True)
def _isolated_from_the_real_corpus(tmp_path: Path, monkeypatch) -> None:
    """Every test: the five inputs point under tmp_path and git cannot be asked.

    The held-out labels are read once, by the main session; no test here may
    open them or ask the repository's git for its state.
    """
    for name in ("LABELS", "RULES", "REVIEWED", "RUN", "CONFIG"):
        monkeypatch.setattr(evaluate_test, name, tmp_path / "unset" / f"{name.lower()}.csv")

    def refuse(*args, **kwargs):
        raise AssertionError("a test asked the real repository's git")

    monkeypatch.setattr(evaluate_test, "uncommitted", refuse)
    monkeypatch.setattr(evaluate_test, "head", refuse)



@pytest.fixture(name="evaluation")
def evaluation_fixture(tmp_path: Path, monkeypatch) -> dict[str, Any]:
    monkeypatch.setattr(evaluate_test, "RUN", tmp_path / "run.csv")
    rules = read_rules_file(write_rules(tmp_path / "rules.csv", RULE_LINE))
    run = {r["clip_id"]: r for r in run_rows()}
    return evaluate(label_rows(), run, reviewed_rows(), rules, stage())


@pytest.fixture(name="files")
def files_fixture(tmp_path: Path, monkeypatch) -> dict[str, Path]:
    """Every input as a tmp file, and git replaced, so main touches nothing real."""
    config = tmp_path / "config.yaml"
    config.write_text(config_text(), encoding="utf-8")
    files = {
        "LABELS": write_csv(tmp_path / "test_labels.csv", ("clip_id", "label"), label_rows()),
        "RULES": write_rules(tmp_path / "coach_rules.csv", RULE_LINE),
        "REVIEWED": write_reviewed(tmp_path / "reviewed.csv"),
        "RUN": write_csv(tmp_path / "corpus_run.csv", RUN_COLUMNS, run_rows()),
        "CONFIG": config,
    }
    for name, path in files.items():
        monkeypatch.setattr(evaluate_test, name, path)
    monkeypatch.setattr(evaluate_test, "uncommitted", lambda paths: [])
    monkeypatch.setattr(evaluate_test, "head", lambda: FAKE_COMMIT)
    return files


FAKE_COMMIT = "0123456789abcdef0123456789abcdef01234567"


def run_ok(capsys, *argv: str) -> dict[str, Any]:
    assert main(list(argv)) == 0
    return json.loads(capsys.readouterr().out)


def assert_fails(capsys, expected: str, *argv: str) -> None:
    assert main(list(argv)) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert expected in captured.err, captured.err


# ----------------------------------------------------------------------------
# The fixture can tell the predictors apart
# ----------------------------------------------------------------------------


def test_the_four_predictors_disagree_somewhere_on_the_reached_rallies():
    """Otherwise a predictor reported under another's name would pass."""
    predictions = expected_predictions()
    for one, other in [("logistic", "logistic_with_rules"), ("logistic", "ridge"),
                       ("logistic", "majority"), ("ridge", "majority")]:
        assert any(p[one] != p[other] for p in predictions.values()), (one, other)


def test_the_test_rule_fires_on_some_reached_rallies_and_not_all():
    fired = [c for c, _, _, lateral, _ in REACHED if rule_prior(lateral) is not None]
    assert 0 < len(fired) < len(REACHED)


# ----------------------------------------------------------------------------
# The declared constants
# ----------------------------------------------------------------------------


def test_the_default_inputs_are_the_corpus_s():
    assert DEFAULTS["LABELS"] == REPO_ROOT / "corpus" / "test_labels.csv"
    assert DEFAULTS["RULES"] == REPO_ROOT / "corpus" / "coach_rules.csv"
    assert DEFAULTS["REVIEWED"] == REPO_ROOT / "corpus" / "reviewed_features.csv"
    assert DEFAULTS["RUN"] == REPO_ROOT / "data" / "derived" / "corpus_run.csv"
    assert DEFAULTS["CONFIG"] == REPO_ROOT / "config" / "default.yaml"


def test_the_frozen_paths_hold_the_labels_rules_training_table_config_and_both_stages():
    """The docstring: it refuses while any of these has uncommitted changes."""
    frozen = set(evaluate_test.FROZEN)
    for name in ("LABELS", "RULES", "REVIEWED", "CONFIG"):
        assert DEFAULTS[name].relative_to(REPO_ROOT).as_posix() in frozen
    assert {"src/classify", "src/coach"} <= frozen


def test_the_held_out_match_is_japan_usa_s_corpus_id():
    """CONTEXT.md section 10: the trial clips were imported as jpn-usa-vnl2026."""
    assert MATCH == "jpn-usa-vnl2026"


def test_the_feature_set_is_fr34_s_position():
    assert evaluate_test.FEATURE_SET == "position"


# ----------------------------------------------------------------------------
# wilson
# ----------------------------------------------------------------------------

# Hand-computed with z = 1.959964 (and matching published Wilson tables):
# 0/10 -> (0, 0.2775), 10/10 -> (0.7225, 1), 5/10 -> (0.2366, 0.7634).
@pytest.mark.parametrize(
    "correct, total, expected",
    [(0, 10, (0.0, 0.278)), (10, 10, (0.722, 1.0)), (5, 10, (0.237, 0.763))],
)
def test_wilson_matches_hand_computed_intervals(correct: int, total: int, expected):
    assert wilson(correct, total) == expected


def test_wilson_is_none_for_no_rallies():
    assert wilson(0, 0) is None


@pytest.mark.parametrize("total", range(1, 41))
def test_wilson_agrees_with_the_textbook_form_for_every_count(total: int):
    for correct in range(total + 1):
        assert list(wilson(correct, total)) == reference_wilson(correct, total), (correct, total)


@pytest.mark.parametrize("total", [7, 9, 14, 17, 18, 28, 29, 33])
def test_wilson_s_lower_bound_for_none_correct_is_a_positive_zero(total: int):
    """At these totals the unclipped bound is a rounding error below zero,
    which would print as -0.0 in the evaluation's JSON."""
    low, high = wilson(0, total)
    assert low == 0.0 and math.copysign(1.0, low) == 1.0
    assert json.dumps(low) == "0.0"
    assert 0.0 <= high <= 1.0


def test_wilson_s_bounds_stay_within_zero_and_one():
    for total in range(1, 120):
        for correct in (0, total):
            low, high = wilson(correct, total)
            assert 0.0 <= low <= high <= 1.0


# ----------------------------------------------------------------------------
# summary_of
# ----------------------------------------------------------------------------


def test_summary_of_turns_number_cells_into_floats_and_empty_ones_into_none():
    row = run_row("x", net=1.25, lateral=3.5, serve_contact=" 131 ", set_contact="")
    summary = summary_of(row)
    assert summary["serve_contact"] == 131.0
    assert summary["setter_track"] == 4.0
    assert summary["set_contact"] is None
    assert summary["net_distance"] == 1.25
    assert summary["lateral_position"] == 3.5
    assert summary["clip_id"] == "x"
    assert summary["status"] == "ok"


def test_summary_of_reads_a_missing_column_as_none():
    summary = summary_of({"clip_id": "x", "status": "ok"})
    for key in ("serve_contact", "setter_track", "setter_touched", "set_contact",
                "net_distance", "lateral_position"):
        assert summary[key] is None


@pytest.mark.parametrize("cell, expected", [("True", True), ("False", False), ("", None), (" False ", False)])
def test_summary_of_reads_setter_touched_as_true_false_or_unknown(cell: str, expected):
    assert summary_of(run_row("x", setter_touched=cell))["setter_touched"] is expected


@pytest.mark.parametrize("key", ["serve_contact", "setter_track", "set_contact", "net_distance", "lateral_position"])
def test_summary_of_refuses_a_non_numeric_cell_naming_the_run_and_clip(key: str, tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_test, "RUN", tmp_path / "the_run.csv")
    with pytest.raises(EvaluationError, match=re.escape(
        f"{tmp_path / 'the_run.csv'}: jpn/rally_0042 has {key} 'near', not a number"
    )):
        summary_of(run_row("jpn/rally_0042", **{key: "near"}))


@pytest.mark.parametrize("cell", ["nan", "inf", "-inf", "NaN"])
@pytest.mark.parametrize("key", ["serve_contact", "setter_track", "set_contact", "net_distance", "lateral_position"])
def test_summary_of_refuses_a_non_finite_cell_naming_the_run_and_clip(key: str, cell: str, tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_test, "RUN", tmp_path / "the_run.csv")
    with pytest.raises(EvaluationError, match=re.escape(
        f"{tmp_path / 'the_run.csv'}: jpn/rally_0042 has {key} {cell!r}, not a finite number"
    )):
        summary_of(run_row("jpn/rally_0042", **{key: cell}))


def test_a_summary_with_a_position_reaches_the_rally_runner_s_rule():
    assert stopped(summary_of(run_row("x"))) is None


# ----------------------------------------------------------------------------
# evaluate: what is scored
# ----------------------------------------------------------------------------


def test_only_left_middle_and_right_are_scored(evaluation):
    scored = {r["clip_id"] for r in evaluation["rallies"]}
    expected = {r["clip_id"] for r in label_rows() if r["label"] in DIRECTIONS}
    assert scored == expected
    assert evaluation["scored"] == len(expected)
    assert not scored & {c for c, _ in UNSCORED}


def test_every_label_is_counted_scored_or_not(evaluation):
    assert evaluation["labels"] == dict(Counter(r["label"] for r in label_rows()))
    for label in NOT_SCORED:
        assert evaluation["labels"][label] == 1


def test_reached_counts_the_rallies_with_a_setter_position(evaluation):
    assert evaluation["reached"] == len(REACHED)


def test_a_rally_missing_from_the_run_has_that_reason_and_no_prediction(evaluation):
    (rally,) = [r for r in evaluation["rallies"] if r["clip_id"] == NOT_IN_RUN[0]]
    assert rally["reason"] == "not in the run"
    assert "predictions" not in rally


@pytest.mark.parametrize("index", range(len(STOPPED)))
def test_a_rally_the_chain_stops_on_has_the_runner_s_reason_and_no_prediction(evaluation, index: int):
    clip_id, label, changes = STOPPED[index]
    (rally,) = [r for r in evaluation["rallies"] if r["clip_id"] == clip_id]
    assert rally["reason"] == expected_reason(changes)
    assert rally["label"] == label
    assert "predictions" not in rally


def test_the_stopped_rallies_cover_every_reason_the_runner_gives():
    reasons = {expected_reason(changes) for _, _, changes in STOPPED}
    assert len(reasons) == len(STOPPED)


def test_stopped_because_counts_each_reason(evaluation):
    expected = Counter(expected_reason(changes) for _, _, changes in STOPPED)
    expected["not in the run"] += 1
    assert evaluation["stoppedBecause"] == dict(expected)


def test_stopped_because_counts_a_repeated_reason_and_lists_the_commonest_first(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_test, "RUN", tmp_path / "run.csv")
    labels = [{"clip_id": clip(n), "label": LEFT} for n in (1, 2, 3)]
    run = {clip(1): run_row(clip(1), serve_contact=""), clip(2): run_row(clip(2), serve_contact="")}
    rules = read_rules_file(write_rules(tmp_path / "rules.csv", RULE_LINE))
    result = evaluate(labels, run, reviewed_rows(), rules, stage())
    serve = expected_reason({"serve_contact": ""})
    assert result["stoppedBecause"] == {serve: 2, "not in the run": 1}
    assert list(result["stoppedBecause"]) == [serve, "not in the run"]


# ----------------------------------------------------------------------------
# evaluate: the predictions
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("predictor", evaluate_test.PREDICTORS)
def test_each_predictor_s_predictions_are_fr34_s_fitted_on_the_reviewed_rows(evaluation, predictor: str):
    expected = expected_predictions()
    for rally in evaluation["rallies"]:
        if rally["reason"] is None:
            assert rally["predictions"][predictor] == expected[rally["clip_id"]][predictor], rally["clip_id"]


def test_the_blend_uses_the_configured_weight(tmp_path, monkeypatch):
    """At weight zero the rules fire and move nothing."""
    monkeypatch.setattr(evaluate_test, "RUN", tmp_path / "run.csv")
    rules = read_rules_file(write_rules(tmp_path / "rules.csv", RULE_LINE))
    run = {r["clip_id"]: r for r in run_rows()}
    result = evaluate(label_rows(), run, reviewed_rows(), rules, stage(0.0))
    reached = [r for r in result["rallies"] if r["reason"] is None]
    assert result["rulesFiredOn"] > 0
    for rally in reached:
        assert rally["predictions"]["logistic_with_rules"] == rally["predictions"]["logistic"]


def test_each_reached_rally_carries_its_features_and_the_rules_that_fired(evaluation):
    by_clip = {c: (net, lateral) for c, _, net, lateral, _ in REACHED}
    for rally in evaluation["rallies"]:
        if rally["reason"] is None:
            net, lateral = by_clip[rally["clip_id"]]
            assert rally["features"] == {"net_distance": net, "lateral_position": lateral}
            assert rally["rulesFired"] == ([RULE_ID] if rule_prior(lateral) else [])


def test_rules_fired_on_counts_the_reached_rallies_a_rule_fired_on(evaluation):
    expected = sum(1 for _, _, _, lateral, _ in REACHED if rule_prior(lateral) is not None)
    assert evaluation["rulesFiredOn"] == expected


# ----------------------------------------------------------------------------
# evaluate: the scores
# ----------------------------------------------------------------------------


def hits(predictor: str) -> list[tuple[str, str]]:
    """(clip, label) of each reached rally the predictor gets right."""
    expected = expected_predictions()
    return [(c, label) for c, label, *_ in REACHED if expected[c][predictor] == label]


@pytest.mark.parametrize("predictor", evaluate_test.PREDICTORS)
def test_end_to_end_counts_every_scored_rally_a_miss_unless_reached_and_right(evaluation, predictor: str):
    correct = len(hits(predictor))
    total = evaluation["scored"]
    end = evaluation["scores"][predictor]["endToEnd"]
    assert end["correct"] == correct
    assert end["total"] == total
    assert end["total"] > evaluation["reached"]
    assert list(end["interval95"]) == reference_wilson(correct, total)


@pytest.mark.parametrize("predictor", evaluate_test.PREDICTORS)
def test_model_only_counts_only_the_rallies_the_chain_reaches(evaluation, predictor: str):
    correct = len(hits(predictor))
    model = evaluation["scores"][predictor]["modelOnly"]
    assert model["correct"] == correct
    assert model["total"] == len(REACHED)
    assert list(model["interval95"]) == reference_wilson(correct, len(REACHED))


@pytest.mark.parametrize("predictor", evaluate_test.PREDICTORS)
def test_by_direction_is_right_of_every_scored_rally_with_that_label(evaluation, predictor: str):
    right = Counter(label for _, label in hits(predictor))
    scored = Counter(r["label"] for r in label_rows() if r["label"] in DIRECTIONS)
    expected = {d: f"{right[d]}/{scored[d]}" for d in DIRECTIONS}
    assert evaluation["scores"][predictor]["endToEnd"]["byDirection"] == expected


def test_the_scores_differ_between_predictors(evaluation):
    """So a score computed from the wrong predictor's predictions would show."""
    correct = {p: evaluation["scores"][p]["endToEnd"]["correct"] for p in evaluate_test.PREDICTORS}
    assert len(set(correct.values())) > 1


def test_with_nothing_reached_model_only_has_no_interval(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_test, "RUN", tmp_path / "run.csv")
    labels = [{"clip_id": clip(1), "label": LEFT}, {"clip_id": clip(2), "label": RIGHT}]
    run = {clip(1): run_row(clip(1), status="failed")}
    rules = read_rules_file(write_rules(tmp_path / "rules.csv", RULE_LINE))
    result = evaluate(labels, run, reviewed_rows(), rules, stage())
    for predictor in evaluate_test.PREDICTORS:
        scores = result["scores"][predictor]
        assert scores["modelOnly"] == {"correct": 0, "total": 0, "interval95": None}
        assert scores["endToEnd"]["correct"] == 0
        assert list(scores["endToEnd"]["interval95"]) == reference_wilson(0, 2)
    assert result["reached"] == 0
    assert result["rulesFiredOn"] == 0


# ----------------------------------------------------------------------------
# uncommitted and head, in a repository of the test's own
# ----------------------------------------------------------------------------


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
         "-c", "commit.gpgsign=false", *args],
        cwd=repo, capture_output=True, text=True, check=True,
    ).stdout


@pytest.fixture(name="repo")
def repo_fixture(tmp_path: Path, monkeypatch) -> Path:
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    repo = tmp_path / "repo"
    (repo / "src" / "coach").mkdir(parents=True)
    for name in ("labels.csv", "rules.csv", "other.txt", "src/coach/rules.py"):
        (repo / name).write_text("committed\n", encoding="utf-8")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "initial")
    monkeypatch.setattr(evaluate_test, "ROOT", repo)
    return repo


def test_uncommitted_names_changed_and_new_paths_among_those_asked_and_no_others(repo: Path):
    paths = ["labels.csv", "rules.csv", "src/coach", "new.csv"]
    assert REAL_UNCOMMITTED(paths) == []
    (repo / "labels.csv").write_text("changed\n", encoding="utf-8")
    (repo / "src" / "coach" / "rules.py").write_text("changed\n", encoding="utf-8")
    (repo / "new.csv").write_text("new\n", encoding="utf-8")
    (repo / "other.txt").write_text("changed, but not asked about\n", encoding="utf-8")
    assert sorted(REAL_UNCOMMITTED(paths)) == ["labels.csv", "new.csv", "src/coach/rules.py"]


def test_uncommitted_counts_a_staged_change_too(repo: Path):
    (repo / "rules.csv").write_text("changed\n", encoding="utf-8")
    git(repo, "add", "rules.csv")
    assert REAL_UNCOMMITTED(["rules.csv"]) == ["rules.csv"]


def test_uncommitted_outside_a_repository_raises_naming_git(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    bare = tmp_path / "not_a_repo"
    bare.mkdir()
    monkeypatch.setattr(evaluate_test, "ROOT", bare)
    with pytest.raises(EvaluationError, match="^git status failed: "):
        REAL_UNCOMMITTED(["x"])


def test_head_is_the_current_commit(repo: Path):
    assert REAL_HEAD() == git(repo, "log", "-1", "--format=%H").strip()


# ----------------------------------------------------------------------------
# main: refusals
# ----------------------------------------------------------------------------


def test_main_refuses_uncommitted_inputs_naming_them_and_reads_nothing(files, capsys, monkeypatch, tmp_path):
    asked: list[tuple[str, ...]] = []

    def dirty(paths):
        asked.append(tuple(paths))
        return ["corpus/test_labels.csv", "src/coach/rules.py"]

    def no_read(*args, **kwargs):
        raise AssertionError("an input was read")

    monkeypatch.setattr(evaluate_test, "uncommitted", dirty)
    monkeypatch.setattr(evaluate_test, "_read", no_read)
    monkeypatch.setattr(evaluate_test, "_sha256", no_read)
    out = tmp_path / "never.json"
    assert_fails(capsys, "commit these before the evaluation: corpus/test_labels.csv, src/coach/rules.py",
                 "--output", str(out))
    assert asked == [tuple(evaluate_test.FROZEN)]
    assert not out.exists()


def test_main_refuses_unknown_labels_naming_the_file_and_them(files, capsys):
    rows = label_rows() + [{"clip_id": clip(20), "label": "LEFTT"}, {"clip_id": clip(21), "label": "left"}]
    write_csv(files["LABELS"], ("clip_id", "label"), rows)
    assert_fails(capsys, f"{files['LABELS']} has unknown label(s) LEFTT, left")


def test_main_refuses_a_clip_labelled_twice_naming_the_file_and_clip(files, capsys):
    rows = label_rows() + [{"clip_id": clip(3), "label": RIGHT}]
    write_csv(files["LABELS"], ("clip_id", "label"), rows)
    assert_fails(capsys, f"{files['LABELS']} labels {clip(3)} more than once")


@pytest.mark.parametrize("empty", ["", "   "])
def test_main_refuses_a_label_with_an_empty_clip_id_naming_the_file(files, capsys, empty: str):
    rows = label_rows() + [{"clip_id": empty, "label": LEFT}]
    write_csv(files["LABELS"], ("clip_id", "label"), rows)
    assert_fails(capsys, f"{files['LABELS']} has a row with an empty clip_id")


def padded_labels(padding: dict[str, str]) -> list[dict[str, str]]:
    """The fixture's labels with some clip ids written as ``padding`` gives them ({} is the id)."""
    return [
        {"clip_id": padding.get(r["clip_id"], "{}").format(r["clip_id"]), "label": r["label"]}
        for r in label_rows()
    ]


def refuses_padded_ids_before_the_run(files, capsys, monkeypatch, padding: dict[str, str]) -> None:
    """main exits 1 naming the labels file and the stripped ids, and never reads the run."""
    write_csv(files["LABELS"], ("clip_id", "label"), padded_labels(padding))
    files["RUN"].unlink()
    real_read = evaluate_test._read
    read: list[Path] = []

    def spy(path, columns):
        read.append(path)
        return real_read(path, columns)

    monkeypatch.setattr(evaluate_test, "_read", spy)
    assert_fails(capsys, f"{files['LABELS']} has clip ids with spaces around them: {', '.join(sorted(padding))}")
    assert files["RUN"] not in read


@pytest.mark.parametrize("pattern", [" {}", "{} ", "  {}  "], ids=["leading", "trailing", "both"])
def test_main_refuses_a_clip_id_with_spaces_around_it_naming_the_file_and_id(files, capsys, monkeypatch, pattern):
    """A padded id would pass every check on the stripped id and then miss the run's row."""
    refuses_padded_ids_before_the_run(files, capsys, monkeypatch, {clip(3): pattern})


def test_main_names_every_padded_clip_id_stripped_and_sorted(files, capsys, monkeypatch):
    padding = {clip(5): " {}", clip(2): "{} ", clip(14): " {} "}
    refuses_padded_ids_before_the_run(files, capsys, monkeypatch, padding)


def test_main_refuses_clips_outside_the_held_out_match_naming_them_all(files, capsys):
    """Another match, a match id that only starts the same, and the bare match id."""
    foreign = ["usa-bra-vnl2026/rally_0001", "jpn-usa-vnl2026x/rally_0002", MATCH]
    rows = label_rows() + [{"clip_id": c, "label": LEFT} for c in foreign]
    write_csv(files["LABELS"], ("clip_id", "label"), rows)
    assert_fails(capsys, f"{files['LABELS']} labels clips outside {MATCH}: {', '.join(sorted(foreign))}")


def test_main_refuses_labelled_clips_that_are_in_the_training_table_naming_both(files, capsys):
    """The held-out clips must never be among the rows the predictors are trained on."""
    leaked = [clip(4), clip(14)]
    rows = [dict(zip(REVIEWED_COLUMNS, (c, m, d, n, "", lat))) for c, m, d, n, lat in REVIEWED]
    rows += [dict(zip(REVIEWED_COLUMNS, (c, "a", RIGHT, 1.0, "", 7.0))) for c in leaked]
    write_csv(files["REVIEWED"], REVIEWED_COLUMNS, rows)
    assert_fails(
        capsys,
        f"{files['LABELS']} labels clips in the training table {files['REVIEWED']}: {', '.join(sorted(leaked))}",
    )


def test_the_fixture_s_labels_are_all_held_out_clips_absent_from_the_training_table():
    """So the success tests pass for the right reason, not past the two refusals above."""
    ids = {r["clip_id"] for r in label_rows()}
    assert all(c.startswith(MATCH + "/") for c in ids)
    assert not ids & {c for c, *_ in REVIEWED}


@pytest.mark.parametrize("cell", ["nan", "inf"])
def test_a_non_finite_run_cell_exits_one_naming_the_run_and_clip(files, capsys, cell: str):
    rows = run_rows()
    rows[1]["lateral_position"] = cell
    write_csv(files["RUN"], RUN_COLUMNS, rows)
    assert_fails(capsys, f"{files['RUN']}: {clip(2)} has lateral_position {cell!r}, not a finite number")


def test_bad_labels_are_refused_before_the_run_is_read(files, capsys):
    files["RUN"].unlink()
    write_csv(files["LABELS"], ("clip_id", "label"), [{"clip_id": clip(1), "label": "SIDEWAYS"}])
    assert_fails(capsys, f"{files['LABELS']} has unknown label(s) SIDEWAYS")


@pytest.mark.parametrize("name", ["LABELS", "RUN"])
def test_a_missing_labels_or_run_file_exits_one_naming_it(files, capsys, name: str):
    files[name].unlink()
    assert_fails(capsys, f"{files[name]} cannot be read")


def test_a_labels_file_without_the_label_column_exits_one_naming_it(files, capsys):
    write_csv(files["LABELS"], ("clip_id", "direction"), [{"clip_id": clip(1), "direction": LEFT}])
    assert_fails(capsys, f"{files['LABELS']} lacks the column(s) label")


def test_a_run_without_the_status_column_exits_one_naming_it(files, capsys):
    columns = [c for c in RUN_COLUMNS if c != "status"]
    rows = [{k: v for k, v in r.items() if k != "status"} for r in run_rows()]
    write_csv(files["RUN"], columns, rows)
    assert_fails(capsys, f"{files['RUN']} lacks the column(s) status")


def test_a_non_numeric_run_cell_exits_one_naming_the_run_and_clip(files, capsys):
    rows = run_rows()
    rows[0]["net_distance"] = "close"
    write_csv(files["RUN"], RUN_COLUMNS, rows)
    assert_fails(capsys, f"{files['RUN']}: {clip(1)} has net_distance 'close', not a number")


def test_a_missing_rules_file_exits_one_naming_it(files, capsys):
    files["RULES"].unlink()
    assert_fails(capsys, f"{files['RULES']} cannot be read")


def test_a_missing_reviewed_table_exits_one_naming_it(files, capsys):
    files["REVIEWED"].unlink()
    assert_fails(capsys, str(files["REVIEWED"]))


def test_a_missing_config_exits_one_naming_it(files, capsys):
    files["CONFIG"].unlink()
    assert_fails(capsys, files["CONFIG"].name)


@pytest.mark.parametrize(
    "weight, expected",
    [(1.5, f"{CONFIG_KEY_COACH_WEIGHT} must be at most 1, got 1.5"),
     ("true", f"{CONFIG_KEY_COACH_WEIGHT} must be a number, got True")],
)
def test_a_bad_coach_weight_exits_one_naming_the_key(files, capsys, weight, expected: str):
    files["CONFIG"].write_text(config_text(weight), encoding="utf-8")
    assert_fails(capsys, expected)


def test_nothing_is_written_when_an_input_is_unusable(files, tmp_path):
    files["RULES"].unlink()
    out = tmp_path / "never.json"
    assert main(["--output", str(out)]) == 1
    assert not out.exists()


# ----------------------------------------------------------------------------
# main: the evaluation
# ----------------------------------------------------------------------------


def test_main_prints_the_evaluation_with_its_provenance_and_exits_zero(files, capsys):
    result = run_ok(capsys)
    assert result["commit"] == FAKE_COMMIT
    assert result["labelsSha256"] == hashlib.sha256(files["LABELS"].read_bytes()).hexdigest()
    assert result["rulesSha256"] == hashlib.sha256(files["RULES"].read_bytes()).hexdigest()
    assert result["coachWeight"] == COACH_WEIGHT
    assert result["featureSet"] == "position"


def test_main_records_the_training_table_s_and_the_run_s_checksums(files, capsys):
    result = run_ok(capsys)
    assert result["reviewedSha256"] == hashlib.sha256(files["REVIEWED"].read_bytes()).hexdigest()
    assert result["runSha256"] == hashlib.sha256(files["RUN"].read_bytes()).hexdigest()


def test_the_four_checksums_are_of_their_own_files(files, capsys):
    result = run_ok(capsys)
    sums = [result[k] for k in ("labelsSha256", "rulesSha256", "reviewedSha256", "runSha256")]
    assert len(set(sums)) == len(sums)


def test_a_one_byte_change_to_the_run_changes_only_its_checksum(files, capsys):
    """The run is gitignored, so its checksum is the only record of which run was scored."""
    first = run_ok(capsys)
    with files["RUN"].open("a", encoding="utf-8") as handle:
        handle.write("\n")
    second = run_ok(capsys)
    assert second["runSha256"] != first["runSha256"]
    for key in ("labelsSha256", "rulesSha256", "reviewedSha256"):
        assert second[key] == first[key]


def test_main_s_evaluation_is_evaluate_s_on_the_same_inputs(files, capsys, monkeypatch):
    result = run_ok(capsys)
    rules = read_rules_file(files["RULES"])
    run = {r["clip_id"]: r for r in run_rows()}
    direct = json.loads(json.dumps(evaluate(label_rows(), run, reviewed_rows(), rules, stage())))
    for key, value in direct.items():
        assert result[key] == value, key


def test_main_s_coach_weight_is_the_config_s(files, capsys):
    files["CONFIG"].write_text(config_text(0.25), encoding="utf-8")
    assert run_ok(capsys)["coachWeight"] == 0.25


def test_output_writes_exactly_what_is_printed_creating_its_folder(files, capsys, tmp_path):
    out = tmp_path / "new" / "folder" / "test_evaluation.json"
    assert main(["--output", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == capsys.readouterr().out


def test_main_changes_no_input_file(files, capsys):
    before = {k: p.read_bytes() for k, p in files.items()}
    run_ok(capsys)
    assert {k: p.read_bytes() for k, p in files.items()} == before


def test_the_tests_never_point_at_the_real_corpus(files):
    """Guard: the held-out labels are read once, by the main session, not here."""
    for name in ("LABELS", "RULES", "REVIEWED", "RUN", "CONFIG"):
        path = getattr(evaluate_test, name)
        assert REPO_ROOT not in path.parents, name
    assert os.fspath(files["LABELS"]) != os.fspath(REPO_ROOT / "corpus" / "test_labels.csv")
