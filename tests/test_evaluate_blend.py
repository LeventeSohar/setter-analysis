"""
Tests for ``tools/evaluate_blend.py``: the position model with and without the
coach's rules, held out one match at a time.

The tool prints, for FR-34's ``position`` set, the ridge, the logistic
estimator alone and the logistic estimator blended with the coach's rules
(FR-35): correct counts overall and per direction, how many rows a rule fired
on, and how many predictions the rules changed. It is for information only and
chooses nothing, so it must change no input file.

Every expected number here is computed from the stage (FR-34) on the same
synthetic table, with the rules' priors written out from the test rule's own
statement, not read back from the tool or from ``src.coach``. No video, no
model, no OpenCV, no other stage's output (NFR-R8); every input is a file
under ``tmp_path``.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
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
from tools import evaluate_blend
from tools.evaluate_blend import FEATURE_SET, main

LEFT, MIDDLE, RIGHT = DIRECTIONS
REPO_ROOT = Path(__file__).resolve().parents[1]

# Chosen for the tests, not read from the shipped config (test_config.py pins
# that).
PENALTY = 10.0
LOGISTIC_PENALTY = 1.0
MAX_ITERATIONS = 100
TOLERANCE_YAML = "1.0e-10"  # PyYAML reads "1e-10", with no point, as a string
COACH_WEIGHT = 0.3

TABLE_COLUMNS = (
    "clip_id", "match_id", "direction", "net_distance", "shoulder_angle", "lateral_position",
)

# Two matches; the lateral position separates the directions, b/4 a RIGHT set
# from the middle.
TABLE = [
    ("a/1", "a", LEFT, 0.5, 1.0),
    ("a/2", "a", LEFT, 1.0, 1.5),
    ("a/3", "a", MIDDLE, 0.3, 4.5),
    ("a/4", "a", MIDDLE, 0.8, 4.0),
    ("a/5", "a", RIGHT, 1.2, 8.0),
    ("a/6", "a", RIGHT, 0.6, 7.5),
    ("b/1", "b", LEFT, 0.7, 1.2),
    ("b/2", "b", MIDDLE, 0.4, 4.4),
    ("b/3", "b", RIGHT, 0.9, 7.8),
    ("b/4", "b", RIGHT, 0.5, 4.6),
]

# One rule: below RULE_MAX_LATERAL metres from the left sideline the coach
# expects the middle. It fires on the table's LEFT rows and nowhere else.
RULE_ID = "left_side_goes_middle"
RULE_MAX_LATERAL = 2.0
RULE_DISTRIBUTION = {LEFT: 0.0, MIDDLE: 1.0, RIGHT: 0.0}
RULES_HEADER = (
    "rule_id,description,net_distance_min,net_distance_max,"
    "lateral_position_min,lateral_position_max,left,middle,right"
)
RULE_LINE = f"{RULE_ID},test rule,,,,{RULE_MAX_LATERAL},0,1,0"
NEVER_FIRES = "far_back,never on the table,9,,,,1,0,0"

SUMMARY_KEYS = {"correct", "total", "balanced", "byDirection"}
OUTPUT_KEYS = {
    "featureSet", "coachWeight", "rulesFiredOn", "changedByRules",
    "ridge", "logistic", "logisticWithRules",
}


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


def write_table(path: Path, rows=TABLE) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(TABLE_COLUMNS)
        for clip, match, direction, net, lateral in rows:
            writer.writerow((clip, match, direction, net, "", lateral))
    return path


def write_rules(path: Path, *lines: str) -> Path:
    path.write_text("\n".join((RULES_HEADER, *lines)) + "\n", encoding="utf-8")
    return path


def feature_rows() -> list[FeatureRow]:
    return [FeatureRow(c, m, d, n, None, lat) for c, m, d, n, lat in TABLE]


def priors() -> dict[str, Optional[dict[str, float]]]:
    """The test rule's prior per row, from its statement."""
    return {c: (RULE_DISTRIBUTION if lat < RULE_MAX_LATERAL else None) for c, _, _, _, lat in TABLE}


@pytest.fixture(name="files")
def files_fixture(tmp_path: Path) -> dict[str, Path]:
    config = tmp_path / "config.yaml"
    config.write_text(config_text(), encoding="utf-8")
    return {
        "table": write_table(tmp_path / "reviewed.csv"),
        "rules": write_rules(tmp_path / "rules.csv", RULE_LINE),
        "config": config,
    }


def args(files: dict[str, Path], *extra: str) -> list[str]:
    return [
        "--table", str(files["table"]), "--rules", str(files["rules"]), "--config", str(files["config"]), *extra,
    ]


def run_ok(files: dict[str, Path], capsys, *extra: str) -> dict[str, Any]:
    assert main(args(files, *extra)) == 0
    return json.loads(capsys.readouterr().out)


def summary_of(evaluation) -> dict[str, Any]:
    """The docstring's per-evaluation summary, from the stage's own scores."""
    confusion = evaluation.pooled.confusion
    return {
        "correct": evaluation.pooled.correct,
        "total": evaluation.pooled.total,
        "balanced": round(evaluation.pooled.balanced, 3),
        "byDirection": {d: f"{confusion[k][k]}/{sum(confusion[k])}" for k, d in enumerate(DIRECTIONS)},
    }


# ----------------------------------------------------------------------------
# The constants the docstring states
# ----------------------------------------------------------------------------


def test_the_feature_set_is_fr34_s_position():
    assert FEATURE_SET == "position"


def test_the_default_files_are_the_corpus_s():
    assert evaluate_blend.RULES == REPO_ROOT / "corpus" / "coach_rules.csv"
    assert evaluate_blend.TABLE == REPO_ROOT / "corpus" / "reviewed_features.csv"


def test_importing_the_tool_does_not_import_cv2():
    code = "import sys, tools.evaluate_blend; print('cv2' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout
    assert out.strip() == "False"


# ----------------------------------------------------------------------------
# The ordinary case
# ----------------------------------------------------------------------------


def test_the_summary_holds_the_three_evaluations_and_the_rule_counts(files, capsys):
    result = run_ok(files, capsys)
    assert set(result) == OUTPUT_KEYS
    assert result["featureSet"] == FEATURE_SET
    for name in ("ridge", "logistic", "logisticWithRules"):
        assert set(result[name]) == SUMMARY_KEYS
        assert result[name]["total"] == len(TABLE)


def test_the_coach_weight_is_the_config_s(files, capsys):
    files["config"].write_text(config_text(0.45), encoding="utf-8")
    assert run_ok(files, capsys)["coachWeight"] == 0.45


def test_rules_fired_on_counts_the_rows_a_rule_fired_on(files, capsys):
    expected = sum(p is not None for p in priors().values())
    assert 0 < expected < len(TABLE)
    assert run_ok(files, capsys)["rulesFiredOn"] == expected


def test_changed_by_rules_counts_the_predictions_the_rules_moved(files, capsys):
    plain = stage().evaluate(feature_rows(), FEATURE_SET, "logistic")
    blended = stage().evaluate(feature_rows(), FEATURE_SET, "logistic", priors())
    expected = sum(plain.predictions[c] != blended.predictions[c] for c in plain.predictions)
    assert 0 < expected < len(TABLE)
    assert run_ok(files, capsys)["changedByRules"] == expected


@pytest.mark.parametrize(
    "name, estimator, with_priors",
    [("ridge", "ridge", False), ("logistic", "logistic", False), ("logisticWithRules", "logistic", True)],
)
def test_each_evaluation_is_the_stage_s(files, capsys, name: str, estimator: str, with_priors: bool):
    evaluation = stage().evaluate(feature_rows(), FEATURE_SET, estimator, priors() if with_priors else None)
    assert run_ok(files, capsys)[name] == summary_of(evaluation)


def test_the_three_evaluations_differ_on_this_table(files, capsys):
    """So the test above would see one evaluation reported under another's name."""
    result = run_ok(files, capsys)
    assert result["logistic"] != result["logisticWithRules"]
    assert result["ridge"]["byDirection"] != result["logisticWithRules"]["byDirection"]


def test_by_direction_is_correct_over_true_count(files, capsys):
    result = run_ok(files, capsys)
    for name in ("ridge", "logistic", "logisticWithRules"):
        totals = [int(result[name]["byDirection"][d].split("/")[1]) for d in DIRECTIONS]
        hits = [int(result[name]["byDirection"][d].split("/")[0]) for d in DIRECTIONS]
        assert totals == [sum(1 for r in TABLE if r[2] == d) for d in DIRECTIONS]
        assert sum(hits) == result[name]["correct"]


def test_rules_that_never_fire_change_nothing(files, capsys, tmp_path):
    files["rules"] = write_rules(tmp_path / "never.csv", NEVER_FIRES)
    result = run_ok(files, capsys)
    assert result["rulesFiredOn"] == 0
    assert result["changedByRules"] == 0
    assert result["logistic"] == result["logisticWithRules"]


def test_a_weight_of_zero_fires_the_rules_but_changes_nothing(files, capsys):
    files["config"].write_text(config_text(0), encoding="utf-8")
    result = run_ok(files, capsys)
    assert result["rulesFiredOn"] > 0
    assert result["changedByRules"] == 0


def test_output_writes_exactly_what_is_printed_creating_its_folder(files, capsys, tmp_path):
    out = tmp_path / "new" / "folder" / "blend.json"
    assert main(args(files, "--output", str(out))) == 0
    assert out.read_text(encoding="utf-8") == capsys.readouterr().out


def test_the_tool_changes_no_input_file(files, capsys):
    """For information only: nothing is chosen or written back."""
    before = {k: p.read_bytes() for k, p in files.items()}
    run_ok(files, capsys)
    assert {k: p.read_bytes() for k, p in files.items()} == before


# ----------------------------------------------------------------------------
# Unusable inputs exit 1, naming the fault
# ----------------------------------------------------------------------------


def assert_fails(files, capsys, expected: str) -> None:
    assert main(args(files)) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert expected in captured.err


def test_a_bad_rules_file_exits_one_naming_its_row(files, capsys, tmp_path):
    files["rules"] = write_rules(tmp_path / "bad.csv", "r1,x,,,,abc,0,1,0")
    assert_fails(files, capsys, f"{files['rules']} row 2 (r1): lateral_position_max is 'abc', not a number")


def test_a_rules_file_missing_a_column_exits_one_naming_it(files, capsys, tmp_path):
    files["rules"] = tmp_path / "short.csv"
    files["rules"].write_text("rule_id,description\nr1,x\n", encoding="utf-8")
    assert_fails(files, capsys, f"{files['rules']} lacks the column(s) net_distance_min")


def test_a_missing_rules_file_exits_one_naming_it(files, capsys, tmp_path):
    files["rules"] = tmp_path / "nowhere.csv"
    assert_fails(files, capsys, f"{files['rules']} cannot be read")


def test_a_missing_table_exits_one_naming_it(files, capsys, tmp_path):
    files["table"] = tmp_path / "no_table.csv"
    assert_fails(files, capsys, str(files["table"]))


def test_a_table_with_a_bad_cell_exits_one_naming_its_line(files, capsys, tmp_path):
    files["table"] = write_table(tmp_path / "bad.csv", [*TABLE[:2], ("a/x", "a", LEFT, "near", 1.0), *TABLE[2:]])
    assert_fails(files, capsys, f"{files['table']} line 4")


def test_a_table_whose_fold_lacks_a_direction_exits_one_naming_it(files, capsys, tmp_path):
    files["table"] = write_table(tmp_path / "no_b_left.csv", [r for r in TABLE if r[0] not in ("a/1", "a/2")])
    assert_fails(files, capsys, "holding out b leaves no LEFT to train on")


def test_a_missing_config_exits_one_naming_it(files, capsys, tmp_path):
    files["config"] = tmp_path / "none.yaml"
    assert_fails(files, capsys, "none.yaml")


@pytest.mark.parametrize(
    "weight, expected",
    [(1.5, f"{CONFIG_KEY_COACH_WEIGHT} must be at most 1, got 1.5"), ("true", f"{CONFIG_KEY_COACH_WEIGHT} must be a number, got True")],
)
def test_a_bad_coach_weight_exits_one_naming_the_key(files, capsys, weight, expected: str):
    files["config"].write_text(config_text(weight), encoding="utf-8")
    assert_fails(files, capsys, expected)


def test_a_config_without_the_logistic_keys_exits_one_naming_the_first(files, capsys):
    files["config"].write_text(f"classify:\n  ridge_penalty: {PENALTY}\n", encoding="utf-8")
    assert_fails(files, capsys, f"{CONFIG_KEY_LOGISTIC_PENALTY} is not available")


def test_nothing_is_written_when_an_input_is_unusable(files, tmp_path):
    files["rules"] = tmp_path / "nowhere.csv"
    out = tmp_path / "never.json"
    assert main(args(files, "--output", str(out))) == 1
    assert not out.exists()
