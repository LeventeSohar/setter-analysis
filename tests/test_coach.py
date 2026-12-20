"""
Tests for FR-35, the coach's rules (``src/coach``).

A rules file is a CSV of hand-written conditions on FR-33's two features
(``net_distance``, ``lateral_position``), each with a LEFT / MIDDLE / RIGHT
weighting. These tests write such files into ``tmp_path`` and check the reader's
refusals, the normalisation, the firing rule (min inclusive, max exclusive, an
unbounded side, a missing measurement) and the prior (the mean of the fired
rules' distributions, nothing when none fires), then drive the CLI's ``main``
with argv lists. The stage reads no config, so there is no ``StubConfig``.
No video, no model, no other stage (NFR-R8).

Column names, features and directions come from the module's ``COLUMNS``,
``FEATURES`` and ``DIRECTIONS``, never typed out, so a rename fails at import.
Expected distributions are computed here from the weights written into each
file, not copied from the stage.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Mapping, Optional, Sequence

import pytest

from src.coach import COLUMNS, DIRECTIONS, FEATURES, CoachPrior, CoachRule, RuleError, read_rules
from src.coach.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent
README = REPO_ROOT / "src" / "coach" / "README.md"

NET, LATERAL = FEATURES
WEIGHT_COLUMNS = tuple(direction.lower() for direction in DIRECTIONS)


def bound(feature: str, end: str) -> str:
    """Return the column holding ``feature``'s ``end`` ("min" or "max")."""
    column = f"{feature}_{end}"
    assert column in COLUMNS, f"{column} is not one of COLUMNS"
    return column


def weights(left: object, middle: object, right: object) -> dict[str, object]:
    """Return weight cells keyed by the module's weight columns."""
    return dict(zip(WEIGHT_COLUMNS, (left, middle, right)))


def row(rule_id: str = "r1", description: str = "", **cells: object) -> dict[str, object]:
    """Return one rules row; cells not given are empty."""
    values: dict[str, object] = {"rule_id": rule_id, "description": description}
    values.update(weights(1, 1, 1))
    values.update(cells)
    return values


def write_rules(
    directory: Path,
    rows: Sequence[Mapping[str, object]],
    columns: Sequence[str] = COLUMNS,
    name: str = "rules.csv",
) -> Path:
    """Write a rules CSV with ``columns`` and return its path."""
    path = directory / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for values in rows:
            writer.writerow({c: ("" if values.get(c) is None else values.get(c)) for c in columns})
    return path


def write_table(directory: Path, header: Sequence[str], rows: Sequence[Sequence[object]]) -> Path:
    """Write a feature table and return its path."""
    path = directory / "table.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def ranged(rule_id: str, feature: str, low: Optional[float], high: Optional[float], w=(1, 1, 1)) -> dict:
    """Return a row bounding one feature to [low, high) with weights ``w``."""
    return row(rule_id, **{bound(feature, "min"): low, bound(feature, "max"): high}, **weights(*w))


def normalised(w: Sequence[float]) -> dict[str, float]:
    """Return weights ``w`` (LEFT, MIDDLE, RIGHT) divided by their sum."""
    total = sum(w)
    return {d: x / total for d, x in zip(DIRECTIONS, w)}


def one_rule(tmp_path: Path, values: Mapping[str, object]) -> CoachRule:
    """Read a file holding one row and return its rule."""
    prior = read_rules(write_rules(tmp_path, [values]))
    assert len(prior.rules) == 1
    return prior.rules[0]


# --- the file format -------------------------------------------------------


def test_columns_hold_the_id_description_both_bounds_of_every_feature_and_a_weight_per_direction():
    expected = {"rule_id", "description"}
    expected |= {f"{f}_{end}" for f in FEATURES for end in ("min", "max")}
    expected |= {d.lower() for d in DIRECTIONS}
    assert set(COLUMNS) == expected
    assert len(COLUMNS) == len(expected)


def test_the_features_are_fr33s_net_distance_and_lateral_position():
    assert set(FEATURES) == {"net_distance", "lateral_position"}
    assert set(DIRECTIONS) == {"LEFT", "MIDDLE", "RIGHT"}


def test_the_readme_example_file_reads_as_one_rule(tmp_path):
    block = re.search(r"```\n(rule_id,.*?)```", README.read_text(encoding="utf-8"), re.S)
    assert block, "README.md has no example rules file"
    path = tmp_path / "example.csv"
    path.write_text(block.group(1), encoding="utf-8")
    prior = read_rules(path)
    assert len(prior.rules) == 1
    assert math.isclose(sum(prior.rules[0].distribution.values()), 1.0)


@pytest.mark.parametrize("dropped", COLUMNS)
def test_a_missing_column_is_refused_naming_it_and_the_file(tmp_path, dropped):
    columns = [c for c in COLUMNS if c != dropped]
    path = write_rules(tmp_path, [ranged("r1", NET, 1, 2)], columns=columns)
    with pytest.raises(RuleError, match=re.escape(str(path))) as caught:
        read_rules(path)
    assert re.search(rf"lacks the column\(s\) {re.escape(dropped)}$", str(caught.value))


def test_every_missing_column_is_named_not_only_the_first(tmp_path):
    dropped = WEIGHT_COLUMNS[:2]
    path = write_rules(tmp_path, [], columns=[c for c in COLUMNS if c not in dropped])
    with pytest.raises(RuleError) as caught:
        read_rules(path)
    for column in dropped:
        assert column in str(caught.value)


def test_columns_in_another_order_read_the_same(tmp_path):
    values = ranged("r1", LATERAL, 1, 4, (3, 1, 0))
    forward = read_rules(write_rules(tmp_path, [values], name="a.csv")).rules[0]
    backward = read_rules(write_rules(tmp_path, [values], columns=COLUMNS[::-1], name="b.csv")).rules[0]
    assert forward == backward


def test_a_header_only_file_is_valid_with_no_rules(tmp_path):
    prior = read_rules(write_rules(tmp_path, []))
    assert prior.rules == ()


def test_a_missing_file_is_refused_naming_it(tmp_path):
    path = tmp_path / "absent.csv"
    with pytest.raises(RuleError, match=re.escape(f"{path} cannot be read")):
        read_rules(path)


def test_an_empty_file_is_refused_naming_every_column(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(RuleError, match=re.escape(f"{path} lacks the column(s) {', '.join(COLUMNS)}")):
        read_rules(path)


def test_the_description_and_id_are_read_trimmed(tmp_path):
    rule = one_rule(tmp_path, row("  near_net ", "  setter at the net  ", **{bound(NET, "max"): 1}))
    assert rule.rule_id == "near_net"
    assert rule.description == "setter at the net"


def test_an_empty_bound_cell_is_no_bound(tmp_path):
    rule = one_rule(tmp_path, ranged("r1", NET, 1.5, None))
    assert rule.bounds[NET] == (1.5, None)
    assert rule.bounds[LATERAL] == (None, None)


# --- refusals ---------------------------------------------------------------


def refusal(tmp_path: Path, bad: Mapping[str, object]) -> str:
    """Write a good row then ``bad`` (file row 3), read it, and return the error message."""
    path = write_rules(tmp_path, [ranged("good", NET, 1, 2), bad])
    with pytest.raises(RuleError) as caught:
        read_rules(path)
    message = str(caught.value)
    assert str(path) in message, message
    return message


def test_an_empty_rule_id_is_refused_naming_the_file_and_row(tmp_path):
    message = refusal(tmp_path, ranged("   ", NET, 1, 2))
    assert re.search(r"row 3: the rule_id is empty$", message), message


def test_a_duplicate_rule_id_is_refused_naming_the_file_its_row_and_the_first_row(tmp_path):
    message = refusal(tmp_path, ranged("good", LATERAL, 1, 2))
    assert message.endswith("row 3 (good): the rule_id repeats row 2's"), message


def test_a_duplicate_names_the_row_it_first_appeared_on_not_the_previous_row(tmp_path):
    path = write_rules(
        tmp_path, [ranged("a", NET, 1, 2), ranged("b", NET, 2, 3), ranged("c", NET, 3, 4), ranged("a", NET, 4, 5)]
    )
    with pytest.raises(RuleError, match=re.escape(f"{path} row 5 (a): the rule_id repeats row 2's")):
        read_rules(path)


def test_a_duplicate_is_found_after_the_id_is_trimmed(tmp_path):
    message = refusal(tmp_path, ranged("  good ", LATERAL, 1, 2))
    assert message.endswith("row 3 (good): the rule_id repeats row 2's"), message


def test_the_first_fault_in_file_order_is_reported(tmp_path):
    # Row 3 repeats row 2's id; row 4 has no bound. The duplicate comes first.
    path = write_rules(tmp_path, [ranged("a", NET, 1, 2), ranged("a", NET, 2, 3), row("z")])
    with pytest.raises(RuleError, match=re.escape(f"{path} row 3 (a): the rule_id repeats row 2's")):
        read_rules(path)


def test_a_duplicate_rule_id_is_refused_when_rules_are_built_by_hand():
    rule = CoachRule("same", "", {NET: (None, 1.0), LATERAL: (None, None)}, normalised((1, 1, 1)))
    with pytest.raises(RuleError, match=r"^rule ids repeated: same$"):
        CoachPrior([rule, rule])


def test_a_rule_with_no_bound_is_refused_because_it_would_fire_on_every_rally(tmp_path):
    message = refusal(tmp_path, row("everything"))
    assert message.endswith("row 3 (everything): no bound on any feature, so it would fire on every rally")


@pytest.mark.parametrize("low, high", [(2, 2), (3, 2)])
@pytest.mark.parametrize("feature", FEATURES)
def test_a_min_not_below_its_max_is_refused(tmp_path, feature, low, high):
    message = refusal(tmp_path, ranged("backwards", feature, low, high))
    assert message.endswith(
        f"row 3 (backwards): {feature}_min {low:g} is not below {feature}_max {high:g}"
    ), message


@pytest.mark.parametrize("end", ["min", "max"])
@pytest.mark.parametrize("feature", FEATURES)
def test_a_non_numeric_bound_is_refused_naming_its_column(tmp_path, feature, end):
    column = bound(feature, end)
    message = refusal(tmp_path, row("wordy", **{column: "three"}))
    assert message.endswith(f"row 3 (wordy): {column} is 'three', not a number"), message


@pytest.mark.parametrize("text", ["nan", "inf", "-inf"])
@pytest.mark.parametrize("end", ["min", "max"])
def test_a_non_finite_bound_is_refused(tmp_path, end, text):
    column = bound(NET, end)
    message = refusal(tmp_path, row("unbounded", **{column: text}))
    assert message.endswith(f"row 3 (unbounded): {column} is {text!r}, not a finite number"), message


@pytest.mark.parametrize("column", WEIGHT_COLUMNS)
@pytest.mark.parametrize("cell", ["-0.1", ""])
def test_a_negative_or_missing_weight_is_refused(tmp_path, column, cell):
    message = refusal(tmp_path, {**ranged("weighed", NET, 1, 2), column: cell})
    assert message.endswith(f"row 3 (weighed): {column} must be a non-negative number"), message


@pytest.mark.parametrize("column", WEIGHT_COLUMNS)
def test_a_non_numeric_weight_is_refused(tmp_path, column):
    message = refusal(tmp_path, {**ranged("weighed", NET, 1, 2), column: "lots"})
    assert message.endswith(f"row 3 (weighed): {column} is 'lots', not a number"), message


@pytest.mark.parametrize("column", WEIGHT_COLUMNS)
@pytest.mark.parametrize("text", ["nan", "inf"])
def test_a_non_finite_weight_is_refused(tmp_path, column, text):
    message = refusal(tmp_path, {**ranged("weighed", NET, 1, 2), column: text})
    assert message.endswith(f"row 3 (weighed): {column} is {text!r}, not a finite number"), message


def test_weights_all_zero_are_refused(tmp_path):
    message = refusal(tmp_path, ranged("nothing", NET, 1, 2, (0, 0, 0)))
    assert message.endswith("row 3 (nothing): the weights are all zero"), message


def test_a_zero_weight_beside_positive_ones_is_accepted(tmp_path):
    rule = one_rule(tmp_path, ranged("r1", NET, 1, 2, (0, 0, 2)))
    assert rule.distribution == normalised((0, 0, 2))


def test_a_refusal_on_the_first_row_names_row_two(tmp_path):
    path = write_rules(tmp_path, [row("first")])
    with pytest.raises(RuleError, match=re.escape(f"{path} row 2 (first): no bound")):
        read_rules(path)


# --- normalisation ------------------------------------------------------------


@pytest.mark.parametrize("scale", [(0.5, 0.1, 0.4), (50, 10, 40), (5, 1, 4)])
def test_weights_in_any_scale_give_the_same_distribution_summing_to_one(tmp_path, scale):
    rule = one_rule(tmp_path, ranged("r1", NET, 2.5, 3.5, scale))
    reference = normalised((5, 1, 4))
    assert set(rule.distribution) == set(DIRECTIONS)
    for direction in DIRECTIONS:
        assert math.isclose(rule.distribution[direction], reference[direction])
    assert math.isclose(sum(rule.distribution.values()), 1.0)


def test_weights_not_summing_to_one_need_no_tolerance(tmp_path):
    rule = one_rule(tmp_path, ranged("r1", NET, 1, 2, (7, 0, 0)))
    assert rule.distribution[DIRECTIONS[0]] == 1.0


# --- firing -------------------------------------------------------------------


@pytest.fixture
def window(tmp_path) -> CoachRule:
    """A rule bounding net_distance to [2.5, 3.5) and nothing else."""
    return one_rule(tmp_path, ranged("window", NET, 2.5, 3.5))


def test_the_min_is_inclusive(window):
    assert window.fires({NET: 2.5})
    assert not window.fires({NET: math.nextafter(2.5, -math.inf)})


def test_the_max_is_exclusive(window):
    assert not window.fires({NET: 3.5})
    assert window.fires({NET: math.nextafter(3.5, -math.inf)})


def test_a_value_inside_fires_and_outside_does_not(window):
    assert window.fires({NET: 3.0})
    assert not window.fires({NET: 10.0})
    assert not window.fires({NET: -1.0})


def test_a_bounded_feature_that_was_not_measured_does_not_fire(window):
    assert not window.fires({NET: None, LATERAL: 4.0})
    assert not window.fires({LATERAL: 4.0})


@pytest.mark.parametrize("value", [None, -100.0, 100.0])
def test_a_feature_the_rule_does_not_bound_is_not_looked_at(window, value):
    assert window.fires({NET: 3.0, LATERAL: value})


def test_a_feature_the_rule_does_not_bound_may_be_absent(window):
    assert window.fires({NET: 3.0})


def test_only_a_min_leaves_the_top_unbounded(tmp_path):
    rule = one_rule(tmp_path, ranged("deep", NET, 4.0, None))
    assert rule.fires({NET: 1e9})
    assert rule.fires({NET: 4.0})
    assert not rule.fires({NET: 3.9})


def test_only_a_max_leaves_the_bottom_unbounded(tmp_path):
    rule = one_rule(tmp_path, ranged("past_net", NET, None, 0.0))
    assert rule.fires({NET: -1e9})
    assert not rule.fires({NET: 0.0})


def test_a_rule_bounding_both_features_needs_both_in_range(tmp_path):
    values = row(
        "both",
        **{bound(NET, "min"): 2, bound(NET, "max"): 4, bound(LATERAL, "min"): 3, bound(LATERAL, "max"): 6},
    )
    rule = one_rule(tmp_path, values)
    assert rule.fires({NET: 3, LATERAL: 4})
    assert not rule.fires({NET: 3, LATERAL: 7})
    assert not rule.fires({NET: 5, LATERAL: 4})
    assert not rule.fires({NET: 3, LATERAL: None})


# --- the prior ------------------------------------------------------------------


@pytest.fixture
def overlapping(tmp_path) -> CoachPrior:
    """Two rules overlapping on net_distance [2, 3), with different weightings."""
    return read_rules(
        write_rules(
            tmp_path,
            [
                ranged("a", NET, 1, 3, (6, 3, 1)),
                ranged("b", NET, 2, 4, (0, 1, 3)),
                ranged("c", LATERAL, 0, 1, (1, 0, 0)),
            ],
        )
    )


def test_the_prior_is_the_mean_of_the_fired_rules_distributions(overlapping):
    result = overlapping.evaluate({NET: 2.5, LATERAL: 5.0})
    assert result.fired == ("a", "b")
    a, b = normalised((6, 3, 1)), normalised((0, 1, 3))
    for direction in DIRECTIONS:
        assert math.isclose(result.distribution[direction], (a[direction] + b[direction]) / 2)
    assert math.isclose(sum(result.distribution.values()), 1.0)


def test_the_mean_is_not_the_mean_of_raw_weights(overlapping):
    # Rule a's raw weights sum to 10 and b's to 4: pooling raw weights would
    # give LEFT 6/14, the mean of distributions gives 0.3.
    result = overlapping.evaluate({NET: 2.5})
    assert math.isclose(result.distribution[DIRECTIONS[0]], (6 / 10 + 0 / 4) / 2)


def test_one_fired_rule_is_its_own_distribution(overlapping):
    result = overlapping.evaluate({NET: 1.5})
    assert result.fired == ("a",)
    assert result.distribution == pytest.approx(normalised((6, 3, 1)))


def test_no_fired_rule_gives_no_prior_rather_than_a_default(overlapping):
    result = overlapping.evaluate({NET: 9.0, LATERAL: 5.0})
    assert result.fired == ()
    assert result.distribution is None


def test_unmeasured_features_give_no_prior(overlapping):
    result = overlapping.evaluate({NET: None, LATERAL: None})
    assert result.fired == ()
    assert result.distribution is None


def test_a_header_only_file_never_gives_a_prior(tmp_path):
    result = read_rules(write_rules(tmp_path, [])).evaluate({NET: 3.0, LATERAL: 4.5})
    assert result.distribution is None


def test_evaluate_refuses_an_unknown_feature_naming_it_and_the_known_ones(overlapping):
    with pytest.raises(RuleError, match=re.escape(f"unknown feature(s) shoulder_angle; the rules know {', '.join(FEATURES)}")):
        overlapping.evaluate({NET: 2.5, "shoulder_angle": 10.0})


NON_FINITE = [math.nan, math.inf, -math.inf]


@pytest.mark.parametrize("value", NON_FINITE, ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("feature", FEATURES)
def test_evaluate_refuses_a_feature_value_that_is_not_finite(overlapping, feature, value):
    # NaN compares False both ways, so unrefused it would fire every rule bounding it.
    with pytest.raises(RuleError, match=re.escape(f"feature(s) {feature} not a finite number; None means not measured")):
        overlapping.evaluate({feature: value})


def test_evaluate_names_every_non_finite_feature(overlapping):
    with pytest.raises(RuleError, match=re.escape(f"feature(s) {', '.join(sorted(FEATURES))} not a finite number")):
        overlapping.evaluate({NET: math.nan, LATERAL: math.inf})


def test_a_non_finite_feature_is_refused_even_when_no_rule_bounds_it(overlapping):
    with pytest.raises(RuleError, match="not a finite number"):
        overlapping.evaluate({NET: 2.5, LATERAL: math.nan})


def test_a_non_finite_feature_is_refused_with_no_rules(tmp_path):
    with pytest.raises(RuleError, match="not a finite number"):
        read_rules(write_rules(tmp_path, [])).evaluate({NET: math.nan})


# --- the CLI ----------------------------------------------------------------------


def run(capsys, argv: Sequence[str]) -> tuple[int, str, str]:
    """Run ``main`` and return its exit code, stdout and stderr."""
    code = main([str(a) for a in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def rules_file(tmp_path) -> Path:
    """Two rules: one on net_distance, one on lateral_position."""
    return write_rules(
        tmp_path,
        [
            {**ranged("attack_line", NET, 2.5, 3.5, (5, 1, 4)), "description": "on the 3 m line"},
            ranged("low_x", LATERAL, None, 3, (2, 1, 1)),
        ],
    )


def test_the_cli_lists_a_valid_file_and_exits_zero(capsys, rules_file):
    code, out, err = run(capsys, [rules_file])
    assert code == 0
    assert err == ""
    lines = out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("attack_line: 2.5 <= net_distance < 3.5 -> ")
    assert lines[0].endswith("on the 3 m line")
    assert "lateral_position" not in lines[0]
    assert lines[1].startswith("low_x: -inf <= lateral_position < 3.0 -> ")
    expected = normalised((5, 1, 4))
    assert ", ".join(f"{d} {expected[d]:.2f}" for d in DIRECTIONS) in lines[0]


def test_the_cli_says_no_rules_for_a_header_only_file(capsys, tmp_path):
    code, out, _ = run(capsys, [write_rules(tmp_path, [])])
    assert code == 0
    assert out == "no rules\n"


def test_the_cli_evaluates_one_rally_and_names_the_fired_rules(capsys, rules_file):
    code, out, _ = run(capsys, [rules_file, "--net-distance", "3.0", "--lateral-position", "1.0"])
    assert code == 0
    a, b = normalised((5, 1, 4)), normalised((2, 1, 1))
    mean = ", ".join(f"{d} {(a[d] + b[d]) / 2:.2f}" for d in DIRECTIONS)
    assert out.splitlines()[-1] == f"fired attack_line, low_x -> {mean}"


def test_the_cli_evaluates_with_only_one_feature_given(capsys, rules_file):
    code, out, _ = run(capsys, [rules_file, "--lateral-position", "1.0"])
    assert code == 0
    b = normalised((2, 1, 1))
    assert out.splitlines()[-1] == "fired low_x -> " + ", ".join(f"{d} {b[d]:.2f}" for d in DIRECTIONS)


def test_the_cli_says_no_rule_fires(capsys, rules_file):
    code, out, _ = run(capsys, [rules_file, "--net-distance", "8.0"])
    assert code == 0
    assert out.splitlines()[-1] == "no rule fires"


@pytest.mark.parametrize("flag, feature", [("--net-distance", NET), ("--lateral-position", LATERAL)])
def test_the_cli_exits_one_on_a_nan_feature(capsys, rules_file, flag, feature):
    code, out, err = run(capsys, [rules_file, flag, "nan"])
    assert code == 1
    assert "fired" not in out
    assert err == f"error: feature(s) {feature} not a finite number; None means not measured\n"


def test_the_cli_does_not_evaluate_without_a_feature(capsys, rules_file):
    _, out, _ = run(capsys, [rules_file])
    assert "fire" not in out


def table_lines(out: str, prior_rules: int) -> list[str]:
    """Return the reach lines: everything after the listing's ``prior_rules`` lines."""
    return out.splitlines()[prior_rules:]


LABEL_ROWS_HEADER = ("clip", "set_direction", NET, LATERAL)
LABEL_ROWS = [
    ("rally_0001", "LEFT", 3.0, 1.0),  # both rules
    ("rally_0002", "MIDDLE", 3.0, 5.0),  # attack_line
    ("rally_0003", "RIGHT", "", 2.0),  # low_x
    ("rally_0004", "RIGHT", 9.0, ""),  # none
]


def test_the_cli_counts_each_rules_reach_on_a_table(capsys, tmp_path, rules_file):
    table = write_table(tmp_path, LABEL_ROWS_HEADER, LABEL_ROWS)
    code, out, _ = run(capsys, [rules_file, "--table", table])
    assert code == 0
    total = len(LABEL_ROWS)
    assert table_lines(out, 2) == [
        f"attack_line: fires on 2 of {total} rows",
        f"low_x: fires on 2 of {total} rows",
        f"any rule: 3 of {total} rows",
    ]


def test_the_reach_shows_no_direction_even_when_the_table_holds_one(capsys, tmp_path, rules_file):
    table = write_table(tmp_path, LABEL_ROWS_HEADER, LABEL_ROWS)
    _, out, _ = run(capsys, [rules_file, "--table", table])
    reach = "\n".join(table_lines(out, 2))
    assert "set_direction" not in out
    for direction in DIRECTIONS:
        assert direction not in reach
        assert direction.lower() not in reach
    for values in LABEL_ROWS:
        assert values[0] not in out


def test_the_reach_on_a_header_only_rules_file_counts_only_any_rule(capsys, tmp_path):
    table = write_table(tmp_path, LABEL_ROWS_HEADER, LABEL_ROWS)
    code, out, _ = run(capsys, [write_rules(tmp_path, []), "--table", table])
    assert code == 0
    assert out.splitlines() == ["no rules", f"any rule: 0 of {len(LABEL_ROWS)} rows"]


def test_a_bad_table_cell_is_refused_naming_the_row_and_column(capsys, tmp_path, rules_file):
    table = write_table(tmp_path, LABEL_ROWS_HEADER, [LABEL_ROWS[0], ("rally_0002", "LEFT", 3.0, "wide")])
    code, _, err = run(capsys, [rules_file, "--table", table])
    assert code == 1
    assert err == f"error: {table} row 3: {LATERAL} is 'wide', not a number\n"


@pytest.mark.parametrize("text", ["nan", "inf", "-inf"])
@pytest.mark.parametrize("feature", FEATURES)
def test_a_non_finite_table_cell_is_refused_naming_the_table_row_feature_and_cell(
    capsys, tmp_path, rules_file, feature, text
):
    cells = {NET: 3.0, LATERAL: 1.0, feature: text}
    table = write_table(tmp_path, LABEL_ROWS_HEADER, [LABEL_ROWS[0], ("rally_0002", "LEFT", cells[NET], cells[LATERAL])])
    code, out, err = run(capsys, [rules_file, "--table", table])
    assert code == 1
    assert "fires on" not in out
    assert err == f"error: {table} row 3: {feature} is {text!r}, not a finite number\n"


def test_a_table_missing_a_feature_column_is_refused_naming_it(capsys, tmp_path, rules_file):
    table = write_table(tmp_path, ("clip", NET), [("rally_0001", 3.0)])
    code, _, err = run(capsys, [rules_file, "--table", table])
    assert code == 1
    assert err == f"error: {table} lacks the column(s) {LATERAL}\n"


def test_a_missing_table_is_refused(capsys, tmp_path, rules_file):
    table = tmp_path / "absent.csv"
    code, _, err = run(capsys, [rules_file, "--table", table])
    assert code == 1
    assert err.startswith(f"error: {table} cannot be read")


BAD_ROWS = {
    "empty id": (ranged("", NET, 1, 2), "the rule_id is empty"),
    "duplicate id": (ranged("good", LATERAL, 1, 2), "row 3 (good): the rule_id repeats row 2's"),
    "no bound": (row("x"), "no bound on any feature, so it would fire on every rally"),
    "min not below max": (ranged("x", NET, 2, 2), "net_distance_min 2 is not below net_distance_max 2"),
    "non-numeric bound": (row("x", **{bound(NET, "min"): "far"}), "net_distance_min is 'far', not a number"),
    "non-finite bound": (row("x", **{bound(NET, "max"): "inf"}), "net_distance_max is 'inf', not a finite number"),
    "negative weight": (ranged("x", NET, 1, 2, (-1, 1, 1)), "left must be a non-negative number"),
    "missing weight": (ranged("x", NET, 1, 2, (1, "", 1)), "middle must be a non-negative number"),
    "non-numeric weight": (ranged("x", NET, 1, 2, (1, 1, "a")), "right is 'a', not a number"),
    "all-zero weights": (ranged("x", NET, 1, 2, (0, 0, 0)), "the weights are all zero"),
}


@pytest.mark.parametrize("case", BAD_ROWS, ids=list(BAD_ROWS))
def test_the_cli_exits_one_with_an_error_line_on_every_refusal(capsys, tmp_path, case):
    bad, reason = BAD_ROWS[case]
    path = write_rules(tmp_path, [ranged("good", NET, 1, 2), bad])
    code, out, err = run(capsys, [path])
    assert code == 1
    assert out == ""
    assert err.startswith(f"error: {path}")
    assert err.rstrip("\n").endswith(reason)


def test_the_cli_exits_one_on_a_missing_column(capsys, tmp_path):
    path = write_rules(tmp_path, [], columns=COLUMNS[:-1])
    code, _, err = run(capsys, [path])
    assert code == 1
    assert err == f"error: {path} lacks the column(s) {COLUMNS[-1]}\n"


def test_the_cli_exits_one_on_a_missing_file(capsys, tmp_path):
    path = tmp_path / "absent.csv"
    code, out, err = run(capsys, [path])
    assert code == 1
    assert out == ""
    assert err.startswith(f"error: {path} cannot be read")


def test_a_bad_argument_is_argparses_exit_two(capsys, rules_file):
    with pytest.raises(SystemExit) as caught:
        main([str(rules_file), "--net-distance", "near"])
    assert caught.value.code == 2
    assert "--net-distance" in capsys.readouterr().err
