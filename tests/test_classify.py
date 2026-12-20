"""
Tests for FR-34, the set direction from the setter's features.

The stage evaluates a class-balanced ridge classifier holding out one match at
a time. Every claim its docstring makes about the model (the weights, the
unpenalised intercept, the fold's median fill and standardisation) is checked
here against ``reference_outputs`` below, an independent implementation built
from the docstring alone: ``statistics`` for the median, mean and population
standard deviation, and Cramer's rule rather than elimination for the system.
Where a test exists to tell the stated model from a plausible wrong one, it
also asks the reference for the wrong one and asserts that it answers
differently, so the case is shown to discriminate rather than assumed to.

Most model tests use two matches: ``TRAIN``, holding the case under study, and
``PROBE``, whose rows are predicted by a model fitted on ``TRAIN`` alone. The
probe match holds all three directions so the other fold can be fitted too.

No video, no model, no network, no other stage (NFR-R8). The config is a stub
with no defaults; only the CLI and shipped-file tests load the real one.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import re
import statistics
from pathlib import Path
from typing import Optional, Sequence

import pytest

from src.classify import cli
from src.classify.classifier import (
    CONFIG_KEY_COACH_WEIGHT,
    CONFIG_KEY_LOGISTIC_PENALTY,
    CONFIG_KEY_MAX_ITERATIONS,
    CONFIG_KEY_PENALTY,
    CONFIG_KEY_TOLERANCE,
    DIRECTIONS,
    FEATURE_SETS,
    ESTIMATORS,
    ClassifyError,
    DirectionClassifier,
    FeatureRow,
    most_likely,
    score,
)
from src.courtmodel.model import CourtModel
from tools import export_reviewed

LEFT, MIDDLE, RIGHT = DIRECTIONS
REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_TABLE = REPO_ROOT / "corpus" / "reviewed_features.csv"
CLIPS_TABLE = REPO_ROOT / "corpus" / "clips.csv"
README = REPO_ROOT / "src" / "classify" / "README.md"
STUDY_RESULTS = REPO_ROOT / "pose-results" / "net-shoulders-90" / "results"

# The penalty these tests use where the value does not matter. Chosen for the
# tests, not read from the shipped file; test_config.py pins that one.
PENALTY = 10.0

# The logistic estimator's keys as these tests set them where the value does
# not matter. Chosen for the tests, not read from the shipped file (which
# test_config.py pins): a penalty of 1, a tolerance tight enough that the fit
# matches the reference to far better than REFERENCE_TOLERANCE below, and a
# step limit generous for Newton's method on a handful of rows.
LOGISTIC_PENALTY = 1.0
MAX_ITERATIONS = 100
TOLERANCE = 1e-10
# PyYAML reads an exponent without a decimal point ("1e-10") as a string.
TOLERANCE_YAML = "1.0e-10"
COACH_WEIGHT = 0.3


def stub_values(**overrides: object) -> dict[str, object]:
    """Every key the stage reads, at the test values above, with overrides by key."""
    values: dict[str, object] = {
        CONFIG_KEY_PENALTY: PENALTY,
        CONFIG_KEY_LOGISTIC_PENALTY: LOGISTIC_PENALTY,
        CONFIG_KEY_MAX_ITERATIONS: MAX_ITERATIONS,
        CONFIG_KEY_TOLERANCE: TOLERANCE,
        CONFIG_KEY_COACH_WEIGHT: COACH_WEIGHT,
    }
    values.update(overrides)
    return values

# The match names sort PROBE first, so a fold error names holding out PROBE.
PROBE = "m1-probe"
TRAIN = "m2-train"

# The evaluation set's size and class counts, from the developer's decision of
# 2026-12-19 recorded in the module docstring and the README ("the 90 reviewed
# sets"), and the study's own counts of LEFT, MIDDLE and RIGHT sets.
SHIPPED_ROWS = 90
SHIPPED_COUNTS = {LEFT: 21, MIDDLE: 39, RIGHT: 30}


class StubConfig:
    """A config object with no loader behind it and no defaults."""

    def __init__(self, values: dict[str, object]) -> None:
        self._values = dict(values)

    def get(self, key: str) -> object:
        if key not in self._values:
            raise KeyError(f"{key} is not set")
        return self._values[key]


def classifier(penalty: object = PENALTY) -> DirectionClassifier:
    """Return a stage built on a stub holding every key, the ridge penalty as given."""
    return DirectionClassifier(StubConfig(stub_values(**{CONFIG_KEY_PENALTY: penalty})))


def row(
    clip: str,
    match: str,
    direction: str,
    distance: Optional[float] = None,
    angle: Optional[float] = None,
    lateral: Optional[float] = None,
) -> FeatureRow:
    """Return one feature row."""
    return FeatureRow(clip, match, direction, distance, angle, lateral)


def train_rows(
    directions: Sequence[str],
    distances: Optional[Sequence[Optional[float]]] = None,
    angles: Optional[Sequence[Optional[float]]] = None,
) -> list[FeatureRow]:
    """Return the training match's rows."""
    n = len(directions)
    distances = distances if distances is not None else [None] * n
    angles = angles if angles is not None else [None] * n
    return [
        row(f"{TRAIN}/t{i}", TRAIN, d, x, a)
        for i, (d, x, a) in enumerate(zip(directions, distances, angles))
    ]


def probe_rows(
    distances: Optional[Sequence[Optional[float]]] = None,
    angles: Optional[Sequence[Optional[float]]] = None,
    directions: Sequence[str] = DIRECTIONS,
) -> list[FeatureRow]:
    """Return the probe match's rows, one per direction unless told otherwise."""
    n = len(directions)
    distances = distances if distances is not None else [None] * n
    angles = angles if angles is not None else [None] * n
    return [
        row(f"{PROBE}/p{i}", PROBE, d, x, a)
        for i, (d, x, a) in enumerate(zip(directions, distances, angles))
    ]


def probe_predictions(
    train: Sequence[FeatureRow],
    probe: Sequence[FeatureRow],
    feature_set: str,
    penalty: float = PENALTY,
) -> list[str]:
    """Evaluate both matches and return the probe rows' predictions in order."""
    evaluation = classifier(penalty).evaluate(list(train) + list(probe), feature_set)
    return [evaluation.predictions[r.clip_id] for r in probe]


# ----------------------------------------------------------------------------
# The reference: the docstring's model, written independently of the stage.
# ----------------------------------------------------------------------------


def doubled(angle: Optional[float]) -> list[Optional[float]]:
    """The doubled angle's cosine and sine, as the docstring describes them."""
    if angle is None:
        return [None, None]
    return [math.cos(math.radians(2 * angle)), math.sin(math.radians(2 * angle))]


def determinant(matrix: list[list[float]]) -> float:
    """Laplace expansion; the systems here are at most 4x4."""
    if len(matrix) == 1:
        return matrix[0][0]
    return sum(
        (-1) ** j * matrix[0][j] * determinant([r[:j] + r[j + 1 :] for r in matrix[1:]])
        for j in range(len(matrix))
    )


def reference_outputs(
    train: Sequence[Sequence[Optional[float]]],
    labels: Sequence[str],
    test: Sequence[Sequence[Optional[float]]],
    penalty: float,
    balanced: bool = True,
    penalise_intercept: bool = False,
    fill_from_test: bool = False,
    standardise_with_test: bool = False,
) -> list[list[float]]:
    """Return each test row's three class outputs under the docstring's model.

    The four flags switch on the plausible wrong models the tests rule out:
    unweighted rows, a penalised intercept, and the held-out rows leaking into
    the median fill or the standardisation.
    """
    fill_source = list(train) + list(test) if fill_from_test else list(train)
    fills = []
    for column in zip(*fill_source):
        present = [v for v in column if v is not None]
        fills.append(statistics.median(present) if present else 0.0)

    def filled(values: Sequence[Optional[float]]) -> list[float]:
        return [f if v is None else v for v, f in zip(values, fills)]

    train_filled = [filled(r) for r in train]
    test_filled = [filled(r) for r in test]
    basis = train_filled + test_filled if standardise_with_test else train_filled
    means = [statistics.fmean(c) for c in zip(*basis)]
    scales = [statistics.pstdev(c) or 1.0 for c in zip(*basis)]

    def design(values: Sequence[float]) -> list[float]:
        return [1.0] + [(v - m) / s for v, m, s in zip(values, means, scales)]

    a = [design(r) for r in train_filled]
    n = len(labels)
    weights = [n / (len(DIRECTIONS) * labels.count(label)) if balanced else 1.0 for label in labels]
    size = len(a[0])
    normal = [
        [
            sum(w * r[i] * r[j] for w, r in zip(weights, a))
            + (penalty if i == j and (i > 0 or penalise_intercept) else 0.0)
            for j in range(size)
        ]
        for i in range(size)
    ]
    whole = determinant(normal)
    coefficients = []
    for direction in DIRECTIONS:
        right = [
            sum(w * r[i] for w, r, label in zip(weights, a, labels) if label == direction)
            for i in range(size)
        ]
        coefficients.append(
            [
                determinant(
                    [[right[i] if j == c else normal[i][j] for j in range(size)] for i in range(size)]
                )
                / whole
                for c in range(size)
            ]
        )
    outputs = []
    for values in test_filled:
        x = design(values)
        outputs.append([sum(xi * bi for xi, bi in zip(x, b)) for b in coefficients])
    return outputs


def argmax(outputs: Sequence[float]) -> str:
    """The largest output's direction, ties to the first."""
    return DIRECTIONS[max(range(len(DIRECTIONS)), key=lambda c: (outputs[c], -c))]


def reference_labels(*args, **kwargs) -> list[str]:
    """The reference's predicted direction for each test row."""
    return [argmax(o) for o in reference_outputs(*args, **kwargs)]


def lead(outputs: Sequence[float]) -> float:
    """How far the largest output is ahead of the next."""
    ordered = sorted(outputs)
    return ordered[-1] - ordered[-2]


# ----------------------------------------------------------------------------
# 1. Construction
# ----------------------------------------------------------------------------


def test_the_penalty_is_read_when_the_stage_is_built():
    with pytest.raises(ClassifyError, match=re.escape(f"{CONFIG_KEY_PENALTY} is not available")):
        DirectionClassifier(StubConfig({}))


def test_the_missing_penalty_message_carries_the_config_error():
    with pytest.raises(ClassifyError, match="is not set"):
        DirectionClassifier(StubConfig({}))


def test_a_boolean_penalty_is_refused():
    with pytest.raises(ClassifyError, match=re.escape(f"{CONFIG_KEY_PENALTY} must be a number, got True")):
        classifier(True)


@pytest.mark.parametrize("value", ["10", None, [10]])
def test_a_penalty_that_is_not_a_number_is_refused(value: object):
    with pytest.raises(ClassifyError, match=re.escape(f"{CONFIG_KEY_PENALTY} must be a number, got {value!r}")):
        classifier(value)


@pytest.mark.parametrize("value", [-1, -0.5, math.nan, math.inf, -math.inf])
def test_a_negative_or_non_finite_penalty_is_refused(value: float):
    with pytest.raises(
        ClassifyError,
        match=re.escape(f"{CONFIG_KEY_PENALTY} must be a finite number of at least 0, got {value!r}"),
    ):
        classifier(value)


@pytest.mark.parametrize("value", [0, 0.0, 10, 2.5])
def test_a_penalty_of_zero_or_more_is_accepted(value: float):
    assert isinstance(classifier(value), DirectionClassifier)


def test_an_integer_penalty_evaluates_as_its_float():
    train = train_rows([LEFT, MIDDLE, MIDDLE, MIDDLE, MIDDLE, RIGHT], distances=[0, 1, 2, 3, 4, 5])
    probe = probe_rows(distances=[1.0, 2.5, 4.0])
    assert probe_predictions(train, probe, "distance", 10) == probe_predictions(
        train, probe, "distance", 10.0
    )


# ----------------------------------------------------------------------------
# 2. Wiring and rows that cannot be evaluated raise, naming why
# ----------------------------------------------------------------------------


def test_an_unknown_feature_set_names_the_known_ones():
    rows = train_rows(DIRECTIONS) + probe_rows()
    with pytest.raises(ClassifyError, match=re.escape(f"unknown feature set 'pose'; known: {', '.join(FEATURE_SETS)}")):
        classifier().evaluate(rows, "pose")


@pytest.mark.parametrize("bad", ["left", "CENTRE", ""])
def test_a_direction_outside_the_three_names_the_clip(bad: str):
    rows = train_rows(DIRECTIONS) + probe_rows()
    rows[1] = row("m2-train/odd", TRAIN, bad)
    with pytest.raises(
        ClassifyError,
        match=re.escape(f"m2-train/odd has direction {bad!r}, not one of {', '.join(DIRECTIONS)}"),
    ):
        classifier().evaluate(rows, "majority")


def test_one_match_cannot_be_held_out():
    with pytest.raises(ClassifyError, match=re.escape("rows from 1 match(es); holding one out needs at least two")):
        classifier().evaluate(train_rows(DIRECTIONS * 2), "majority")


def test_no_rows_cannot_be_held_out():
    with pytest.raises(ClassifyError, match=re.escape("rows from 0 match(es)")):
        classifier().evaluate([], "majority")


def test_a_training_fold_missing_a_direction_is_refused_naming_it():
    rows = train_rows([LEFT, MIDDLE, LEFT]) + probe_rows()
    with pytest.raises(ClassifyError, match=re.escape(f"holding out {PROBE} leaves no RIGHT to train on")):
        classifier().evaluate(rows, "majority")


def test_a_training_fold_missing_two_directions_names_both():
    rows = train_rows([MIDDLE, MIDDLE]) + probe_rows()
    with pytest.raises(ClassifyError, match=re.escape(f"holding out {PROBE} leaves no LEFT, RIGHT to train on")):
        classifier().evaluate(rows, "majority")


def test_the_fold_check_holds_for_the_majority_model_too():
    """The study refuses such a fold whatever the model; so does the stage."""
    rows = train_rows([LEFT, LEFT]) + probe_rows()
    with pytest.raises(ClassifyError, match="leaves no MIDDLE, RIGHT to train on"):
        classifier().evaluate(rows, "majority")


def test_no_penalty_and_a_constant_input_is_a_singular_system():
    train = train_rows(DIRECTIONS, distances=[2.0, 2.0, 2.0])
    probe = probe_rows(distances=[1.0, 2.0, 3.0])
    with pytest.raises(ClassifyError, match="the linear system is singular; no penalty and a constant input"):
        probe_predictions(train, probe, "distance", penalty=0)


def test_no_penalty_and_varying_inputs_evaluates():
    train = train_rows(DIRECTIONS, distances=[0.0, 1.0, 2.0])
    probe = probe_rows(distances=[0.2, 1.7, 2.0])
    expected = reference_labels([[0.0], [1.0], [2.0]], list(DIRECTIONS), [[0.2], [1.7], [2.0]], 0.0)
    assert expected == [LEFT, RIGHT, RIGHT]
    assert probe_predictions(train, probe, "distance", penalty=0) == expected


# ----------------------------------------------------------------------------
# 3. The ordinary case, smallest first
# ----------------------------------------------------------------------------


def test_one_input_separating_three_directions_is_learnt():
    train = train_rows(DIRECTIONS, distances=[-1.0, 0.0, 1.0])
    probe = probe_rows(distances=[-0.8, 0.0001, 0.9], directions=[RIGHT, LEFT, MIDDLE])
    # 0.0001, not 0: at exactly the centre all three outputs tie (below).
    assert probe_predictions(train, probe, "distance") == [LEFT, RIGHT, RIGHT]


def test_every_row_gets_exactly_one_prediction():
    rows = train_rows([LEFT, MIDDLE, RIGHT, MIDDLE], distances=[0, 1, 2, 1]) + probe_rows(
        distances=[0.5, 1.5, 2.5]
    )
    evaluation = classifier().evaluate(rows, "distance")
    assert set(evaluation.predictions) == {r.clip_id for r in rows}
    assert set(evaluation.predictions.values()) <= set(DIRECTIONS)


def test_the_evaluation_names_its_feature_set():
    rows = train_rows(DIRECTIONS) + probe_rows()
    assert classifier().evaluate(rows, "majority").feature_set == "majority"


def test_the_predictions_match_the_reference_on_a_two_input_case():
    angles = [0, -15, -45, 0, -15, 0]
    labels = [LEFT, MIDDLE, RIGHT, LEFT, RIGHT, LEFT]
    probe_angles = [-75, 30, 60]
    expected = reference_labels(
        [doubled(a) for a in angles], labels, [doubled(a) for a in probe_angles], PENALTY
    )
    train = train_rows(labels, angles=angles)
    assert probe_predictions(train, probe_rows(angles=probe_angles), "orientation") == expected


# ----------------------------------------------------------------------------
# 4. The claims in the docstrings: the model
# ----------------------------------------------------------------------------

# LEFT and RIGHT once each, MIDDLE four times, along one input: the balanced
# weights are 6/(3*1) = 2 for LEFT and RIGHT and 6/(3*4) = 0.5 for MIDDLE.
IMBALANCED_DIRECTIONS = [LEFT, MIDDLE, MIDDLE, MIDDLE, MIDDLE, RIGHT]
IMBALANCED_DISTANCES = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_minority_directions_are_weighted_up():
    """At distance 1, a step from the lone LEFT, unweighted rows say MIDDLE.

    With each class's rows weighing the training count over three times the
    class count, LEFT and MIDDLE count equally in total, and the point next to
    LEFT is LEFT's (the reference gives LEFT 0.64 against MIDDLE's 0.33).
    """
    train_inputs = [[x] for x in IMBALANCED_DISTANCES]
    probe_inputs = [[1.0]]
    assert reference_labels(train_inputs, IMBALANCED_DIRECTIONS, probe_inputs, PENALTY) == [LEFT]
    assert reference_labels(
        train_inputs, IMBALANCED_DIRECTIONS, probe_inputs, PENALTY, balanced=False
    ) == [MIDDLE]
    train = train_rows(IMBALANCED_DIRECTIONS, distances=IMBALANCED_DISTANCES)
    assert probe_predictions(train, probe_rows(distances=[1.0, 1.0, 1.0]), "distance") == [LEFT] * 3


def test_balanced_weights_with_a_constant_input_tie_every_direction():
    """By hand: the input carries nothing, so each class's output is its
    weighted share, n/3 over n for every class whatever the counts. The tie
    goes to LEFT. Unweighted, RIGHT (four of six) would win."""
    train = train_rows([LEFT, MIDDLE, RIGHT, RIGHT, RIGHT, RIGHT], distances=[1.0] * 6)
    probe = probe_rows(distances=[0.0, 1.0, 2.0])
    assert probe_predictions(train, probe, "distance") == [LEFT] * 3


# LEFT four times, MIDDLE and RIGHT once, along one input.
INTERCEPT_DIRECTIONS = [LEFT, LEFT, LEFT, LEFT, MIDDLE, RIGHT]
INTERCEPT_DISTANCES = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_the_intercept_is_not_penalised():
    """At distance 3 the stated model says LEFT (0.378 against 0.322 and 0.300);
    shrinking the intercept along with the slope would say RIGHT."""
    train_inputs = [[x] for x in INTERCEPT_DISTANCES]
    assert reference_labels(train_inputs, INTERCEPT_DIRECTIONS, [[3.0]], PENALTY) == [LEFT]
    assert reference_labels(
        train_inputs, INTERCEPT_DIRECTIONS, [[3.0]], PENALTY, penalise_intercept=True
    ) == [RIGHT]
    train = train_rows(INTERCEPT_DIRECTIONS, distances=INTERCEPT_DISTANCES)
    assert probe_predictions(train, probe_rows(distances=[3.0, 3.0, 3.0]), "distance") == [LEFT] * 3


# Six training sets on the doubled angle, and a probe at -75 degrees whose
# answer turns on the penalty: LEFT at 0 (output 2.37), RIGHT at 10 (0.77).
PENALTY_DIRECTIONS = [LEFT, MIDDLE, RIGHT, LEFT, RIGHT, LEFT]
PENALTY_ANGLES = [0.0, -15.0, -45.0, 0.0, -15.0, 0.0]
PENALTY_PROBE_ANGLE = -75.0


def test_the_penalty_changes_the_answer_as_the_reference_says():
    train_inputs = [doubled(a) for a in PENALTY_ANGLES]
    probe_inputs = [doubled(PENALTY_PROBE_ANGLE)]
    unpenalised = reference_outputs(train_inputs, PENALTY_DIRECTIONS, probe_inputs, 0.0)[0]
    penalised = reference_outputs(train_inputs, PENALTY_DIRECTIONS, probe_inputs, PENALTY)[0]
    assert argmax(unpenalised) != argmax(penalised)
    train = train_rows(PENALTY_DIRECTIONS, angles=PENALTY_ANGLES)
    # The other probe rows keep the probe fold solvable without a penalty.
    probe = probe_rows(angles=[PENALTY_PROBE_ANGLE, 30.0, 60.0])
    assert probe_predictions(train, probe, "orientation", 0)[0] == argmax(unpenalised)
    assert probe_predictions(train, probe, "orientation", PENALTY)[0] == argmax(penalised)


def test_with_one_input_the_penalty_never_changes_a_label():
    """A fact derived from the model, not stated by it: with balanced weights
    every class's output is a third plus its slope times the same offset, and
    the penalty scales every slope by the same factor. So with one input only
    a two-input case can show the penalty (above)."""
    train = train_rows(IMBALANCED_DIRECTIONS, distances=IMBALANCED_DISTANCES)
    probe = probe_rows(distances=[-1.0, 1.0, 4.2])
    answers = {tuple(probe_predictions(train, probe, "distance", p)) for p in (0.0, 1.0, 10.0, 1000.0)}
    assert len(answers) == 1


def test_a_missing_held_out_input_takes_the_training_folds_median():
    """Training distances 0, 1, 2 and 100: median 1.5, mean 25.75. A missing
    probe distance predicts as 1.5 would, and not as the mean would."""
    directions = [LEFT, MIDDLE, RIGHT, RIGHT]
    distances = [0.0, 1.0, 2.0, 100.0]
    train_inputs = [[x] for x in distances]
    at_median = reference_labels(train_inputs, directions, [[1.5]], PENALTY)
    at_mean = reference_labels(train_inputs, directions, [[25.75]], PENALTY)
    assert at_median != at_mean
    train = train_rows(directions, distances=distances)
    missing = probe_predictions(train, probe_rows(distances=[None, None, None]), "distance")
    median = probe_predictions(train, probe_rows(distances=[1.5, 1.5, 1.5]), "distance")
    assert missing == median == at_median * 3


def test_a_missing_training_input_counts_as_the_folds_median():
    """A training row with no distance fits as if it held the median of the
    others: adding a value equal to the median leaves the median where it is."""
    directions = [LEFT, MIDDLE, RIGHT, RIGHT, MIDDLE]
    present = [0.0, 1.0, 2.0, 7.0]
    median = statistics.median(present)
    probe = probe_rows(distances=[0.2, 1.3, 3.0])
    with_gap = probe_predictions(train_rows(directions, distances=present + [None]), probe, "distance")
    filled = probe_predictions(train_rows(directions, distances=present + [median]), probe, "distance")
    assert with_gap == filled
    expected = reference_labels(
        [[x] for x in present + [None]], directions, [[x] for x in (0.2, 1.3, 3.0)], PENALTY
    )
    assert with_gap == expected


def test_a_fold_with_no_value_for_an_input_still_evaluates_and_ignores_it():
    """The fold fills an all-missing input with 0, a constant, which is centred
    only and earns no weight: the answers are the ones without that input,
    whatever the held-out rows hold for it."""
    angles = PENALTY_ANGLES
    train = train_rows(PENALTY_DIRECTIONS, angles=angles)  # no distance at all
    probe_angles = [PENALTY_PROBE_ANGLE, 30.0, 60.0]
    without = probe_predictions(train, probe_rows(angles=probe_angles), "orientation")
    for probe_distances in ([None, None, None], [0.0, 5.0, -5.0], [100.0, -100.0, 3.0]):
        probe = probe_rows(distances=probe_distances, angles=probe_angles)
        assert probe_predictions(train, probe, "both") == without


def test_an_input_constant_over_the_fold_is_centred_and_carries_no_weight():
    train = train_rows(PENALTY_DIRECTIONS, distances=[4.0] * 6, angles=PENALTY_ANGLES)
    probe_angles = [PENALTY_PROBE_ANGLE, 30.0, 60.0]
    without = probe_predictions(train, probe_rows(angles=probe_angles), "orientation")
    probe = probe_rows(distances=[4.0, -50.0, 50.0], angles=probe_angles)
    assert probe_predictions(train, probe, "both") == without


def test_inputs_are_standardised_on_the_fold_not_taken_raw():
    """Multiplying one input by 1000 changes nothing when it is scaled by its
    standard deviation; taken raw, the penalty would swamp it differently."""
    distances = [1.0, 2.0, 2.5, 3.0, 4.0, 5.0]
    probe_d = [2.0, 3.6, 4.4]
    probe_a = [PENALTY_PROBE_ANGLE, 30.0, 60.0]
    base = probe_predictions(
        train_rows(PENALTY_DIRECTIONS, distances=distances, angles=PENALTY_ANGLES),
        probe_rows(distances=probe_d, angles=probe_a),
        "both",
    )
    scaled = probe_predictions(
        train_rows(PENALTY_DIRECTIONS, distances=[1000 * d for d in distances], angles=PENALTY_ANGLES),
        probe_rows(distances=[1000 * d for d in probe_d], angles=probe_a),
        "both",
    )
    assert base == scaled
    expected = reference_labels(
        [[d] + doubled(a) for d, a in zip(distances, PENALTY_ANGLES)],
        PENALTY_DIRECTIONS,
        [[d] + doubled(a) for d, a in zip(probe_d, probe_a)],
        PENALTY,
    )
    assert base == expected


# The held-out case: a missing training distance and an input that matters, so
# held-out rows leaking into the fill or the standardisation would move P1.
LEAK_DIRECTIONS = [LEFT, MIDDLE, RIGHT, RIGHT, LEFT, MIDDLE]
LEAK_ANGLES = [-45.0, -45.0, 75.0, 75.0, -75.0, 15.0]
LEAK_DISTANCES: list[Optional[float]] = [4.0, 0.0, 2.0, 2.0, 4.0, None]
LEAK_P1 = (5.0, 0.0)
LEAK_NEAR = [(1.0, 30.0), (2.0, 60.0)]
LEAK_FAR = [(90.0, 30.0), (95.0, 60.0)]


def leak_inputs(cases: Sequence[tuple[float, float]]) -> list[list[Optional[float]]]:
    return [[d] + doubled(a) for d, a in cases]


def test_the_leak_case_discriminates():
    """Checks the case below can fail: held-out rows entering either the fill
    or the standardisation turn P1 from LEFT to MIDDLE when the other held-out
    rows move far away."""
    train = [[d] + doubled(a) for d, a in zip(LEAK_DISTANCES, LEAK_ANGLES)]
    for leak in ({"fill_from_test": True}, {"standardise_with_test": True}):
        near = reference_labels(train, LEAK_DIRECTIONS, leak_inputs([LEAK_P1] + LEAK_NEAR), PENALTY, **leak)
        far = reference_labels(train, LEAK_DIRECTIONS, leak_inputs([LEAK_P1] + LEAK_FAR), PENALTY, **leak)
        assert near[0] != far[0]
    honest = reference_labels(train, LEAK_DIRECTIONS, leak_inputs([LEAK_P1]), PENALTY)
    assert honest == [LEFT]


def test_other_held_out_inputs_do_not_move_a_held_out_prediction():
    train = train_rows(LEAK_DIRECTIONS, distances=LEAK_DISTANCES, angles=LEAK_ANGLES)
    answers = []
    for others in (LEAK_NEAR, LEAK_FAR):
        cases = [LEAK_P1] + others
        probe = probe_rows(distances=[d for d, _ in cases], angles=[a for _, a in cases])
        answers.append(probe_predictions(train, probe, "both")[0])
    assert answers == [LEFT, LEFT]


def test_held_out_labels_change_no_held_out_prediction():
    train = train_rows(LEAK_DIRECTIONS, distances=LEAK_DISTANCES, angles=LEAK_ANGLES)
    cases = [LEAK_P1] + LEAK_NEAR
    distances = [d for d, _ in cases]
    angles = [a for _, a in cases]
    answers = {
        tuple(probe_predictions(train, probe_rows(distances, angles, directions=order), "both"))
        for order in ([LEFT, MIDDLE, RIGHT], [RIGHT, LEFT, MIDDLE], [MIDDLE, RIGHT, LEFT], [RIGHT, MIDDLE, LEFT])
    }
    assert len(answers) == 1


def test_held_out_labels_do_not_reach_the_majority_model():
    train = train_rows([MIDDLE, MIDDLE, LEFT, RIGHT])
    for order in ([LEFT, MIDDLE, RIGHT], [RIGHT, RIGHT, RIGHT, RIGHT, LEFT, MIDDLE]):
        probe = probe_rows(directions=order)
        assert set(probe_predictions(train, probe, "majority")) == {MIDDLE}


def test_each_match_is_predicted_from_the_others():
    """Three matches: the third's rows decide what the first is predicted as,
    and are themselves predicted without their own labels."""
    a = [row(f"a/{i}", "a", d, x) for i, (d, x) in enumerate(zip(DIRECTIONS, [0.0, 1.0, 2.0]))]
    b = [row(f"b/{i}", "b", d, x) for i, (d, x) in enumerate(zip(DIRECTIONS, [0.0, 1.0, 2.0]))]
    # c puts each direction at the opposite end from a and b.
    c = [row(f"c/{i}", "c", d, x) for i, (d, x) in enumerate(zip(DIRECTIONS, [20.0, 10.0, 0.0]))]
    evaluation = classifier().evaluate(a + b + c, "distance")
    # c, held out, is predicted from a and b, where small is LEFT.
    assert evaluation.predictions["c/2"] == LEFT
    assert evaluation.by_match["c"].correct == 0


# ----------------------------------------------------------------------------
# The majority model and the argmax's tie order
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "training, expected",
    [
        ([MIDDLE, MIDDLE, LEFT, RIGHT], MIDDLE),
        ([RIGHT, RIGHT, LEFT, MIDDLE], RIGHT),
        ([LEFT, MIDDLE, RIGHT], LEFT),
        ([LEFT, LEFT, RIGHT, RIGHT, MIDDLE], LEFT),
        ([MIDDLE, MIDDLE, RIGHT, RIGHT, LEFT], MIDDLE),
    ],
    ids=["middle-most", "right-most", "three-way-tie", "left-right-tie", "middle-right-tie"],
)
def test_the_majority_model_predicts_the_folds_most_common_direction(training, expected):
    """Counted unweighted, ties to the first of LEFT, MIDDLE, RIGHT."""
    assert probe_predictions(train_rows(training), probe_rows(), "majority") == [expected] * 3


def test_the_majority_model_ignores_the_inputs():
    train = train_rows([MIDDLE, MIDDLE, LEFT, RIGHT], distances=[0.0, 0.0, 5.0, 9.0], angles=[0, 0, 45, 45])
    probe = probe_rows(distances=[5.0, 9.0, None], angles=[45, -45, None])
    assert probe_predictions(train, probe, "majority") == [MIDDLE] * 3


def test_equal_outputs_go_to_the_first_direction():
    """By hand: one of each direction at -1, 0 and 1. The input's weighted
    mean is zero, so every intercept is a third, and at 0 the input adds
    nothing: three outputs of exactly a third, and LEFT is first."""
    train = train_rows(DIRECTIONS, distances=[-1.0, 0.0, 1.0])
    probe = probe_rows(distances=[0.0, 0.0, 0.0])
    assert probe_predictions(train, probe, "distance") == [LEFT] * 3


# ----------------------------------------------------------------------------
# The inputs
# ----------------------------------------------------------------------------


def test_the_feature_sets_are_the_studys_four_both_missing_and_the_two_position_sets():
    assert set(FEATURE_SETS) == {
        "majority", "distance", "orientation", "both", "both_missing",
        "position", "position_orientation",
    }
    assert FEATURE_SETS["majority"] == ()
    assert FEATURE_SETS["both"] == FEATURE_SETS["distance"] + FEATURE_SETS["orientation"]
    assert FEATURE_SETS["both_missing"] == FEATURE_SETS["both"] + ("angle_missing",)


def test_position_is_the_net_distance_and_the_lateral_position():
    """The flight-90 study's court-only model, as the docstring names it."""
    assert FEATURE_SETS["position"] == FEATURE_SETS["distance"] + ("lateral_position",)


def test_position_orientation_is_position_and_the_angle():
    assert FEATURE_SETS["position_orientation"] == (
        FEATURE_SETS["position"] + FEATURE_SETS["orientation"]
    )


def test_only_the_position_sets_read_the_lateral_position():
    readers = {name for name, inputs in FEATURE_SETS.items() if "lateral_position" in inputs}
    assert readers == {"position", "position_orientation"}


def test_a_row_s_lateral_position_is_missing_unless_given():
    assert FeatureRow("c", "m", LEFT, 1.0, 2.0).lateral_position is None
    assert FeatureRow("c", "m", LEFT, 1.0, 2.0).inputs(("lateral_position",)) == [None]


def test_the_lateral_position_input_is_the_value_as_given():
    assert row("c", "m", LEFT, 1.0, None, 3.25).inputs(("lateral_position", "net_distance")) == [
        3.25, 1.0,
    ]


def test_a_missing_lateral_position_does_not_set_angle_missing():
    assert row("c", "m", LEFT, 1.0, 10.0, None).inputs(("angle_missing",)) == [0.0]


def test_the_position_set_learns_from_the_lateral_position():
    """The net distance is the same everywhere, so only the lateral position
    can tell the directions apart; it does, as the reference says."""
    laterals = [1.0, 4.5, 8.0, 1.5, 4.0, 7.5]
    directions = [LEFT, MIDDLE, RIGHT, LEFT, MIDDLE, RIGHT]
    train = [
        row(f"{TRAIN}/t{i}", TRAIN, d, 1.0, None, x)
        for i, (d, x) in enumerate(zip(directions, laterals))
    ]
    probe_laterals = [1.2, 4.6, 7.9]
    probe = [
        row(f"{PROBE}/p{i}", PROBE, d, 1.0, None, x)
        for i, (d, x) in enumerate(zip(DIRECTIONS, probe_laterals))
    ]
    expected = reference_labels(
        [[1.0, x] for x in laterals], directions, [[1.0, x] for x in probe_laterals], PENALTY
    )
    # A linear model on one varying input cannot put MIDDLE between the two
    # (as with the distance above); the ends are what the input decides.
    assert (expected[0], expected[-1]) == (LEFT, RIGHT)
    assert probe_predictions(train, probe, "position") == expected
    assert set(probe_predictions(train, probe, "distance")) == {LEFT}, (
        "without the lateral position every output ties"
    )


def test_a_missing_lateral_position_takes_the_training_folds_median():
    laterals = [1.0, 4.5, 8.0, 1.5, 4.0, 7.5]
    directions = [LEFT, MIDDLE, RIGHT, LEFT, MIDDLE, RIGHT]
    train = [
        row(f"{TRAIN}/t{i}", TRAIN, d, 1.0, None, x)
        for i, (d, x) in enumerate(zip(directions, laterals))
    ]
    median = statistics.median(laterals)

    def probe_at(x: Optional[float]) -> list[FeatureRow]:
        return [row(f"{PROBE}/p{i}", PROBE, d, 1.0, None, x) for i, d in enumerate(DIRECTIONS)]

    assert probe_predictions(train, probe_at(None), "position") == probe_predictions(
        train, probe_at(median), "position"
    )


@pytest.mark.parametrize("angle, reverse", [(90.0, -90.0), (30.0, -150.0), (-60.0, 120.0), (0.0, 180.0)])
def test_a_line_and_its_reverse_are_the_same_input(angle: float, reverse: float):
    names = FEATURE_SETS["orientation"]
    first = row("c", "m", LEFT, angle=angle).inputs(names)
    second = row("c", "m", LEFT, angle=reverse).inputs(names)
    assert first == pytest.approx(second, abs=1e-12)


@pytest.mark.parametrize("angle, other", [(45.0, -45.0), (0.0, 90.0), (30.0, 60.0)])
def test_different_lines_are_different_inputs(angle: float, other: float):
    names = FEATURE_SETS["orientation"]
    first = row("c", "m", LEFT, angle=angle).inputs(names)
    second = row("c", "m", LEFT, angle=other).inputs(names)
    assert first != pytest.approx(second, abs=1e-6)


def test_the_orientation_inputs_are_the_doubled_angles_cosine_and_sine():
    names = FEATURE_SETS["orientation"]
    assert row("c", "m", LEFT, angle=30.0).inputs(names) == pytest.approx(doubled(30.0))


def test_plus_and_minus_ninety_predict_alike():
    train = train_rows(PENALTY_DIRECTIONS, angles=PENALTY_ANGLES)
    first = probe_predictions(train, probe_rows(angles=[90.0, 30.0, 60.0]), "orientation")
    second = probe_predictions(train, probe_rows(angles=[-90.0, 30.0, 60.0]), "orientation")
    assert first == second


def test_a_missing_angle_is_missing_in_both_of_its_inputs():
    assert row("c", "m", LEFT).inputs(FEATURE_SETS["orientation"]) == [None, None]


def test_angle_missing_is_one_where_the_angle_is_missing_and_zero_otherwise():
    assert row("c", "m", LEFT, 1.0, None).inputs(("angle_missing",)) == [1.0]
    assert row("c", "m", LEFT, 1.0, 0.0).inputs(("angle_missing",)) == [0.0]
    assert row("c", "m", LEFT, None, 12.0).inputs(("angle_missing",)) == [0.0]


def test_a_missing_distance_does_not_set_angle_missing():
    assert row("c", "m", LEFT, None, None).inputs(("net_distance", "angle_missing")) == [None, 1.0]


def test_inputs_come_back_in_the_order_named():
    r = row("c", "m", LEFT, 2.0, None)
    assert r.inputs(("angle_missing", "net_distance")) == [1.0, 2.0]


def test_angle_missing_lets_the_missing_angle_inform_the_prediction():
    """Every training RIGHT has no angle and every other a 0-degree line. The
    median fill makes the missing ones 0 degrees too, so "both" cannot see the
    difference; "both_missing" can, and calls a missing angle RIGHT."""
    directions = [LEFT, MIDDLE, RIGHT, LEFT, MIDDLE, RIGHT]
    distances = [1.0, 2.0, 1.5, 2.0, 1.0, 1.5]
    angles = [0.0, 0.0, None, 0.0, 0.0, None]
    train = train_rows(directions, distances=distances, angles=angles)
    probe = probe_rows(distances=[1.5, 1.5, 1.5], angles=[None, 0.0, 0.0])
    with_flag = probe_predictions(train, probe, "both_missing")
    without = probe_predictions(train, probe, "both")
    assert with_flag[0] == RIGHT
    assert without[0] != RIGHT


# ----------------------------------------------------------------------------
# 6. The reporting: score
# ----------------------------------------------------------------------------


def test_score_of_a_small_case_by_hand():
    """truth L L M R, predicted L M M L.

    Confusion (rows truth, columns predicted, L M R): [1 1 0], [0 1 0], [1 0 0].
    Correct 2 of 4. Recall L 1/2, M 1, R 0: balanced 1/2. F1 = 2*hits over
    (row + column): L 2/4, M 2/3, R 0: macro 7/18.
    """
    scores = score([LEFT, LEFT, MIDDLE, RIGHT], [LEFT, MIDDLE, MIDDLE, LEFT])
    assert scores.correct == 2
    assert scores.total == 4
    assert scores.accuracy == pytest.approx(0.5)
    assert scores.balanced == pytest.approx(0.5)
    assert scores.macro_f1 == pytest.approx(7 / 18)
    assert scores.confusion == ((1, 1, 0), (0, 1, 0), (1, 0, 0))


def test_the_confusion_has_truth_in_rows_and_predictions_in_columns():
    scores = score([LEFT], [RIGHT])
    assert scores.confusion[DIRECTIONS.index(LEFT)][DIRECTIONS.index(RIGHT)] == 1
    assert scores.confusion[DIRECTIONS.index(RIGHT)][DIRECTIONS.index(LEFT)] == 0


def test_balanced_and_macro_f1_average_over_the_directions_present_only():
    """Truth holds LEFT and MIDDLE. Recall 1 and 0, so balanced 1/2 (over all
    three it would be 1/3); F1 1 and 0, so macro 1/2 (over three, 1/3)."""
    scores = score([LEFT, MIDDLE], [LEFT, RIGHT])
    assert scores.balanced == pytest.approx(0.5)
    assert scores.macro_f1 == pytest.approx(0.5)


def test_a_direction_predicted_but_never_true_still_costs_precision():
    """Truth all MIDDLE, two of four predicted MIDDLE: F1 = 2*2/(4+2)."""
    scores = score([MIDDLE] * 4, [MIDDLE, MIDDLE, LEFT, RIGHT])
    assert scores.macro_f1 == pytest.approx(4 / 6)
    assert scores.balanced == pytest.approx(0.5)


def test_balanced_accuracy_is_not_plain_accuracy():
    scores = score([LEFT, LEFT, LEFT, MIDDLE], [LEFT, LEFT, LEFT, LEFT])
    assert scores.accuracy == pytest.approx(0.75)
    assert scores.balanced == pytest.approx(0.5)


def test_a_perfect_score_is_one_everywhere():
    scores = score(list(DIRECTIONS), list(DIRECTIONS))
    assert (scores.accuracy, scores.balanced, scores.macro_f1) == (1.0, 1.0, 1.0)


def test_score_refuses_nothing_to_score():
    with pytest.raises(ClassifyError, match=re.escape("cannot score 0 predictions against 0 directions")):
        score([], [])


def test_score_refuses_unequal_lengths():
    with pytest.raises(ClassifyError, match=re.escape("cannot score 1 predictions against 2 directions")):
        score([LEFT, MIDDLE], [LEFT])


@pytest.mark.parametrize(
    "truth, predicted, named",
    [
        ([LEFT, "UP"], [LEFT, LEFT], "'UP'"),
        ([LEFT, MIDDLE], [LEFT, "left"], "'left'"),
        (["UP", MIDDLE], ["DOWN", MIDDLE], "'DOWN', 'UP'"),
    ],
    ids=["in-truth", "in-predicted", "both-sorted"],
)
def test_score_names_a_direction_outside_the_three(truth, predicted, named):
    with pytest.raises(
        ClassifyError, match=re.escape(f"cannot score {named}: not one of {', '.join(DIRECTIONS)}")
    ):
        score(truth, predicted)


def test_the_evaluation_reports_pooled_and_per_match_scores_from_its_predictions():
    rows = train_rows([LEFT, MIDDLE, RIGHT, MIDDLE], distances=[0, 1, 2, 1.2]) + probe_rows(
        distances=[0.1, 2.0, 1.1], directions=[LEFT, MIDDLE, RIGHT]
    )
    evaluation = classifier().evaluate(rows, "distance")
    truth = [r.direction for r in rows]
    predicted = [evaluation.predictions[r.clip_id] for r in rows]
    assert evaluation.pooled == score(truth, predicted)
    assert set(evaluation.by_match) == {PROBE, TRAIN}
    for match in (PROBE, TRAIN):
        mine = [r for r in rows if r.match_id == match]
        assert evaluation.by_match[match] == score(
            [r.direction for r in mine], [evaluation.predictions[r.clip_id] for r in mine]
        )
    assert sum(s.correct for s in evaluation.by_match.values()) == evaluation.pooled.correct


# ----------------------------------------------------------------------------
# fit: one feature set's model on every row, for the rally runner (FR-21)
# ----------------------------------------------------------------------------

# Two matches; the lateral position separates the directions, with two RIGHT
# rows in match B away from the right (4.6 and 2.5 m across). Fitted on both
# matches and on A alone the reference disagrees at three of the probes, so a
# fit that dropped rows would be seen.
FIT_A = [(0.5, 1.0, LEFT), (1.0, 1.5, LEFT), (0.3, 4.5, MIDDLE), (0.8, 4.0, MIDDLE), (1.2, 8.0, RIGHT), (0.6, 7.5, RIGHT)]
FIT_B = [(0.7, 1.2, LEFT), (0.4, 4.4, MIDDLE), (0.9, 7.8, RIGHT), (0.5, 4.6, RIGHT), (2.0, 2.5, RIGHT)]
FIT_PROBES = [[0.6, 1.0], [0.6, 4.5], [1.2, 8.0], [2.0, 3.0], [0.5, 3.0], [1.5, 3.2], [2.0, 2.0]]


def fit_rows(cases=None) -> list[FeatureRow]:
    """FIT_A as match "a" and FIT_B as match "b"."""
    if cases is None:
        cases = [("a", c) for c in FIT_A] + [("b", c) for c in FIT_B]
    return [
        row(f"{m}/{i}", m, d, distance=x, lateral=lat) for i, (m, (x, lat, d)) in enumerate(cases)
    ]


def model_outputs(model, values: Sequence[Optional[float]]) -> list[float]:
    """The fitted model's three outputs for raw inputs, from its own fills and coefficients."""
    filled = [f if v is None else v for v, f in zip(values, model.fills)]
    x = model.design(filled)
    return [sum(x[i] * model.coefficients[i][c] for i in range(len(x))) for c in range(len(DIRECTIONS))]


def test_fit_is_exported_with_its_model():
    from src.classify import DirectionModel

    model = classifier().fit(fit_rows(), "position")
    assert isinstance(model, DirectionModel)


def test_fit_refuses_an_unknown_feature_set_naming_the_known_ones():
    known = ", ".join(FEATURE_SETS)
    with pytest.raises(ClassifyError, match=re.escape(f"unknown feature set 'nope'; known: {known}")):
        classifier().fit(fit_rows(), "nope")


@pytest.mark.parametrize("bad", ["left", "UP", ""])
def test_fit_refuses_a_direction_outside_the_three_naming_the_clip(bad: str):
    rows = fit_rows() + [row("c/odd", "c", bad, 1.0)]
    expected = f"c/odd has direction {bad!r}, not one of LEFT, MIDDLE, RIGHT"
    with pytest.raises(ClassifyError, match=re.escape(expected)):
        classifier().fit(rows, "position")


def test_fit_refuses_rows_missing_a_direction_naming_it():
    rows = [r for r in fit_rows() if r.direction != MIDDLE]
    with pytest.raises(ClassifyError, match=r"^the rows hold no MIDDLE to fit on$"):
        classifier().fit(rows, "position")


def test_fit_refuses_rows_missing_two_directions_naming_both():
    rows = [r for r in fit_rows() if r.direction == RIGHT]
    with pytest.raises(ClassifyError, match=r"^the rows hold no LEFT, MIDDLE to fit on$"):
        classifier().fit(rows, "position")


def test_fit_refuses_no_rows_naming_every_direction():
    with pytest.raises(ClassifyError, match=r"^the rows hold no LEFT, MIDDLE, RIGHT to fit on$"):
        classifier().fit([], "position")


def test_the_majority_fit_refuses_a_missing_direction_too():
    with pytest.raises(ClassifyError, match="the rows hold no RIGHT to fit on"):
        classifier().fit(train_rows([LEFT, MIDDLE, MIDDLE]), "majority")


def test_fit_needs_only_one_match_unlike_evaluate():
    """Nothing is held out, so one match is enough to fit on."""
    rows = train_rows(DIRECTIONS, distances=[0.0, 1.0, 2.0])
    with pytest.raises(ClassifyError, match="holding one out needs at least two"):
        classifier().evaluate(rows, "distance")
    assert classifier().fit(rows, "distance").predict(row("x", "", "", 0.0)) in DIRECTIONS


@pytest.mark.parametrize(
    "training, expected",
    [
        ([MIDDLE, MIDDLE, LEFT, RIGHT], MIDDLE),
        ([RIGHT, RIGHT, LEFT, MIDDLE], RIGHT),
        ([LEFT, MIDDLE, RIGHT], LEFT),
        ([LEFT, LEFT, RIGHT, RIGHT, MIDDLE], LEFT),
        ([MIDDLE, MIDDLE, RIGHT, RIGHT, LEFT], MIDDLE),
    ],
    ids=["middle-most", "right-most", "three-way-tie", "left-right-tie", "middle-right-tie"],
)
def test_the_majority_fit_predicts_the_most_common_direction_ties_to_left_then_middle(training, expected):
    model = classifier().fit(train_rows(training), "majority")
    assert model.majority == expected
    for probe in probe_rows(distances=[0.0, 9.0, None], angles=[45, -45, None]):
        assert model.predict(probe) == expected


def test_the_majority_fit_ignores_every_input():
    model = classifier().fit(train_rows([MIDDLE, MIDDLE, LEFT, RIGHT], distances=[0.0, 0.0, 5.0, 9.0]), "majority")
    assert model.names == ()
    assert model.predict(row("x", "", "", 9.0, 45, 8.0)) == MIDDLE


def test_the_fitted_outputs_match_the_reference_fitted_on_every_row():
    rows = fit_rows()
    model = classifier().fit(rows, "position")
    train_inputs = [[r.net_distance, r.lateral_position] for r in rows]
    labels = [r.direction for r in rows]
    expected = reference_outputs(train_inputs, labels, FIT_PROBES + train_inputs, PENALTY)
    for values, outputs in zip(FIT_PROBES + train_inputs, expected):
        assert model_outputs(model, values) == pytest.approx(outputs, abs=1e-9)


def test_the_fitted_predictions_match_the_reference_and_not_a_fit_on_one_match():
    rows = fit_rows()
    model = classifier().fit(rows, "position")
    train_inputs = [[r.net_distance, r.lateral_position] for r in rows]
    labels = [r.direction for r in rows]
    on_all = reference_labels(train_inputs, labels, FIT_PROBES, PENALTY)
    a_only = [r for r in rows if r.match_id == "a"]
    on_a = reference_labels(
        [[r.net_distance, r.lateral_position] for r in a_only], [r.direction for r in a_only], FIT_PROBES, PENALTY
    )
    assert on_all != on_a
    assert [model.predict(row("p", "", "", x, None, lat)) for x, lat in FIT_PROBES] == on_all


def test_a_fitted_model_s_training_prediction_is_the_reference_s_not_the_truth():
    """Fitted on a row, the model can still get it wrong: fit's accuracy is not a score."""
    rows = fit_rows()
    model = classifier().fit(rows, "position")
    train_inputs = [[r.net_distance, r.lateral_position] for r in rows]
    expected = reference_labels(train_inputs, [r.direction for r in rows], train_inputs, PENALTY)
    assert expected != [r.direction for r in rows]
    assert [model.predict(r) for r in rows] == expected


def test_the_fitted_model_reads_only_its_feature_set_s_inputs():
    model = classifier().fit(fit_rows(), "position")
    assert model.names == FEATURE_SETS["position"]
    base = row("p", "", "", 0.6, None, 1.0)
    assert model.predict(base) == model.predict(row("p", "", "", 0.6, 80.0, 1.0))


def test_the_design_is_one_then_each_input_standardised_on_the_rows():
    rows = fit_rows()
    model = classifier().fit(rows, "position")
    distances = [r.net_distance for r in rows]
    laterals = [r.lateral_position for r in rows]
    expected = [
        1.0,
        (0.6 - statistics.fmean(distances)) / statistics.pstdev(distances),
        (1.0 - statistics.fmean(laterals)) / statistics.pstdev(laterals),
    ]
    assert model.design([0.6, 1.0]) == pytest.approx(expected)


def test_an_input_constant_over_the_rows_is_centred_only():
    rows = train_rows(DIRECTIONS, distances=[3.0, 3.0, 3.0])
    model = classifier().fit(rows, "distance")
    assert model.design([5.0]) == pytest.approx([1.0, 2.0])


def test_a_missing_input_takes_the_training_median_not_the_mean():
    """Distances 0, 1, 2 and 100: median 1.5, mean 25.75, and the two answer differently."""
    directions = [LEFT, MIDDLE, RIGHT, RIGHT]
    distances = [0.0, 1.0, 2.0, 100.0]
    inputs = [[x] for x in distances]
    at_median = reference_labels(inputs, directions, [[1.5]], PENALTY)
    at_mean = reference_labels(inputs, directions, [[25.75]], PENALTY)
    assert at_median != at_mean
    model = classifier().fit(train_rows(directions, distances=distances), "distance")
    assert model.fills == (statistics.median(distances),)
    assert [model.predict(row("x", "", "", None))] == at_median
    assert model.predict(row("x", "", "", None)) == model.predict(row("x", "", "", 1.5))


def test_a_missing_training_input_is_filled_from_the_others_median():
    directions = [LEFT, MIDDLE, RIGHT, RIGHT, MIDDLE]
    distances = [0.0, 1.0, 2.0, 100.0, None]
    model = classifier().fit(train_rows(directions, distances=distances), "distance")
    assert model.fills == (statistics.median([0.0, 1.0, 2.0, 100.0]),)


def test_an_input_missing_from_every_row_is_filled_with_zero():
    model = classifier().fit(train_rows(DIRECTIONS, distances=[0.0, 1.0, 2.0]), "position")
    assert model.fills[FEATURE_SETS["position"].index("lateral_position")] == 0.0


@pytest.mark.parametrize("feature_set", list(FEATURE_SETS))
def test_evaluate_predicts_each_match_with_the_model_fit_gives_on_the_others(feature_set: str):
    """``evaluate`` and ``fit`` share one fit: each held-out prediction is the
    prediction of ``fit`` on the other matches."""
    rows = fit_rows() + [row("c/0", "c", LEFT, 0.6, 30.0, 1.4), row("c/1", "c", RIGHT, 1.1, -40.0, 7.0)]
    rows = [
        dataclasses.replace(r, shoulder_angle=10.0 * i) if r.shoulder_angle is None else r
        for i, r in enumerate(rows)
    ]
    stage = classifier()
    evaluation = stage.evaluate(rows, feature_set)
    for match in {r.match_id for r in rows}:
        model = stage.fit([r for r in rows if r.match_id != match], feature_set)
        for r in rows:
            if r.match_id == match:
                assert evaluation.predictions[r.clip_id] == model.predict(r), (feature_set, r.clip_id)


# ----------------------------------------------------------------------------
# The CLI
# ----------------------------------------------------------------------------

TABLE_COLUMNS = ("clip_id", "match_id", "direction", "net_distance", "shoulder_angle")


def write_table(path: Path, rows: Sequence[Sequence[object]], columns: Sequence[str] = TABLE_COLUMNS) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)
    return path


def small_table(path: Path) -> Path:
    return write_table(
        path,
        [
            ("a/1", "a", LEFT, "0.5", "10"),
            ("a/2", "a", MIDDLE, "1.5", ""),
            ("a/3", "a", RIGHT, "2.5", "-30"),
            ("b/1", "b", LEFT, "0.4", "15"),
            ("b/2", "b", MIDDLE, "", "45"),
            ("b/3", "b", RIGHT, "2.6", "-20"),
        ],
    )


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    """A config holding only the stage's keys, independent of the shipped file."""
    path = tmp_path / "config.yaml"
    path.write_text(
        f"classify:\n  ridge_penalty: {PENALTY}\n  logistic_penalty: {LOGISTIC_PENALTY}\n"
        f"  logistic_max_iterations: {MAX_ITERATIONS}\n  logistic_tolerance: {TOLERANCE_YAML}\n"
        f"  coach_weight: {COACH_WEIGHT}\n",
        encoding="utf-8",
    )
    return path


def test_the_default_table_is_the_shipped_evaluation_set():
    assert cli.DEFAULT_TABLE.resolve() == SHIPPED_TABLE.resolve()
    assert cli.build_parser().parse_args([]).table == cli.DEFAULT_TABLE


def test_every_feature_set_is_evaluated_unless_some_are_named():
    assert cli.build_parser().parse_args([]).features == list(FEATURE_SETS)


def test_the_cli_reads_a_table_and_reports_every_feature_set(tmp_path, config_file, capsys):
    table = small_table(tmp_path / "t.csv")
    assert cli.main([str(table), "--config", str(config_file)]) == cli.EXIT_EVALUATED
    summary = json.loads(capsys.readouterr().out)
    assert [s["featureSet"] for s in summary] == list(FEATURE_SETS)
    for entry in summary:
        assert set(entry) == {"featureSet", "pooled", "byMatch", "predictions"}
        assert set(entry["byMatch"]) == {"a", "b"}
        assert len(entry["predictions"]) == 6


def test_the_cli_summary_agrees_with_the_stage(tmp_path, config_file, capsys):
    table = small_table(tmp_path / "t.csv")
    cli.main([str(table), "--config", str(config_file), "--features", "both"])
    (entry,) = json.loads(capsys.readouterr().out)
    evaluation = classifier().evaluate(cli.read_rows(table), "both")
    assert entry["predictions"] == dict(evaluation.predictions)
    pooled = entry["pooled"]
    assert pooled["correct"] == evaluation.pooled.correct
    assert pooled["total"] == 6
    assert pooled["macroF1"] == evaluation.pooled.macro_f1
    assert pooled["balanced"] == evaluation.pooled.balanced
    for truth, counts in zip(DIRECTIONS, evaluation.pooled.confusion):
        assert pooled["confusion"][truth] == dict(zip(DIRECTIONS, counts))


def test_features_names_the_sets_to_evaluate(tmp_path, config_file, capsys):
    table = small_table(tmp_path / "t.csv")
    cli.main([str(table), "--config", str(config_file), "--features", "both_missing", "majority"])
    assert [s["featureSet"] for s in json.loads(capsys.readouterr().out)] == ["both_missing", "majority"]


def test_an_unknown_feature_set_is_a_usage_error(tmp_path, config_file, capsys):
    with pytest.raises(SystemExit) as raised:
        cli.main([str(small_table(tmp_path / "t.csv")), "--config", str(config_file), "--features", "pose"])
    assert raised.value.code == 2
    assert "invalid choice: 'pose'" in capsys.readouterr().err


def test_output_also_writes_the_summary_creating_its_folder(tmp_path, config_file, capsys):
    out = tmp_path / "deep" / "er" / "summary.json"
    assert cli.main([str(small_table(tmp_path / "t.csv")), "--config", str(config_file), "--output", str(out)]) == 0
    printed = capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(printed)


def test_a_missing_column_is_named_and_exits_one(tmp_path, config_file, capsys):
    table = write_table(tmp_path / "t.csv", [("a/1", "a", LEFT, "1")], TABLE_COLUMNS[:-1])
    assert cli.main([str(table), "--config", str(config_file)]) == cli.EXIT_FAILED
    assert f"{table} lacks the column(s) shoulder_angle" in capsys.readouterr().err


def test_several_missing_columns_are_all_named(tmp_path):
    table = write_table(tmp_path / "t.csv", [("a/1", "a")], ("clip_id", "match_id"))
    with pytest.raises(ClassifyError, match=re.escape("lacks the column(s) direction, net_distance, shoulder_angle")):
        cli.read_rows(table)


def test_a_bad_cell_is_named_with_its_line(tmp_path, config_file, capsys):
    table = write_table(
        tmp_path / "t.csv",
        [("a/1", "a", LEFT, "1", "2"), ("a/2", "a", MIDDLE, "far", "2")],
    )
    assert cli.main([str(table), "--config", str(config_file)]) == cli.EXIT_FAILED
    err = capsys.readouterr().err
    assert f"{table} line 3:" in err
    assert "'far'" in err


def test_a_bad_angle_cell_is_named_with_its_line(tmp_path):
    table = write_table(tmp_path / "t.csv", [("a/1", "a", LEFT, "1", "north")])
    with pytest.raises(ClassifyError, match=re.escape(f"{table} line 2:")):
        cli.read_rows(table)


@pytest.mark.parametrize("cell", ["nan", "NaN", "inf", "-inf", " infinity "])
@pytest.mark.parametrize("column", ["net_distance", "shoulder_angle"])
def test_a_non_finite_cell_is_refused_with_its_line(tmp_path, cell: str, column: str):
    """NaN would reach every output and the argmax would quietly say LEFT."""
    values = {"net_distance": "1", "shoulder_angle": "2"} | {column: cell}
    table = write_table(
        tmp_path / "t.csv",
        [("a/1", "a", LEFT, "1", "2"), ("a/2", "a", MIDDLE, values["net_distance"], values["shoulder_angle"])],
    )
    with pytest.raises(
        ClassifyError,
        match=re.escape(f"{table} line 3: {cell!r} is not a finite number; leave the cell empty for missing"),
    ):
        cli.read_rows(table)


def test_a_non_finite_cell_exits_one(tmp_path, config_file, capsys):
    table = small_table(tmp_path / "t.csv")
    lines = table.read_text(encoding="utf-8").splitlines()
    lines[4] = lines[4].replace("0.4", "nan")
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "summary.json"
    assert cli.main([str(table), "--config", str(config_file), "--output", str(out)]) == cli.EXIT_FAILED
    assert f"{table} line 5: 'nan' is not a finite number" in capsys.readouterr().err
    assert not out.exists()


def test_empty_and_blank_cells_read_as_missing(tmp_path):
    table = write_table(tmp_path / "t.csv", [("a/1", "a", LEFT, "", "  ")])
    (only,) = cli.read_rows(table)
    assert (only.net_distance, only.shoulder_angle) == (None, None)


def test_extra_columns_are_ignored(tmp_path):
    table = write_table(
        tmp_path / "t.csv", [("a/1", "a", "R01", LEFT, "1.25", "-7")],
        ("clip_id", "match_id", "review_id", "direction", "net_distance", "shoulder_angle"),
    )
    assert cli.read_rows(table) == [FeatureRow("a/1", "a", LEFT, 1.25, -7.0)]


WITH_LATERAL = TABLE_COLUMNS + ("lateral_position",)


def test_a_lateral_position_column_is_read_when_present(tmp_path):
    table = write_table(
        tmp_path / "t.csv",
        [("a/1", "a", LEFT, "1.25", "-7", "3.5"), ("a/2", "a", RIGHT, "1", "2", "")],
        WITH_LATERAL,
    )
    assert cli.read_rows(table) == [
        FeatureRow("a/1", "a", LEFT, 1.25, -7.0, 3.5),
        FeatureRow("a/2", "a", RIGHT, 1.0, 2.0, None),
    ]


def test_a_lateral_position_column_is_read_wherever_it_stands(tmp_path):
    columns = ("lateral_position",) + TABLE_COLUMNS
    table = write_table(tmp_path / "t.csv", [("-0.5", "a/1", "a", LEFT, "1", "2")], columns)
    (only,) = cli.read_rows(table)
    assert only.lateral_position == -0.5


def test_without_a_lateral_position_column_it_is_missing_throughout(tmp_path):
    rows = cli.read_rows(small_table(tmp_path / "t.csv"))
    assert len(rows) == 6
    assert all(r.lateral_position is None for r in rows)


def test_the_position_sets_evaluate_on_a_table_without_the_column(tmp_path, config_file, capsys):
    """Missing throughout, the fold fills it with 0, a constant: position then
    answers as the distance set does."""
    table = small_table(tmp_path / "t.csv")
    args = [str(table), "--config", str(config_file), "--features", "distance", "position"]
    assert cli.main(args) == cli.EXIT_EVALUATED
    distance, position = json.loads(capsys.readouterr().out)
    assert position["featureSet"] == "position"
    assert position["predictions"] == distance["predictions"]


@pytest.mark.parametrize("cell", ["nan", "inf", "-inf", " infinity "])
def test_a_non_finite_lateral_position_is_refused_with_its_line(tmp_path, cell: str):
    table = write_table(
        tmp_path / "t.csv",
        [("a/1", "a", LEFT, "1", "2", "4"), ("a/2", "a", MIDDLE, "1", "2", cell)],
        WITH_LATERAL,
    )
    with pytest.raises(
        ClassifyError,
        match=re.escape(f"{table} line 3: {cell!r} is not a finite number; leave the cell empty for missing"),
    ):
        cli.read_rows(table)


def test_a_lateral_position_that_is_not_a_number_is_refused_with_its_line(tmp_path):
    table = write_table(tmp_path / "t.csv", [("a/1", "a", LEFT, "1", "2", "wide")], WITH_LATERAL)
    with pytest.raises(ClassifyError, match=re.escape(f"{table} line 2:") + ".*'wide'"):
        cli.read_rows(table)


def test_a_blank_lateral_position_reads_as_missing(tmp_path):
    table = write_table(tmp_path / "t.csv", [("a/1", "a", LEFT, "1", "2", "   ")], WITH_LATERAL)
    (only,) = cli.read_rows(table)
    assert only.lateral_position is None


def test_a_table_with_no_rows_is_refused(tmp_path, config_file, capsys):
    table = write_table(tmp_path / "t.csv", [])
    assert cli.main([str(table), "--config", str(config_file)]) == cli.EXIT_FAILED
    assert f"{table} holds no rows" in capsys.readouterr().err


def test_a_missing_table_exits_one(tmp_path, config_file, capsys):
    assert cli.main([str(tmp_path / "absent.csv"), "--config", str(config_file)]) == cli.EXIT_FAILED
    assert "absent.csv" in capsys.readouterr().err


def test_rows_that_cannot_be_evaluated_exit_one_with_the_reason(tmp_path, config_file, capsys):
    table = write_table(
        tmp_path / "t.csv",
        [("a/1", "a", LEFT, "1", "2"), ("a/2", "a", "UP", "1", "2"), ("b/1", "b", RIGHT, "1", "2")],
    )
    assert cli.main([str(table), "--config", str(config_file)]) == cli.EXIT_FAILED
    assert "a/2 has direction 'UP'" in capsys.readouterr().err


def test_a_bad_penalty_in_the_config_exits_one(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("classify:\n  ridge_penalty: -1\n", encoding="utf-8")
    assert cli.main([str(small_table(tmp_path / "t.csv")), "--config", str(bad)]) == cli.EXIT_FAILED
    assert f"{CONFIG_KEY_PENALTY} must be a finite number of at least 0, got -1" in capsys.readouterr().err


def test_a_config_without_the_key_exits_one(tmp_path, capsys):
    other = tmp_path / "other.yaml"
    other.write_text("set:\n  x: 1\n", encoding="utf-8")
    assert cli.main([str(small_table(tmp_path / "t.csv")), "--config", str(other)]) == cli.EXIT_FAILED
    assert f"{CONFIG_KEY_PENALTY} is not available" in capsys.readouterr().err


def test_an_unloadable_config_exits_one(tmp_path, capsys):
    assert cli.main([str(small_table(tmp_path / "t.csv")), "--config", str(tmp_path / "none.yaml")]) == 1
    assert "none.yaml" in capsys.readouterr().err


def test_nothing_is_written_when_evaluation_fails(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("classify:\n  ridge_penalty: true\n", encoding="utf-8")
    out = tmp_path / "summary.json"
    cli.main([str(small_table(tmp_path / "t.csv")), "--config", str(bad), "--output", str(out)])
    assert not out.exists()


# ----------------------------------------------------------------------------
# The shipped evaluation set and the README's table
# ----------------------------------------------------------------------------


def readme_results() -> dict[str, tuple[int, int, float, float]]:
    """The README's results table: correct, total, balanced, macro F1."""
    found = {}
    for line in README.read_text(encoding="utf-8").splitlines():
        hit = re.fullmatch(r"(\w+)\t(\d+)/(\d+)\t([\d.]+)\t([\d.]+)", line.strip())
        if hit and hit.group(1) in FEATURE_SETS:
            found[hit.group(1)] = (int(hit.group(2)), int(hit.group(3)), float(hit.group(4)), float(hit.group(5)))
    return found


def test_the_shipped_table_holds_the_ninety_reviewed_sets():
    rows = cli.read_rows(SHIPPED_TABLE)
    assert len(rows) == SHIPPED_ROWS
    assert len({r.clip_id for r in rows}) == SHIPPED_ROWS
    counts = {d: sum(r.direction == d for r in rows) for d in DIRECTIONS}
    assert counts == SHIPPED_COUNTS


def test_the_shipped_table_matches_the_corpus_labels():
    with CLIPS_TABLE.open(newline="", encoding="utf-8") as handle:
        labels = {r["clip_id"]: r for r in csv.DictReader(handle)}
    for r in cli.read_rows(SHIPPED_TABLE):
        assert r.clip_id in labels, r.clip_id
        assert labels[r.clip_id]["set_direction"] == r.direction, r.clip_id
        assert labels[r.clip_id]["match_id"] == r.match_id, r.clip_id


def test_the_readme_lists_every_feature_set():
    assert set(readme_results()) == set(FEATURE_SETS)


@pytest.mark.parametrize("feature_set", list(FEATURE_SETS))
def test_the_shipped_config_on_the_shipped_table_gives_the_readmes_table(feature_set: str):
    from src.config.loader import DEFAULT_CONFIG_PATH, load_config

    stage = DirectionClassifier(load_config(DEFAULT_CONFIG_PATH))
    evaluation = stage.evaluate(cli.read_rows(SHIPPED_TABLE), feature_set)
    correct, total, balanced, macro_f1 = readme_results()[feature_set]
    assert (evaluation.pooled.correct, evaluation.pooled.total) == (correct, total)
    assert round(evaluation.pooled.balanced, 3) == balanced
    assert round(evaluation.pooled.macro_f1, 3) == macro_f1


# The README's conclusion: "No set beats the majority's raw count by more than
# one row: position, both and both_missing reach 40/90 against 39, and position
# gets 3 of the 30 RIGHT sets right". The sets and the lead are checked against
# the README's own table; the RIGHT count against the stage on the shipped table.
SETS_BEATING_THE_MAJORITY = {"position", "both", "both_missing"}
LARGEST_LEAD_ROWS = 1


def test_no_set_beats_the_majoritys_raw_count_by_more_than_one_row():
    """The README's own conclusion, checked against its table rather than restated."""
    results = readme_results()
    majority = results["majority"][0]
    beating = {name for name, (correct, *_) in results.items() if correct > majority}
    assert beating == SETS_BEATING_THE_MAJORITY
    assert max(correct for correct, *_ in results.values()) - majority == LARGEST_LEAD_ROWS


def test_position_gets_the_readmes_count_of_right_sets_on_the_shipped_table():
    from src.config.loader import DEFAULT_CONFIG_PATH, load_config

    hit = re.search(r"position gets (\d+) of the (\d+) RIGHT sets right", README.read_text(encoding="utf-8"))
    assert hit, "the README no longer states how many RIGHT sets position gets right"
    stage = DirectionClassifier(load_config(DEFAULT_CONFIG_PATH))
    evaluation = stage.evaluate(cli.read_rows(SHIPPED_TABLE), "position")
    right = DIRECTIONS.index(RIGHT)
    assert sum(evaluation.pooled.confusion[right]) == int(hit.group(2)) == SHIPPED_COUNTS[RIGHT]
    assert evaluation.pooled.confusion[right][right] == int(hit.group(1))


def test_the_readme_s_count_of_rows_without_a_position_is_the_shipped_table_s():
    hit = re.search(r"(\d+) of the (\d+) still have none", README.read_text(encoding="utf-8"))
    assert hit, "the README no longer states how many rows lack a position"
    rows = cli.read_rows(SHIPPED_TABLE)
    assert int(hit.group(2)) == len(rows)
    assert int(hit.group(1)) == sum(r.lateral_position is None for r in rows)
    assert int(hit.group(1)) == sum(r.net_distance is None for r in rows)


def test_the_shipped_table_carries_a_lateral_position():
    """Without the column every position row would read as missing and the
    position sets would score as the distance set does."""
    with SHIPPED_TABLE.open(newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    assert header == list(export_reviewed.COLUMNS)
    rows = cli.read_rows(SHIPPED_TABLE)
    assert any(r.lateral_position is not None for r in rows)


# From the developer's 2026-12-19 measurement (CONTEXT.md section 7, "Recovering
# missing setter positions"): 7 of the study's 20 missing positions recovered,
# 4 by a lent transform and 3 by applying the bounds first.
SHIPPED_WITH_POSITION = 77
SHIPPED_OWN = 73
SHIPPED_LENT = 4


def shipped_records() -> list[dict[str, str]]:
    with SHIPPED_TABLE.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_the_shipped_table_s_position_sources():
    records = shipped_records()
    sources = [r["position_source"] for r in records]
    assert sum(s == "own" for s in sources) == SHIPPED_OWN
    assert sum(s.startswith("match ") for s in sources) == SHIPPED_LENT
    assert sum(s == "missing" for s in sources) == SHIPPED_ROWS - SHIPPED_WITH_POSITION
    assert SHIPPED_OWN + SHIPPED_LENT == SHIPPED_WITH_POSITION
    assert all(s in ("own", "missing") or re.fullmatch(r"match rally_\d{4}", s) for s in sources)


def test_a_shipped_row_has_both_position_cells_exactly_when_its_source_is_not_missing():
    for r in shipped_records():
        filled = (r["net_distance"] != "", r["lateral_position"] != "")
        assert filled == ((True, True) if r["position_source"] != "missing" else (False, False)), r["clip_id"]


def test_no_shipped_row_borrows_a_transform_from_usa_brazil():
    """The docstring: USA - Brazil's camera moves, so it never lends one."""
    for r in shipped_records():
        if r["position_source"].startswith("match "):
            assert r["match_id"] != "usa-bra-vnl2026", r["clip_id"]


def test_the_cli_with_no_arguments_evaluates_the_shipped_table(capsys):
    assert cli.main([]) == cli.EXIT_EVALUATED
    summary = json.loads(capsys.readouterr().out)
    results = readme_results()
    assert {s["featureSet"]: s["pooled"]["correct"] for s in summary} == {
        name: r[0] for name, r in results.items()
    }


@pytest.fixture
def study_results() -> Path:
    """The study's saved results, gitignored; absent on a fresh clone."""
    if not (STUDY_RESULTS / "scores.csv").exists() or not (STUDY_RESULTS / "measurements.csv").exists():
        pytest.skip("the net-shoulders study's results are not in this working copy")
    return STUDY_RESULTS


@pytest.fixture
def flight_results() -> Path:
    """The flight-90 study's saved features, gitignored; absent on a fresh clone."""
    path = REPO_ROOT / "pose-results" / "flight-90" / "results" / "rally_features.csv"
    if not path.exists():
        pytest.skip("the flight-90 study's results are not in this working copy")
    return path


def study_rows(study_results: Path, flight_results: Path) -> list[FeatureRow]:
    """The 90 rows as the study held them: its own net distance at the cutoff and
    the flight-90 study's court_x, the table before the positions were re-measured."""
    with (study_results / "measurements.csv").open(newline="") as handle:
        measured = [
            r for r in csv.DictReader(handle)
            if r["ms"] == export_reviewed.CUTOFF_MS and r["source"] == export_reviewed.SOURCE
        ]
    with flight_results.open(newline="") as handle:
        court_x = {r["clip"]: r["court_x"] for r in csv.DictReader(handle) if r["ms"] == export_reviewed.CUTOFF_MS}

    def value(text: str) -> Optional[float]:
        return float(text) if text != "" and math.isfinite(float(text)) else None

    return [
        FeatureRow(
            r["clip"], r["clip"].split("/")[0], r["direction"],
            value(r["distance_m"]), value(r["angle_deg"]), value(court_x[r["clip"]]),
        )
        for r in measured
    ]


def saved_scores(study_results: Path) -> list[dict[str, str]]:
    with (study_results / "scores.csv").open(newline="") as handle:
        return [
            r for r in csv.DictReader(handle)
            if r["ms"] == export_reviewed.CUTOFF_MS and r["source"] == export_reviewed.SOURCE and r["subset"] == "all"
        ]


def scores_agree(rows: Sequence[FeatureRow], study_results: Path, model: str) -> bool:
    """Whether the stage's pooled and per-match scores for ``model`` are the study's."""
    with (study_results / "measurements.csv").open(newline="") as handle:
        study_match = {r["clip"]: r["match"] for r in csv.DictReader(handle)}
    name_of = {r.match_id: study_match[r.clip_id] for r in rows}
    evaluation = classifier(PENALTY).evaluate(list(rows), model)
    mine = {"pooled": evaluation.pooled} | {name_of[m]: s for m, s in evaluation.by_match.items()}
    for r in (r for r in saved_scores(study_results) if r["model"] == model):
        got = mine[r["holdout"]]
        if (got.correct, got.total) != (int(r["correct"]), int(r["total"])):
            return False
        if round(got.balanced, 3) != float(r["balanced"]) or round(got.macro_f1, 3) != float(r["macro_f1"]):
            return False
    return True


STUDY_MODELS = {"majority", "distance", "orientation", "both"}


@pytest.mark.parametrize("model", sorted(STUDY_MODELS))
def test_the_studys_saved_scores_reproduce_on_its_own_positions(study_results, flight_results, model):
    """The README: every pooled and per-match score matched the study's on the
    study's own positions."""
    assert {r["model"] for r in saved_scores(study_results)} == STUDY_MODELS
    assert scores_agree(study_rows(study_results, flight_results), study_results, model)


@pytest.mark.parametrize("model", ["majority", "orientation"])
def test_the_models_without_the_net_distance_still_score_as_the_study_did(study_results, model):
    assert scores_agree(cli.read_rows(SHIPPED_TABLE), study_results, model)


@pytest.mark.parametrize("model", ["distance", "both"])
def test_the_models_using_the_net_distance_no_longer_score_as_the_study_did(study_results, model):
    """The README: 'the scores that use the net distance no longer equal the study's'."""
    assert not scores_agree(cli.read_rows(SHIPPED_TABLE), study_results, model)


def test_with_the_studys_own_positions_position_scored_the_readmes_count(study_results, flight_results):
    """The README: 'With the study's own positions, 20 missing, position scored 43/90'."""
    hit = re.search(r"With the study's own positions, (\d+) missing, position scored (\d+)/(\d+)", README.read_text(encoding="utf-8"))
    assert hit, "the README no longer states the study's own positions' score"
    rows = study_rows(study_results, flight_results)
    assert sum(r.lateral_position is None for r in rows) == int(hit.group(1))
    evaluation = classifier(PENALTY).evaluate(rows, "position")
    assert (evaluation.pooled.correct, evaluation.pooled.total) == (int(hit.group(2)), int(hit.group(3)))


# ----------------------------------------------------------------------------
# tools/export_reviewed.py: one frame's footpoint
# ----------------------------------------------------------------------------
#
# A synthetic camera, affine so every value can be worked by hand: court x is
# image x / 64 and court y is 60 - image y / 16, so the near baseline is image
# row 960 and depth is compressed four times against width, as an end camera
# compresses it. Powers of two, so a foot placed on a bound projects onto it
# exactly.

ACROSS = 64.0
DEEP = 16.0
ROW_ZERO = 60.0
METRES = [[1 / ACROSS, 0.0, 0.0], [0.0, -1 / DEEP, ROW_ZERO], [0.0, 0.0, 1.0]]
NET_Y = CourtModel().net_y

HEIGHT = 200.0
"""A setter's box height in the synthetic frames, a near player's size at 720p."""
WIDTH = 60.0
SURE = 0.9
"""A box or shoulder score well clear of every minimum."""
SETTER_AT = (4.0, 1.5)
"""The setter's foot in the ordinary frame: 4 m from the near team's left, 1.5 m short of the net."""


def shifted(columns: float) -> list[list[float]]:
    """``METRES`` for a camera whose image is moved ``columns`` px to the right."""
    return [[1 / ACROSS, 0.0, -columns / ACROSS], [0.0, -1 / DEEP, ROW_ZERO], [0.0, 0.0, 1.0]]


def box(
    lateral: float, short: float, height: float = HEIGHT, width: float = WIDTH, confidence: float = SURE
) -> list[float]:
    """A raw.json person box whose bottom-centre stands at (lateral, short) through ``METRES``."""
    foot_x = lateral * ACROSS
    foot_y = (ROW_ZERO - (NET_Y - short)) * DEEP
    return [foot_x - width / 2, foot_y - height, width, height, confidence, 0.0, 0.0]


def shoulders(x: float, y: float, left: float = SURE, right: float = SURE) -> list[list[float]]:
    """A study pose: shoulders first, midpoint (x, y), then two more joints."""
    return [[x - 10, y, left], [x + 10, y, right], [x - 12, y + 40, SURE], [x + 12, y + 40, SURE]]


def on(person: Sequence[float], dx: float = 0.0, dy: float = 0.0, **scores: float) -> list[list[float]]:
    """A pose whose shoulder midpoint sits on the box's shoulder row, moved by (dx, dy)."""
    x, y, w, h = person[:4]
    return shoulders(x + w / 2 + dx, y + export_reviewed.SHOULDER_ROW * h + dy, **scores)


def at(lateral: float, short: float):
    return pytest.approx((lateral, short), abs=1e-9)


@pytest.fixture
def any_cost(monkeypatch):
    """Lift the cost cutoff, so a refusal can only come from the filter under test."""
    monkeypatch.setattr(export_reviewed, "MAX_COST", math.inf)


@pytest.mark.parametrize("where", [SETTER_AT, (0.75, 6.25), (8.5, 0.25)])
def test_a_lone_setter_box_gives_its_foot_across_and_short_of_the_net(where):
    person = box(*where)
    assert export_reviewed.footpoint(on(person), [person], METRES) == at(*where)


def test_no_pose_or_no_box_gives_no_footpoint():
    person = box(*SETTER_AT)
    assert export_reviewed.footpoint(None, [person], METRES) is None
    assert export_reviewed.footpoint([], [person], METRES) is None
    assert export_reviewed.footpoint(on(person), [], METRES) is None


def test_a_foot_projecting_to_infinity_is_skipped_not_raised():
    person = box(*SETTER_AT)
    horizon = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
    assert export_reviewed.footpoint(on(person), [person], horizon) is None


# The rally_0044 case, worked by hand. The setter's box: foot (256, 840) ->
# (4.0 m, 1.5 m short), height 200, top row 640, shoulder row 640 + 47 = 687,
# shoulder band rows 648-744. A far-side blocker's box: foot (256, 808) ->
# 0.5 m past the net, height 190, top row 618, shoulder row 662.65, band
# 625.6-716.8. The setter's shoulders at row 662.65 lie in both bands and on
# the blocker's row, 24.35 px off the setter's.
SETTER = box(4.0, 1.5)
BLOCKER = box(4.0, -0.5, height=190.0)
SHOULDERS_ON_THE_BLOCKER = on(BLOCKER)


def test_the_blocker_matches_the_setters_shoulders_better_than_his_own_box(monkeypatch):
    """Precondition of the next tests: with the net bound lifted the blocker wins."""
    monkeypatch.setattr(export_reviewed, "MIN_NET_DISTANCE", -math.inf)
    assert export_reviewed.footpoint(SHOULDERS_ON_THE_BLOCKER, [SETTER, BLOCKER], METRES) == at(4.0, -0.5)
    assert export_reviewed.footpoint(SHOULDERS_ON_THE_BLOCKER, [BLOCKER, SETTER], METRES) == at(4.0, -0.5)


@pytest.mark.parametrize("boxes", [[SETTER, BLOCKER], [BLOCKER, SETTER]])
def test_a_far_side_box_matching_better_is_dropped_before_the_choice_so_the_setter_wins(boxes):
    """The docstring's correction: the bounds drop a candidate before the best
    match is chosen, so the setter's own box gives the frame."""
    assert export_reviewed.footpoint(SHOULDERS_ON_THE_BLOCKER, boxes, METRES) == at(4.0, 1.5)


def test_the_studys_order_would_have_lost_the_frame(monkeypatch):
    """Choose first, then bound: the best match without bounds is the blocker,
    whose foot lies outside the setter's half, so the frame gave nothing."""
    monkeypatch.setattr(export_reviewed, "MIN_NET_DISTANCE", -math.inf)
    chosen = export_reviewed.footpoint(SHOULDERS_ON_THE_BLOCKER, [SETTER, BLOCKER], METRES)
    monkeypatch.undo()
    lateral, short = chosen
    within = (
        export_reviewed.MIN_LATERAL <= lateral <= export_reviewed.MAX_LATERAL
        and export_reviewed.MIN_NET_DISTANCE <= short <= export_reviewed.MAX_NET_DISTANCE
    )
    assert not within
    assert export_reviewed.footpoint(SHOULDERS_ON_THE_BLOCKER, [SETTER, BLOCKER], METRES) is not None


# Two in-bounds boxes that both hold a pose on either one's shoulder row: box A
# foot (256, 840), top 640, row 687; box B foot (288, 848), 4.5 m and 2.0 m
# short, spans columns 250-326 with the margin and band rows 656-752.
NEAR_A = box(4.0, 1.5)
NEAR_B = box(4.5, 2.0)


@pytest.mark.parametrize("boxes", [[NEAR_A, NEAR_B], [NEAR_B, NEAR_A]])
@pytest.mark.parametrize("target, expected", [(NEAR_A, (4.0, 1.5)), (NEAR_B, (4.5, 2.0))])
def test_the_box_whose_shoulders_the_pose_sits_on_is_chosen_whatever_the_order(boxes, target, expected):
    assert export_reviewed.footpoint(on(target), boxes, METRES) == at(*expected)


# Two boxes the same height and top, centred 16 px either side of the pose: the
# same geometric match, feet 3.75 m and 4.25 m across.
LEFT_OF_POSE = (3.75, 1.5)
RIGHT_OF_POSE = (4.25, 1.5)


@pytest.mark.parametrize("sure_one, expected", [("left", LEFT_OF_POSE), ("right", RIGHT_OF_POSE)])
def test_between_equal_matches_the_more_confident_box_wins(sure_one, expected):
    left = box(*LEFT_OF_POSE, confidence=SURE if sure_one == "left" else 0.5)
    right = box(*RIGHT_OF_POSE, confidence=SURE if sure_one == "right" else 0.5)
    pose = on(box(4.0, 1.5))
    assert export_reviewed.footpoint(pose, [left, right], METRES) == at(*expected)
    assert export_reviewed.footpoint(pose, [right, left], METRES) == at(*expected)


def test_a_box_exactly_the_minimum_height_is_a_candidate():
    person = box(*SETTER_AT, height=export_reviewed.MIN_BOX_HEIGHT)
    assert export_reviewed.footpoint(on(person), [person], METRES) == at(*SETTER_AT)


def test_a_box_under_the_minimum_height_is_not(any_cost):
    person = box(*SETTER_AT, height=export_reviewed.MIN_BOX_HEIGHT - 1)
    assert export_reviewed.footpoint(on(person), [person], METRES) is None


def test_a_box_exactly_the_minimum_confidence_is_a_candidate():
    person = box(*SETTER_AT, confidence=export_reviewed.MIN_BOX_CONFIDENCE)
    assert export_reviewed.footpoint(on(person), [person], METRES) == at(*SETTER_AT)


def test_a_box_under_the_minimum_confidence_is_not(any_cost):
    person = box(*SETTER_AT, confidence=export_reviewed.MIN_BOX_CONFIDENCE - 0.01)
    assert export_reviewed.footpoint(on(person), [person], METRES) is None


@pytest.mark.parametrize("side", [-1, 1])
def test_shoulders_just_inside_the_horizontal_margin_are_held(side):
    person = box(*SETTER_AT)
    dx = side * (WIDTH / 2 + export_reviewed.BOX_MARGIN)
    assert export_reviewed.footpoint(on(person, dx=dx), [person], METRES) == at(*SETTER_AT)


@pytest.mark.parametrize("side", [-1, 1])
def test_shoulders_past_the_horizontal_margin_are_not(any_cost, side):
    person = box(*SETTER_AT)
    dx = side * (WIDTH / 2 + export_reviewed.BOX_MARGIN + 1)
    assert export_reviewed.footpoint(on(person, dx=dx), [person], METRES) is None


def at_row(person: Sequence[float], fraction: float, step: float = 0.0) -> list[list[float]]:
    """A pose centred across the box, ``fraction`` of its height below its top, plus ``step`` rows."""
    x, y, w, h = person[:4]
    return shoulders(x + w / 2, y + fraction * h + step)


@pytest.mark.parametrize("edge", [0, 1])
def test_shoulders_on_either_edge_of_the_shoulder_band_are_held(edge):
    person = box(*SETTER_AT)
    pose = at_row(person, export_reviewed.SHOULDER_BAND[edge])
    assert export_reviewed.footpoint(pose, [person], METRES) == at(*SETTER_AT)


@pytest.mark.parametrize("edge, step", [(0, -1), (1, 1)])
def test_shoulders_outside_the_shoulder_band_are_not(any_cost, edge, step):
    person = box(*SETTER_AT)
    pose = at_row(person, export_reviewed.SHOULDER_BAND[edge], step)
    assert export_reviewed.footpoint(pose, [person], METRES) is None


def bounds() -> list[tuple[float, float]]:
    e = export_reviewed
    return [
        (e.MIN_LATERAL, SETTER_AT[1]), (e.MAX_LATERAL, SETTER_AT[1]),
        (SETTER_AT[0], e.MIN_NET_DISTANCE), (SETTER_AT[0], e.MAX_NET_DISTANCE),
    ]


@pytest.mark.parametrize("index", range(4))
def test_a_foot_on_a_court_bound_is_held(index):
    where = bounds()[index]
    person = box(*where)
    assert export_reviewed.footpoint(on(person), [person], METRES) == at(*where)


# One pixel past each bound, outward: across 1/64 m, in depth 1/16 m.
OUTWARD = [(-1 / ACROSS, 0.0), (1 / ACROSS, 0.0), (0.0, -1 / DEEP), (0.0, 1 / DEEP)]


@pytest.mark.parametrize("index", range(4))
def test_a_foot_past_a_court_bound_is_dropped(any_cost, index):
    lateral, short = bounds()[index]
    step_across, step_short = OUTWARD[index]
    person = box(lateral + step_across, short + step_short)
    assert export_reviewed.footpoint(on(person), [person], METRES) is None


def test_a_far_side_foot_is_dropped_even_alone(any_cost):
    person = box(4.0, -0.5)
    assert export_reviewed.footpoint(on(person), [person], METRES) is None


# Shoulders a pixel inside the margin's corner and the band's foot: a
# candidate, but about as poor a match as a box can hold.
def worst_pose(person: Sequence[float]) -> list[list[float]]:
    x, y, w, h = person[:4]
    return shoulders(x + w + export_reviewed.BOX_MARGIN - 1, y + export_reviewed.SHOULDER_BAND[1] * h - 1)


def test_a_candidate_matching_too_poorly_is_refused_by_the_cost_cutoff():
    person = box(*SETTER_AT)
    assert export_reviewed.footpoint(worst_pose(person), [person], METRES) is None


def test_that_refusal_is_the_cost_cutoff_s(any_cost):
    person = box(*SETTER_AT)
    assert export_reviewed.footpoint(worst_pose(person), [person], METRES) == at(*SETTER_AT)


@pytest.mark.parametrize("which", ["left", "right"])
def test_a_shoulder_scoring_exactly_the_minimum_is_used(which):
    person = box(*SETTER_AT)
    pose = on(person, **{which: export_reviewed.MIN_SHOULDER_SCORE})
    assert export_reviewed.footpoint(pose, [person], METRES) == at(*SETTER_AT)


@pytest.mark.parametrize("which", ["left", "right"])
def test_either_shoulder_scoring_under_the_minimum_loses_the_frame(which):
    person = box(*SETTER_AT)
    pose = on(person, **{which: export_reviewed.MIN_SHOULDER_SCORE - 0.01})
    assert export_reviewed.footpoint(pose, [person], METRES) is None


# ----------------------------------------------------------------------------
# tools/export_reviewed.py: the setter's position over the window
# ----------------------------------------------------------------------------

CONTACT = 200
POSE_FRAMES = 30
"""The length of a synthetic pose file; its last entry is frame -1."""
WINDOW = range(export_reviewed.WINDOW_START, export_reviewed.WINDOW_END + 1)


@pytest.fixture
def export_root(tmp_path, monkeypatch) -> Path:
    """Point every path the tool reads or writes under a temporary root."""
    for name, relative in [
        ("STUDY", "study/measurements.csv"),
        ("METADATA", "study/metadata.json"),
        ("REVIEW", "review/review.csv"),
        ("POSES", "poses"),
        ("DERIVED", "derived"),
        ("TABLE", "corpus/reviewed_features.csv"),
    ]:
        path = tmp_path / relative
        (path if name in ("POSES", "DERIVED") else path.parent).mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(export_reviewed, name, path)
    monkeypatch.setattr(export_reviewed, "ROOT", tmp_path)
    return tmp_path


STUDY_NAME = "study/measurements.csv"
METADATA_NAME = "study/metadata.json"
REVIEW_NAME = "review/review.csv"
TABLE_NAME = "corpus/reviewed_features.csv"


def pose_list(poses: dict[int, object]) -> list[object]:
    """A pose file's entries, ``poses`` keyed by frame offset from the contact."""
    entries: list[object] = [None] * POSE_FRAMES
    for offset, pose in poses.items():
        entries[POSE_FRAMES + offset] = pose
    return entries


def write_frames(
    clip: str,
    review_id: str,
    feet: dict[int, tuple[float, float]],
    contact: int = CONTACT,
    yolo: Optional[dict[int, object]] = None,
    retry: Optional[dict[int, object]] = None,
) -> None:
    """The setter's box at each offset in ``feet``, and his pose on it from YOLO
    unless ``yolo`` and ``retry`` say otherwise."""
    people = {str(contact + o): [box(*where)] for o, where in feet.items()}
    if yolo is None and retry is None:
        yolo = {o: on(box(*where)) for o, where in feet.items()}
    raw = export_reviewed.DERIVED / clip / "raw.json"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(json.dumps({"people": people}))
    (export_reviewed.POSES / f"{review_id}-yolo.json").write_text(json.dumps(pose_list(yolo or {})))
    (export_reviewed.POSES / f"{review_id}-retry.json").write_text(
        json.dumps({"points": pose_list(retry or {}), "frames": []})
    )


def position(clip: str = "m/rally_0001", review_id: str = "L01", contact: Optional[int] = CONTACT):
    return export_reviewed.setter_position(clip, review_id, contact, METRES)


def test_a_pose_file_s_last_entry_is_the_frame_before_the_contact():
    entries = ["a", "b", "c"]
    assert export_reviewed._pose_at(entries, -1) == "c"
    assert export_reviewed._pose_at(entries, -3) == "a"
    assert export_reviewed._pose_at(entries, -4) is None
    assert export_reviewed._pose_at(entries, 0) is None


def test_the_setter_standing_still_through_the_window_is_his_position(export_root):
    write_frames("m/rally_0001", "L01", {o: SETTER_AT for o in WINDOW})
    assert position() == at(*SETTER_AT)


def test_the_position_is_the_per_axis_median_of_the_footpoints(export_root):
    """(1, 1), (2, 5), (9, 3): the medians (2, 3) are no single footpoint."""
    write_frames("m/rally_0001", "L01", {-17: (1.0, 1.0), -14: (2.0, 5.0), -10: (9.0, 3.0)})
    assert position() == at(2.0, 3.0)


def test_an_even_count_of_footpoints_takes_the_mean_of_the_middle_two(export_root):
    write_frames("m/rally_0001", "L01", {-17: (1.0, 1.0), -15: (2.0, 5.0), -12: (9.0, 3.0), -10: (3.0, 4.0)})
    assert position() == at(2.5, 3.5)


def frames_at(offsets) -> dict[int, tuple[float, float]]:
    return {o: SETTER_AT for o in offsets}


def test_min_footpoints_frames_are_enough(export_root):
    offsets = list(WINDOW)[: export_reviewed.MIN_FOOTPOINTS]
    write_frames("m/rally_0001", "L01", frames_at(offsets))
    assert position() == at(*SETTER_AT)


def test_one_footpoint_fewer_is_no_position(export_root):
    offsets = list(WINDOW)[: export_reviewed.MIN_FOOTPOINTS - 1]
    write_frames("m/rally_0001", "L01", frames_at(offsets))
    assert position() is None


@pytest.mark.parametrize("end, outside", [(export_reviewed.WINDOW_START, -1), (export_reviewed.WINDOW_END, 1)])
def test_each_end_of_the_window_counts_and_the_frame_beyond_it_does_not(export_root, end, outside):
    """The other frames given are the two inside next to the end, so the end
    frame is the one that makes MIN_FOOTPOINTS."""
    inner = [end - 2 * outside, end - outside]
    assert export_reviewed.MIN_FOOTPOINTS == len(inner) + 1
    write_frames("m/rally_0001", "L01", frames_at(inner + [end]))
    assert position() == at(*SETTER_AT)
    write_frames("m/rally_0001", "L01", frames_at(inner + [end + outside]))
    assert position() is None


def test_the_boxes_are_read_at_the_contact_plus_the_offset(export_root):
    """Boxes and poses on every other frame: one frame out of step, no pose
    has a box."""
    write_frames("m/rally_0001", "L01", frames_at(list(WINDOW)[::2]))
    assert position() == at(*SETTER_AT)
    assert position(contact=CONTACT - 1) is None


@pytest.mark.parametrize("absent", [None, []])
def test_where_yolo_has_no_pose_the_retry_s_is_used(export_root, absent):
    offsets = list(WINDOW)[:3]
    pose = on(box(*SETTER_AT))
    write_frames("m/rally_0001", "L01", frames_at(offsets), yolo={o: absent for o in offsets}, retry={o: pose for o in offsets})
    assert position() == at(*SETTER_AT)


def test_where_yolo_has_a_pose_the_retry_is_not_read(export_root):
    """'its MediaPipe retry where YOLO has none': a YOLO pose with a weak
    shoulder loses the frame even when the retry has a good one."""
    offsets = list(WINDOW)[:3]
    good = on(box(*SETTER_AT))
    weak = on(box(*SETTER_AT), left=export_reviewed.MIN_SHOULDER_SCORE / 2)
    write_frames("m/rally_0001", "L01", frames_at(offsets), yolo={o: weak for o in offsets}, retry={o: good for o in offsets})
    assert position() is None


def test_yolo_s_pose_wins_over_the_retry_s_where_both_have_one(export_root):
    """The retry's pose sits on another candidate; YOLO's on the setter."""
    offsets = list(WINDOW)[:3]
    other = (4.5, 2.0)
    people = {str(CONTACT + o): [box(*SETTER_AT), box(*other)] for o in offsets}
    write_frames("m/rally_0001", "L01", {}, yolo={o: on(box(*SETTER_AT)) for o in offsets}, retry={o: on(box(*other)) for o in offsets})
    (export_reviewed.DERIVED / "m/rally_0001" / "raw.json").write_text(json.dumps({"people": people}))
    assert position() == at(*SETTER_AT)


@pytest.mark.parametrize("missing", ["raw", "yolo", "retry"])
def test_a_missing_file_is_no_position(export_root, missing):
    write_frames("m/rally_0001", "L01", frames_at(WINDOW))
    path = {
        "raw": export_reviewed.DERIVED / "m/rally_0001" / "raw.json",
        "yolo": export_reviewed.POSES / "L01-yolo.json",
        "retry": export_reviewed.POSES / "L01-retry.json",
    }[missing]
    path.unlink()
    assert position() is None


def test_no_reviewed_contact_is_no_position(export_root):
    write_frames("m/rally_0001", "L01", frames_at(WINDOW))
    assert position(contact=None) is None


# ----------------------------------------------------------------------------
# tools/export_reviewed.py: a match's transform
# ----------------------------------------------------------------------------


def write_calibration(match: str, rally: str, transform: Optional[list[list[float]]]) -> None:
    path = export_reviewed.DERIVED / match / rally / "dataset.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"calibration": None if transform is None else {"transform": transform}}))


SPREAD = 3.0
"""The medoid's shift from the first clip's camera, in pixels."""


def drifting_match(match: str, last_shift: float) -> None:
    """Three calibrated clips with cameras shifted 0, SPREAD and ``last_shift``
    px: the median corners are the middle clip's, which drifts 0 from them, and
    the last clip drifts ``last_shift - SPREAD``."""
    write_calibration(match, "rally_0001", shifted(0.0))
    write_calibration(match, "rally_0002", shifted(SPREAD))
    write_calibration(match, "rally_0003", shifted(last_shift))


def test_a_fixed_camera_lends_its_medoid_clip_s_transform(export_root):
    drifting_match("m", SPREAD + export_reviewed.MAX_CAMERA_DRIFT)
    assert export_reviewed.match_transform("m") == ("rally_0002", shifted(SPREAD))


def test_one_clip_drifting_past_the_limit_lends_nothing(export_root):
    drifting_match("m", SPREAD + export_reviewed.MAX_CAMERA_DRIFT + 1)
    assert export_reviewed.match_transform("m") is None


def test_uncalibrated_and_singular_clips_neither_lend_nor_count(export_root):
    drifting_match("m", SPREAD + export_reviewed.MAX_CAMERA_DRIFT)
    write_calibration("m", "rally_0004", None)
    write_calibration("m", "rally_0005", [[0.0] * 3, [0.0] * 3, [0.0] * 3])
    assert export_reviewed.match_transform("m") == ("rally_0002", shifted(SPREAD))


def test_a_match_with_no_calibrated_clip_lends_nothing(export_root):
    write_calibration("m", "rally_0001", None)
    assert export_reviewed.match_transform("m") is None
    assert export_reviewed.match_transform("no-such-match") is None


@pytest.mark.parametrize("first_shift, second_shift", [(SPREAD, 0.0), (0.0, SPREAD)])
def test_a_medoid_tie_goes_to_the_first_clip_in_name_order(export_root, first_shift, second_shift):
    """Two clips: the median lies halfway, both drift alike, and the docstring
    says the first clip in name order lends, whichever camera it has."""
    write_calibration("m", "rally_0002", shifted(second_shift))
    write_calibration("m", "rally_0001", shifted(first_shift))
    assert export_reviewed.match_transform("m") == ("rally_0001", shifted(first_shift))


def test_one_calibrated_clip_is_its_own_medoid(export_root):
    write_calibration("m", "rally_0007", shifted(40.0))
    assert export_reviewed.match_transform("m") == ("rally_0007", shifted(40.0))


# ----------------------------------------------------------------------------
# tools/export_reviewed.py: the table
# ----------------------------------------------------------------------------

MEASUREMENT_COLUMNS = ("id", "clip", "match", "direction", "ms", "source", "distance_m", "angle_deg")
CUT, SRC = export_reviewed.CUTOFF_MS, export_reviewed.SOURCE


def measurement(
    id_: str, clip: str, direction: str = MIDDLE, ms: str = CUT, source: str = SRC,
    distance: str = "99", angle: str = "10",
) -> dict[str, str]:
    return {
        "id": id_, "clip": clip, "match": "STUDY NAME", "direction": direction,
        "ms": ms, "source": source, "distance_m": distance, "angle_deg": angle,
    }


def write_study(
    rows: Sequence[dict[str, str]],
    transforms: Optional[dict[str, Optional[list[list[float]]]]] = None,
    contacts: Optional[dict[str, int]] = None,
) -> None:
    """The study's measurements, metadata and review. Every clip gets ``METRES``
    and ``CONTACT`` unless told otherwise; a transform of None writes H null, and
    a clip left out of ``transforms`` or ``contacts`` given as such is absent."""
    with export_reviewed.STUDY.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MEASUREMENT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    clips = sorted({r["clip"] for r in rows})
    ids = {r["clip"]: r["id"] for r in rows}
    transforms = {c: METRES for c in clips} if transforms is None else transforms
    contacts = {c: CONTACT for c in clips} if contacts is None else contacts
    export_reviewed.METADATA.write_text(json.dumps([
        {"id": ids.get(c, "?"), "clip": c, "H": h, "distance": 0, "valid": []} for c, h in transforms.items()
    ]))
    with export_reviewed.REVIEW.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("id", "match", "clip_id", "frame", "decision"))
        writer.writeheader()
        for c, frame in contacts.items():
            writer.writerow({"id": ids.get(c, "?"), "match": "STUDY NAME", "clip_id": c, "frame": frame, "decision": "?"})


def read_table(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def exported(path: Path) -> dict[str, dict[str, str]]:
    return {r["clip_id"]: r for r in read_table(path)}


def test_the_columns_in_order():
    assert export_reviewed.COLUMNS == (
        "clip_id", "match_id", "review_id", "direction", "net_distance", "lateral_position",
        "position_source", "shoulder_angle", "contact_frame",
    )


def test_a_measured_position_is_written_net_distance_then_lateral_from_the_clip_s_own_transform(export_root, capsys):
    write_study([measurement("L01", "m/rally_0001", LEFT, angle="-20.5")])
    write_frames("m/rally_0001", "L01", frames_at(WINDOW))
    assert export_reviewed.main() == 0
    written = read_table(export_reviewed.TABLE)
    assert written == [{
        "clip_id": "m/rally_0001", "match_id": "m", "review_id": "L01", "direction": LEFT,
        "net_distance": "1.500", "lateral_position": "4.000", "position_source": "own",
        "shoulder_angle": "-20.5", "contact_frame": str(CONTACT),
    }]
    assert f"wrote 1 row(s) to {TABLE_NAME}" in capsys.readouterr().out


def test_the_study_s_own_net_distance_is_not_written(export_root):
    """The net distance is measured here; the study's distance_m, even one that
    is not a number, reaches nothing."""
    write_study([measurement("L01", "m/rally_0001", distance="n/a")])
    write_frames("m/rally_0001", "L01", frames_at(WINDOW))
    assert export_reviewed.main() == 0
    assert exported(export_reviewed.TABLE)["m/rally_0001"]["net_distance"] == "1.500"


def test_only_the_primary_cutoff_and_estimator_are_exported(export_root):
    write_study([
        measurement("L01", "m/rally_0002", angle="1"),
        measurement("L01", "m/rally_0002", ms="300", angle="9"),
        measurement("L01", "m/rally_0002", source="mp", angle="8"),
        measurement("R01", "m/rally_0001", RIGHT, angle="45"),
    ])
    assert export_reviewed.main() == 0
    assert [(r["clip_id"], r["shoulder_angle"]) for r in read_table(export_reviewed.TABLE)] == [
        ("m/rally_0001", "45"), ("m/rally_0002", "1"),
    ]


def test_rows_are_sorted_by_clip_and_take_the_match_from_it(export_root):
    write_study([measurement("M02", "zz/rally_0001"), measurement("M01", "aa/rally_0010"), measurement("M03", "aa/rally_0002")])
    export_reviewed.main()
    assert [(r["clip_id"], r["match_id"]) for r in read_table(export_reviewed.TABLE)] == [
        ("aa/rally_0002", "aa"), ("aa/rally_0010", "aa"), ("zz/rally_0001", "zz"),
    ]


@pytest.mark.parametrize("cell", ["", "nan", "inf", "-inf", "NaN"])
def test_a_missing_or_non_finite_angle_is_an_empty_cell(export_root, cell):
    write_study([measurement("L01", "m/rally_0001", angle=cell)])
    export_reviewed.main()
    assert exported(export_reviewed.TABLE)["m/rally_0001"]["shoulder_angle"] == ""


def test_the_contact_frame_column_carries_each_clip_s_review_frame(export_root):
    """The docstring: ``contact_frame`` is the review's set contact frame for the
    clip, empty when the review has none. Each clip gets a different frame, so a
    column filled from the wrong clip, or a constant, is told apart; the clip with
    no review row has no position either, so its empty cell is not a missing
    position read back."""
    write_study(
        [measurement("L01", "m/rally_0001"), measurement("M01", "m/rally_0002"), measurement("R01", "m/rally_0003")],
        contacts={"m/rally_0002": CONTACT + 7, "m/rally_0001": CONTACT},
    )
    write_frames("m/rally_0001", "L01", frames_at(WINDOW))
    assert export_reviewed.main() == 0
    written = exported(export_reviewed.TABLE)
    assert {clip: r["contact_frame"] for clip, r in written.items()} == {
        "m/rally_0001": str(CONTACT), "m/rally_0002": str(CONTACT + 7), "m/rally_0003": "",
    }


def test_a_review_row_for_a_clip_outside_the_study_adds_no_row(export_root):
    write_study([measurement("L01", "m/rally_0001")], contacts={"m/rally_0001": CONTACT, "m/rally_0099": CONTACT + 1})
    assert export_reviewed.main() == 0
    assert [r["clip_id"] for r in read_table(export_reviewed.TABLE)] == ["m/rally_0001"]


def test_every_shipped_row_carries_a_whole_contact_frame():
    """All 90 reviewed sets were watched at a contact frame, so none is empty."""
    frames = [r["contact_frame"] for r in shipped_records()]
    assert len(frames) == SHIPPED_ROWS
    assert all(re.fullmatch(r"\d+", f) for f in frames), frames


def test_the_module_docstring_says_what_the_contact_frame_is_and_what_it_is_not():
    """NFR-R7, and the caveat the evaluation leans on: the frame shares FR-3's
    ball detections, so it is not an independent reference."""
    doc = " ".join(export_reviewed.__doc__.split())
    assert "``contact_frame`` is the review's set contact frame" in doc
    assert "not a fully independent reference" in doc


def test_the_export_writes_finite_numbers_as_written():
    assert export_reviewed.number("1.500") == "1.500"
    assert export_reviewed.number("-0") == "-0"
    assert export_reviewed.number("nan") == ""


# A fixed-camera match "fix" with a calibrated clip rally_0009 lending METRES;
# a moving-camera match "moving" lending nothing.
def lending_matches() -> None:
    write_calibration("fix", "rally_0009", METRES)
    drifting_match("moving", SPREAD + export_reviewed.MAX_CAMERA_DRIFT + 1)


@pytest.mark.parametrize("in_metadata", [True, False])
def test_a_clip_without_its_own_transform_takes_its_fixed_match_s(export_root, in_metadata):
    lending_matches()
    write_study(
        [measurement("L01", "fix/rally_0001")],
        transforms={"fix/rally_0001": None} if in_metadata else {},
    )
    write_frames("fix/rally_0001", "L01", frames_at(WINDOW))
    assert export_reviewed.main() == 0
    written = exported(export_reviewed.TABLE)["fix/rally_0001"]
    assert (written["net_distance"], written["lateral_position"], written["position_source"]) == (
        "1.500", "4.000", "match rally_0009",
    )


def test_a_clip_s_own_transform_wins_over_its_match_s(export_root):
    """The clip's own camera is one metre (64 px) to the right of the lent one,
    so its own transform reads the same box one metre further left."""
    lending_matches()
    write_study([measurement("L01", "fix/rally_0001")], transforms={"fix/rally_0001": shifted(ACROSS)})
    write_frames("fix/rally_0001", "L01", frames_at(WINDOW))
    export_reviewed.main()
    written = exported(export_reviewed.TABLE)["fix/rally_0001"]
    assert (written["lateral_position"], written["position_source"]) == ("3.000", "own")


def test_a_clip_without_a_transform_in_a_moving_match_is_missing(export_root):
    lending_matches()
    write_study([measurement("L01", "moving/rally_0001")], transforms={"moving/rally_0001": None})
    write_frames("moving/rally_0001", "L01", frames_at(WINDOW))
    export_reviewed.main()
    written = exported(export_reviewed.TABLE)["moving/rally_0001"]
    assert (written["net_distance"], written["lateral_position"], written["position_source"]) == ("", "", "missing")


def test_a_lent_transform_with_too_few_footpoints_is_missing_not_match(export_root):
    lending_matches()
    write_study([measurement("L01", "fix/rally_0001")], transforms={"fix/rally_0001": None})
    write_frames("fix/rally_0001", "L01", frames_at(list(WINDOW)[: export_reviewed.MIN_FOOTPOINTS - 1]))
    export_reviewed.main()
    assert exported(export_reviewed.TABLE)["fix/rally_0001"]["position_source"] == "missing"


def test_a_clip_with_no_reviewed_contact_or_no_poses_is_missing(export_root):
    write_study(
        [measurement("L01", "m/rally_0001"), measurement("L02", "m/rally_0002")],
        contacts={"m/rally_0002": CONTACT},
    )
    write_frames("m/rally_0001", "L01", frames_at(WINDOW))
    export_reviewed.main()
    written = exported(export_reviewed.TABLE)
    assert written["m/rally_0001"]["position_source"] == "missing"
    assert written["m/rally_0002"]["position_source"] == "missing"
    assert written["m/rally_0002"]["net_distance"] == ""


def test_the_exported_table_reads_back_into_the_stage(export_root):
    write_study([measurement("L01", "m/rally_0001", LEFT, angle=""), measurement("M01", "m/rally_0002", angle="30")])
    write_frames("m/rally_0001", "L01", frames_at(WINDOW))
    export_reviewed.main()
    assert cli.read_rows(export_reviewed.TABLE) == [
        FeatureRow("m/rally_0001", "m", LEFT, 1.5, None, 4.0),
        FeatureRow("m/rally_0002", "m", MIDDLE, None, 30.0, None),
    ]


def test_the_export_overwrites_an_existing_table(export_root):
    export_reviewed.TABLE.write_text("stale\n")
    write_study([measurement("L01", "m/rally_0001")])
    export_reviewed.main()
    assert "stale" not in export_reviewed.TABLE.read_text()


PREVIOUS = "the previous table\n"


def refused(capsys) -> str:
    """Run the export expecting a refusal; return what it printed."""
    assert export_reviewed.main() == 1
    printed = capsys.readouterr().out
    assert "wrote" not in printed
    assert export_reviewed.TABLE.read_text() == PREVIOUS
    return printed


def test_an_angle_that_is_not_a_number_is_refused_naming_the_study_and_leaving_the_table(export_root, capsys):
    """The bad row sorts last, so a tool writing as it read would already have
    truncated the table."""
    export_reviewed.TABLE.write_text(PREVIOUS)
    write_study([measurement("L01", "a/rally_0001"), measurement("M01", "z/rally_0009", angle="north")])
    printed = refused(capsys)
    assert f"error: {STUDY_NAME} holds a cell that is not a number:" in printed
    assert "north" in printed


def test_a_bad_cell_outside_the_cutoff_does_not_stop_the_export(export_root):
    write_study([measurement("L01", "m/rally_0001"), measurement("L01", "m/rally_0001", ms="300", angle="n/a")])
    assert export_reviewed.main() == 0
    assert len(read_table(export_reviewed.TABLE)) == 1


@pytest.mark.parametrize("content", [None, "not json", json.dumps([{"clip": "m/rally_0001"}]), json.dumps({"m": 1})])
def test_unreadable_metadata_is_refused_naming_it_and_leaving_the_table(export_root, capsys, content):
    export_reviewed.TABLE.write_text(PREVIOUS)
    write_study([measurement("L01", "m/rally_0001")])
    if content is None:
        export_reviewed.METADATA.unlink()
    else:
        export_reviewed.METADATA.write_text(content)
    assert f"error: {METADATA_NAME} cannot be read:" in refused(capsys)


@pytest.mark.parametrize("frame", ["two hundred", "200.5", ""])
def test_a_review_frame_that_is_not_a_whole_number_is_refused_naming_the_review(export_root, capsys, frame):
    export_reviewed.TABLE.write_text(PREVIOUS)
    write_study([measurement("L01", "m/rally_0001")])
    export_reviewed.REVIEW.write_text(f"id,clip_id,frame\nL01,m/rally_0001,{frame}\n")
    assert f"error: {REVIEW_NAME} cannot be read:" in refused(capsys)


def test_a_missing_review_is_refused_naming_it(export_root, capsys):
    export_reviewed.TABLE.write_text(PREVIOUS)
    write_study([measurement("L01", "m/rally_0001")])
    export_reviewed.REVIEW.unlink()
    assert f"error: {REVIEW_NAME} cannot be read:" in refused(capsys)


@pytest.mark.parametrize("column", ["clip_id", "frame"])
def test_a_review_without_a_column_is_refused_naming_the_review_and_the_column(export_root, capsys, column):
    export_reviewed.TABLE.write_text(PREVIOUS)
    write_study([measurement("L01", "m/rally_0001")])
    kept = [c for c in ("id", "clip_id", "frame") if c != column]
    values = {"id": "L01", "clip_id": "m/rally_0001", "frame": str(CONTACT)}
    export_reviewed.REVIEW.write_text(",".join(kept) + "\n" + ",".join(values[c] for c in kept) + "\n")
    printed = refused(capsys)
    assert f"error: {REVIEW_NAME} cannot be read:" in printed
    assert repr(column) in printed


def test_a_missing_study_file_is_refused_naming_it(export_root, capsys):
    export_reviewed.TABLE.write_text(PREVIOUS)
    write_study([measurement("L01", "m/rally_0001")])
    export_reviewed.STUDY.unlink()
    assert f"error: {STUDY_NAME} cannot be read:" in refused(capsys)


def write_study_without(column: str, rows: Sequence[dict[str, str]]) -> None:
    """Write the study with every other file in place, then drop one column."""
    write_study(rows)
    kept = [c for c in MEASUREMENT_COLUMNS if c != column]
    with export_reviewed.STUDY.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=kept, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("column", ["ms", "source", "clip", "id", "direction", "angle_deg"])
def test_a_study_without_a_column_it_reads_is_refused_naming_the_study_and_the_column(export_root, capsys, column):
    export_reviewed.TABLE.write_text(PREVIOUS)
    write_study_without(column, [measurement("L01", "m/rally_0001")])
    printed = refused(capsys)
    assert f"error: {STUDY_NAME} cannot be read:" in printed
    assert repr(column) in printed


def test_a_study_without_the_distance_column_is_still_exported(export_root):
    """The study's distance_m is no longer read, so its absence refuses nothing."""
    write_study_without("distance_m", [measurement("L01", "m/rally_0001")])
    assert export_reviewed.main() == 0


def test_a_column_missing_only_matters_once_a_row_is_kept(export_root):
    """No row at the cutoff: nothing reads the angle, so a study without it
    writes an empty table rather than refusing."""
    write_study_without("angle_deg", [measurement("L01", "m/rally_0001", ms="300")])
    assert export_reviewed.main() == 0
    assert read_table(export_reviewed.TABLE) == []


# Each JSON file the position reads, the bad contents it is given, and the
# path the message names relative to the root.
POSITION_FILES = {
    "raw": ("derived/m/rally_0001/raw.json", "people"),
    "yolo": ("poses/L01-yolo.json", None),
    "retry": ("poses/L01-retry.json", "points"),
}


def bad_json_cases():
    for name, (_, key) in POSITION_FILES.items():
        yield name, "not json"
        if key is not None:
            yield name, json.dumps({"other": []})
            yield name, json.dumps([1, 2])


@pytest.mark.parametrize("name, content", list(bad_json_cases()))
def test_a_malformed_position_file_is_refused_naming_it(export_root, capsys, name, content):
    export_reviewed.TABLE.write_text(PREVIOUS)
    write_study([measurement("L01", "m/rally_0001")])
    write_frames("m/rally_0001", "L01", frames_at(WINDOW))
    relative, _ = POSITION_FILES[name]
    (export_root / relative).write_text(content)
    printed = refused(capsys)
    assert f"error: {relative} cannot be read:" in printed
    for other, (path, _) in POSITION_FILES.items():
        if other != name:
            assert path not in printed


@pytest.mark.parametrize("content", ["not json", json.dumps({"calibration": {"confidence": 0.8}})])
def test_a_malformed_dataset_file_in_a_match_is_refused_naming_it(export_root, capsys, content):
    """A lending match's dataset.json that will not parse, or a calibration
    without its transform, is named rather than skipped."""
    export_reviewed.TABLE.write_text(PREVIOUS)
    write_calibration("m", "rally_0009", METRES)
    bad = export_reviewed.DERIVED / "m" / "rally_0005" / "dataset.json"
    bad.parent.mkdir(parents=True)
    bad.write_text(content)
    write_study([measurement("L01", "m/rally_0001")])
    printed = refused(capsys)
    assert "error: derived/m/rally_0005/dataset.json cannot be read:" in printed
    assert "rally_0009" not in printed


def test_a_dataset_file_holding_a_list_is_refused_as_not_a_json_object(export_root, capsys):
    export_reviewed.TABLE.write_text(PREVIOUS)
    write_calibration("m", "rally_0009", METRES)
    bad = export_reviewed.DERIVED / "m" / "rally_0005" / "dataset.json"
    bad.parent.mkdir(parents=True)
    bad.write_text(json.dumps([{"calibration": {"transform": METRES}}]))
    write_study([measurement("L01", "m/rally_0001")])
    printed = refused(capsys)
    assert "error: derived/m/rally_0005/dataset.json cannot be read: not a JSON object" in printed
    assert "rally_0009" not in printed


# ----------------------------------------------------------------------------
# tools/export_reviewed.py against the study's files
# ----------------------------------------------------------------------------


@pytest.fixture
def study_files(study_results) -> None:
    """The study's metadata, review, poses and the corpus's derived files, all
    gitignored; absent on a fresh clone."""
    e = export_reviewed
    if not (e.METADATA.exists() and e.REVIEW.exists() and e.POSES.is_dir() and e.DERIVED.is_dir()):
        pytest.skip("the study's metadata, review, poses or derived files are not in this working copy")


def test_the_shipped_table_is_what_the_export_writes(study_files, tmp_path, monkeypatch):
    monkeypatch.setattr(export_reviewed, "ROOT", tmp_path)
    monkeypatch.setattr(export_reviewed, "TABLE", tmp_path / "out.csv")
    assert export_reviewed.main() == 0
    assert (tmp_path / "out.csv").read_text() == SHIPPED_TABLE.read_text()


# The docstring: "Bounds first leaves 67 of the study's 70 positions identical
# and 3 within 0.074 m, and adds 3", against the flight-90 study's positions.
STUDY_POSITIONS, STUDY_IDENTICAL, STUDY_MOVED, STUDY_MOVED_AT_MOST, ORDER_ADDS = 70, 67, 3, 0.074, 3
WRITTEN_TO = 0.0005
"""Half the last place the table writes, so two values written alike are identical."""


def test_the_correction_keeps_the_studys_positions_and_adds_three(study_files, flight_results):
    with flight_results.open(newline="") as handle:
        flight = {r["clip"]: r for r in csv.DictReader(handle) if r["ms"] == export_reviewed.CUTOFF_MS}
    had = [r for r in shipped_records() if flight[r["clip_id"]]["court_x"] != ""]
    assert len(had) == STUDY_POSITIONS
    moved = [
        max(
            abs(float(r["lateral_position"]) - float(flight[r["clip_id"]]["court_x"])),
            abs(float(r["net_distance"]) - float(flight[r["clip_id"]]["net_distance"])),
        )
        for r in had
    ]
    assert sum(m < WRITTEN_TO for m in moved) == STUDY_IDENTICAL
    assert sum(m >= WRITTEN_TO for m in moved) == STUDY_MOVED
    assert max(moved) <= STUDY_MOVED_AT_MOST + WRITTEN_TO
    added = [r for r in shipped_records() if flight[r["clip_id"]]["court_x"] == "" and r["position_source"] == "own"]
    assert len(added) == ORDER_ADDS


# The docstring: "the 6 clips that took one", and which matches lend.
CLIPS_TAKING_A_TRANSFORM = 6
LENDING = {"jpn-oma-asia2026": True, "usa-bul-vnl2026": True, "usa-bra-vnl2026": False}


def test_exactly_the_fixed_camera_matches_lend(study_files):
    for match, lends in LENDING.items():
        assert (export_reviewed.match_transform(match) is not None) == lends, match


def test_six_study_clips_take_their_match_s_transform(study_files):
    own = {m["clip"] for m in json.loads(export_reviewed.METADATA.read_text()) if m["H"] is not None}
    without = [r for r in shipped_records() if r["clip_id"] not in own]
    assert len(without) == CLIPS_TAKING_A_TRANSFORM
    assert all(LENDING[r["match_id"]] for r in without)
    assert all(r["position_source"] != "own" for r in without)


def corner_pixel(transform: Sequence[Sequence[float]], court_x: float, court_y: float) -> tuple[float, float]:
    """The image point a court point comes from, solved by Cramer's rule on the
    two linear equations the transform gives, not by inverting it."""
    (a, b, c), (d, e, f), (g, h, i) = transform
    m = [[a - court_x * g, b - court_x * h], [d - court_y * g, e - court_y * h]]
    r = [court_x * i - c, court_y * i - f]
    det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    return ((r[0] * m[1][1] - m[0][1] * r[1]) / det, (m[0][0] * r[1] - r[0] * m[1][0]) / det)


def drifts(match: str) -> list[float]:
    """Every calibrated clip's largest corner distance from the match's median corners."""
    transforms = []
    for path in sorted((export_reviewed.DERIVED / match).glob("rally_*/dataset.json")):
        calibration = json.loads(path.read_text()).get("calibration")
        if calibration:
            transforms.append(calibration["transform"])
    corners = [[corner_pixel(t, x, y) for x, y in export_reviewed.CORNERS] for t in transforms]
    median = [
        (statistics.median(c[k][0] for c in corners), statistics.median(c[k][1] for c in corners))
        for k in range(len(export_reviewed.CORNERS))
    ]
    return [max(math.dist(p, m) for p, m in zip(c, median)) for c in corners]


# The docstring's measurement, 2026-12-19: Japan - Oman 5.4 px at most, USA -
# Bulgaria 4.8, USA - Brazil a median 14 and up to 50.
def test_the_measured_camera_drifts(study_files):
    assert round(max(drifts("jpn-oma-asia2026")), 1) == 5.4
    assert round(max(drifts("usa-bul-vnl2026")), 1) == 4.8
    brazil = drifts("usa-bra-vnl2026")
    assert round(statistics.median(brazil)) == 14
    assert round(max(brazil)) == 50


# ============================================================================
# The logistic estimator and the coach's rules (2026-12-20)
# ============================================================================
#
# The docstring's claims checked here: four keys read and validated when the
# stage is built; a class-balanced multinomial logistic regression on the
# ridge's inputs, fills, scaling and class weights, the weights penalised by
# half the penalty times their square, the intercepts not, LEFT's intercept
# fixed at zero; Newton's method stopped by the tolerance within the step
# limit or ClassifyError; probabilities the softmax of the outputs; ``blend``
# giving ``coach_weight`` to the rules where one fired; ``evaluate`` taking
# the rules per clip as plain data.

NEW_KEYS = (
    CONFIG_KEY_LOGISTIC_PENALTY,
    CONFIG_KEY_MAX_ITERATIONS,
    CONFIG_KEY_TOLERANCE,
    CONFIG_KEY_COACH_WEIGHT,
)

# The reference and the stage agree to this on every probability. The stage
# stops at a step under TOLERANCE (1e-10) and the reference at a gradient
# under REFERENCE_GRADIENT; both are far inside it, so a disagreement past it
# is a different objective, not a solver's rounding.
REFERENCE_TOLERANCE = 1e-7
REFERENCE_GRADIENT = 1e-11


def logistic_stage(**overrides: object) -> DirectionClassifier:
    """A stage with every key at the test values, overridden by key."""
    return DirectionClassifier(StubConfig(stub_values(**overrides)))


def without(key: str) -> dict[str, object]:
    """Every key but one."""
    values = stub_values()
    del values[key]
    return values


# ----------------------------------------------------------------------------
# 1. Construction: every new key read and validated when the stage is built
# ----------------------------------------------------------------------------


def test_the_estimators_are_the_ridge_and_the_logistic():
    assert ESTIMATORS == ("ridge", "logistic")


@pytest.mark.parametrize("key", NEW_KEYS)
def test_each_logistic_key_is_read_when_the_stage_is_built(key: str):
    with pytest.raises(ClassifyError, match=re.escape(f"{key} is not available: ") + ".*is not set"):
        DirectionClassifier(StubConfig(without(key)))


@pytest.mark.parametrize("key", NEW_KEYS)
def test_a_boolean_for_each_logistic_key_is_refused_naming_it(key: str):
    with pytest.raises(ClassifyError, match=re.escape(f"{key} must be a number, got True")):
        logistic_stage(**{key: True})


@pytest.mark.parametrize("key", NEW_KEYS)
@pytest.mark.parametrize("value", ["1", None, [1]])
def test_a_non_number_for_each_logistic_key_is_refused_naming_it(key: str, value: object):
    with pytest.raises(ClassifyError, match=re.escape(f"{key} must be a number, got {value!r}")):
        logistic_stage(**{key: value})


@pytest.mark.parametrize("key", NEW_KEYS)
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_a_non_finite_value_for_each_logistic_key_is_refused_naming_it(key: str, value: float):
    with pytest.raises(ClassifyError, match=re.escape(f"{key} must be a finite number ") + ".*" + re.escape(f"got {value!r}")):
        logistic_stage(**{key: value})


@pytest.mark.parametrize("key", [CONFIG_KEY_LOGISTIC_PENALTY, CONFIG_KEY_TOLERANCE, CONFIG_KEY_MAX_ITERATIONS])
@pytest.mark.parametrize("value", [0, 0.0, -1, -1e-12])
def test_the_penalty_tolerance_and_step_limit_must_be_above_zero(key: str, value: float):
    with pytest.raises(ClassifyError, match=re.escape(f"{key} must be a finite number above 0, got {value!r}")):
        logistic_stage(**{key: value})


@pytest.mark.parametrize("key", [CONFIG_KEY_LOGISTIC_PENALTY, CONFIG_KEY_TOLERANCE])
@pytest.mark.parametrize("value", [1e-12, 0.5, 3])
def test_any_positive_penalty_or_tolerance_is_accepted(key: str, value: float):
    assert isinstance(logistic_stage(**{key: value}), DirectionClassifier)


@pytest.mark.parametrize("value", [2.5, 0.5, 1.0001])
def test_a_fractional_step_limit_is_refused_naming_it(value: float):
    with pytest.raises(ClassifyError, match=re.escape(f"{CONFIG_KEY_MAX_ITERATIONS} must be a whole number, got {float(value)!r}")):
        logistic_stage(**{CONFIG_KEY_MAX_ITERATIONS: value})


@pytest.mark.parametrize("value", [1, 50, 3.0])
def test_a_whole_step_limit_is_accepted_even_written_as_a_float(value: float):
    assert isinstance(logistic_stage(**{CONFIG_KEY_MAX_ITERATIONS: value}), DirectionClassifier)


@pytest.mark.parametrize("value", [-0.1, -1, -1e-12])
def test_a_negative_coach_weight_is_refused_naming_it(value: float):
    with pytest.raises(ClassifyError, match=re.escape(f"{CONFIG_KEY_COACH_WEIGHT} must be a finite number of at least 0, got {value!r}")):
        logistic_stage(**{CONFIG_KEY_COACH_WEIGHT: value})


@pytest.mark.parametrize("value", [1.0000001, 1.5, 2])
def test_a_coach_weight_above_one_is_refused_naming_it(value: float):
    with pytest.raises(ClassifyError, match=re.escape(f"{CONFIG_KEY_COACH_WEIGHT} must be at most 1, got {float(value)!r}")):
        logistic_stage(**{CONFIG_KEY_COACH_WEIGHT: value})


@pytest.mark.parametrize("value", [0, 0.0, 0.3, 1, 1.0])
def test_a_coach_weight_from_zero_to_one_inclusive_is_accepted_and_kept(value: float):
    assert logistic_stage(**{CONFIG_KEY_COACH_WEIGHT: value}).coach_weight == value


def test_the_coach_weight_is_kept_as_a_float():
    assert isinstance(logistic_stage(**{CONFIG_KEY_COACH_WEIGHT: 1}).coach_weight, float)


# ----------------------------------------------------------------------------
# 2. Wiring faults raise, naming why
# ----------------------------------------------------------------------------


def test_an_unknown_estimator_is_refused_by_evaluate_naming_the_known_ones():
    with pytest.raises(ClassifyError, match=re.escape("unknown estimator 'svm'; known: ridge, logistic")):
        logistic_stage().evaluate(fit_rows(), "position", "svm")


def test_an_unknown_estimator_is_refused_by_fit_naming_the_known_ones():
    with pytest.raises(ClassifyError, match=re.escape("unknown estimator 'Logistic'; known: ridge, logistic")):
        logistic_stage().fit(fit_rows(), "position", "Logistic")


def test_the_logistic_estimator_refuses_a_set_with_no_inputs():
    with pytest.raises(ClassifyError, match=re.escape("the logistic estimator needs inputs; 'majority' has none")):
        logistic_stage().evaluate(fit_rows(), "majority", "logistic")
    with pytest.raises(ClassifyError, match=re.escape("the logistic estimator needs inputs; 'majority' has none")):
        logistic_stage().fit(fit_rows(), "majority", "logistic")


def test_the_ridge_still_takes_the_majority_set():
    assert logistic_stage().fit(fit_rows(), "majority", "ridge").majority == RIGHT


@pytest.mark.parametrize("priors", [{}, {"a/0": None}])
def test_priors_are_refused_with_the_ridge_estimator(priors):
    with pytest.raises(ClassifyError, match=re.escape("the coach's priors are blended with probabilities: use the logistic estimator")):
        logistic_stage().evaluate(fit_rows(), "position", "ridge", priors)


@pytest.mark.parametrize("feature_set", ["position", "majority"])
def test_a_ridge_or_majority_model_has_no_probabilities(feature_set: str):
    model = logistic_stage().fit(fit_rows(), feature_set)
    with pytest.raises(ClassifyError, match=re.escape("a ridge model has no probabilities; fit the logistic estimator")):
        model.probabilities(row("x", "", "", 0.6, None, 1.0))


def test_the_fitted_models_say_which_estimator_they_are():
    assert logistic_stage().fit(fit_rows(), "position").kind == "ridge"
    assert logistic_stage().fit(fit_rows(), "position", "logistic").kind == "logistic"


def test_the_logistic_fit_still_refuses_rows_missing_a_direction():
    rows = [r for r in fit_rows() if r.direction != MIDDLE]
    with pytest.raises(ClassifyError, match=re.escape("the rows hold no MIDDLE to fit on")):
        logistic_stage().fit(rows, "position", "logistic")


def test_the_logistic_evaluation_still_refuses_a_fold_missing_a_direction():
    rows = [r for r in fit_rows() if not (r.match_id == "b" and r.direction == LEFT)]
    rows = [r for r in rows if not (r.match_id == "a" and r.direction == LEFT)] + [
        row("b/l", "b", LEFT, 0.7, None, 1.2)
    ]
    with pytest.raises(ClassifyError, match=re.escape("holding out b leaves no LEFT to train on")):
        logistic_stage().evaluate(rows, "position", "logistic")


def test_a_fit_that_has_not_converged_in_the_step_limit_raises_naming_both_keys():
    stage = logistic_stage(**{CONFIG_KEY_MAX_ITERATIONS: 1})
    with pytest.raises(
        ClassifyError,
        match=re.escape(
            f"the logistic fit did not converge in 1 steps ({CONFIG_KEY_MAX_ITERATIONS}, {CONFIG_KEY_TOLERANCE})"
        ),
    ):
        stage.fit(fit_rows(), "position", "logistic")


def test_the_same_fit_converges_given_enough_steps():
    """So the failure above is the step limit's, not the data's."""
    assert logistic_stage(**{CONFIG_KEY_MAX_ITERATIONS: MAX_ITERATIONS}).fit(fit_rows(), "position", "logistic")


def test_non_convergence_inside_evaluate_raises_too():
    with pytest.raises(ClassifyError, match="the logistic fit did not converge in 1 steps"):
        logistic_stage(**{CONFIG_KEY_MAX_ITERATIONS: 1}).evaluate(fit_rows(), "position", "logistic")


# ----------------------------------------------------------------------------
# 3. The ordinary case and the reference
# ----------------------------------------------------------------------------


def reference_logistic(
    train: Sequence[FeatureRow], names: Sequence[str], penalty: float, probes: Sequence[FeatureRow]
) -> list[dict[str, float]]:
    """The docstring's objective minimised by plain gradient descent, independently of the stage.

    Fill with the training median (0 for an empty column), centre and scale by
    the population mean and deviation (1 for a constant input), prepend 1;
    class weights n / (3 n_k); minimise the weighted negative log-likelihood
    plus penalty / 2 times every input weight squared, intercepts free but
    LEFT's held at zero. Step 1/L, L bounding the Hessian (softmax curvature is
    at most a half), until the largest gradient entry is under
    REFERENCE_GRADIENT.
    """
    raw = [r.inputs(names) for r in train]
    columns = list(zip(*raw))
    fills = []
    for column in columns:
        present = [v for v in column if v is not None]
        fills.append(statistics.median(present) if present else 0.0)

    def filled(values):
        return [f if v is None else v for v, f in zip(values, fills)]

    table = [filled(r) for r in raw]
    means = [statistics.fmean(c) for c in zip(*table)]
    deviations = [statistics.pstdev(c) or 1.0 for c in zip(*table)]

    def design(values):
        return [1.0] + [(v - m) / d for v, m, d in zip(filled(values), means, deviations)]

    xs = [design(r) for r in raw]
    ys = [DIRECTIONS.index(r.direction) for r in train]
    n, k = len(ys), len(DIRECTIONS)
    class_weights = [n / (k * ys.count(c)) for c in range(k)]
    ws = [class_weights[y] for y in ys]
    size = len(xs[0])
    beta = [[0.0] * k for _ in range(size)]

    def probabilities(x):
        outputs = [sum(x[i] * beta[i][c] for i in range(size)) for c in range(k)]
        top = max(outputs)
        e = [math.exp(o - top) for o in outputs]
        return [v / sum(e) for v in e]

    bound = 0.5 * sum(w * sum(v * v for v in x) for w, x in zip(ws, xs)) + penalty
    step = 1.0 / bound
    for _ in range(500_000):
        ps = [probabilities(x) for x in xs]
        gradient = [[0.0] * k for _ in range(size)]
        for w, x, p, y in zip(ws, xs, ps, ys):
            for i in range(size):
                for c in range(k):
                    gradient[i][c] += w * x[i] * (p[c] - (1.0 if c == y else 0.0))
        for i in range(1, size):
            for c in range(k):
                gradient[i][c] += penalty * beta[i][c]
        gradient[0][0] = 0.0
        if max(abs(g) for line in gradient for g in line) < REFERENCE_GRADIENT:
            break
        for i in range(size):
            for c in range(k):
                beta[i][c] -= step * gradient[i][c]
    else:
        raise AssertionError("the reference did not converge")
    return [dict(zip(DIRECTIONS, probabilities(design(r.inputs(names))))) for r in probes]


def probe(distance: Optional[float], lateral: Optional[float]) -> FeatureRow:
    return row("probe", "", LEFT, distance, None, lateral)


LOGISTIC_PROBES = [probe(x, lat) for x, lat in FIT_PROBES] + [probe(None, 3.0), probe(1.0, None)]


def assert_same_distribution(actual: dict[str, float], expected: dict[str, float]) -> None:
    assert set(actual) == set(DIRECTIONS)
    for d in DIRECTIONS:
        assert actual[d] == pytest.approx(expected[d], abs=REFERENCE_TOLERANCE), d


def test_the_logistic_fit_matches_the_reference_on_every_probe():
    model = logistic_stage().fit(fit_rows(), "position", "logistic")
    expected = reference_logistic(fit_rows(), FEATURE_SETS["position"], LOGISTIC_PENALTY, LOGISTIC_PROBES)
    for p, e in zip(LOGISTIC_PROBES, expected):
        assert_same_distribution(model.probabilities(p), e)


@pytest.mark.parametrize("penalty", [0.1, 5.0])
def test_the_logistic_fit_matches_the_reference_at_another_penalty(penalty: float):
    model = logistic_stage(**{CONFIG_KEY_LOGISTIC_PENALTY: penalty}).fit(fit_rows(), "position", "logistic")
    expected = reference_logistic(fit_rows(), FEATURE_SETS["position"], penalty, LOGISTIC_PROBES)
    for p, e in zip(LOGISTIC_PROBES, expected):
        assert_same_distribution(model.probabilities(p), e)


def test_the_penalty_reaches_the_logistic_fit():
    """The ridge penalty does not; the logistic one does, and moves the answer."""
    rows, probes = fit_rows(), LOGISTIC_PROBES[:3]
    base = [logistic_stage().fit(rows, "position", "logistic").probabilities(p) for p in probes]
    ridge_moved = [
        logistic_stage(**{CONFIG_KEY_PENALTY: 0.5}).fit(rows, "position", "logistic").probabilities(p) for p in probes
    ]
    logistic_moved = [
        logistic_stage(**{CONFIG_KEY_LOGISTIC_PENALTY: 5.0}).fit(rows, "position", "logistic").probabilities(p)
        for p in probes
    ]
    assert ridge_moved == base
    assert max(abs(a[d] - b[d]) for a, b in zip(base, logistic_moved) for d in DIRECTIONS) > 0.01


def test_the_class_weights_matter_to_the_logistic_fit():
    """An unweighted fit of the same objective answers differently, so the
    match with the reference is a match on the weights too."""
    rows = fit_rows()
    imbalanced = rows + [row(f"a/m{i}", "a", MIDDLE, 0.5, None, 4.0 + i / 10) for i in range(6)]
    model = logistic_stage().fit(imbalanced, "position", "logistic")
    expected = reference_logistic(imbalanced, FEATURE_SETS["position"], LOGISTIC_PENALTY, LOGISTIC_PROBES)
    for p, e in zip(LOGISTIC_PROBES, expected):
        assert_same_distribution(model.probabilities(p), e)


def test_the_logistic_fit_keeps_left_s_intercept_at_zero_and_penalises_no_intercept():
    model = logistic_stage().fit(fit_rows(), "position", "logistic")
    assert model.coefficients[0][0] == 0.0
    assert model.coefficients[0][1] != 0.0 and model.coefficients[0][2] != 0.0


def test_the_logistic_model_reuses_the_ridge_s_fills_and_scaling():
    ridge = logistic_stage().fit(fit_rows(), "position")
    logistic = logistic_stage().fit(fit_rows(), "position", "logistic")
    assert (logistic.names, logistic.fills, logistic.means, logistic.scales) == (
        ridge.names, ridge.fills, ridge.means, ridge.scales,
    )


@pytest.mark.parametrize("probe_row", LOGISTIC_PROBES)
def test_the_probabilities_are_positive_and_sum_to_one(probe_row: FeatureRow):
    distribution = logistic_stage().fit(fit_rows(), "position", "logistic").probabilities(probe_row)
    assert list(distribution) == list(DIRECTIONS)
    assert all(v > 0 for v in distribution.values())
    assert sum(distribution.values()) == pytest.approx(1.0, abs=1e-12)


def test_the_probabilities_are_the_softmax_of_the_model_s_outputs():
    model = logistic_stage().fit(fit_rows(), "position", "logistic")
    for p in LOGISTIC_PROBES:
        outputs = model_outputs(model, p.inputs(model.names))
        exps = [math.exp(o) for o in outputs]
        expected = {d: e / sum(exps) for d, e in zip(DIRECTIONS, exps)}
        assert_same_distribution(model.probabilities(p), expected)


# Three tight groups, each apart from the other two on some input: LEFT and
# RIGHT across the court at the net, MIDDLE back from it mid-court. (On one
# input alone the class in the middle of a line cannot take most of the
# probability under a linear softmax with a penalty, so the case uses two.)
SEPARABLE = [
    (LEFT, 0.5, 1.0), (LEFT, 0.6, 1.4), (LEFT, 0.4, 1.2),
    (MIDDLE, 3.0, 4.4), (MIDDLE, 3.2, 4.6), (MIDDLE, 2.8, 4.5),
    (RIGHT, 0.5, 7.8), (RIGHT, 0.6, 8.0), (RIGHT, 0.4, 7.6),
]


def separable_rows() -> list[FeatureRow]:
    return [row(f"s/{i}", "s", d, x, None, lat) for i, (d, x, lat) in enumerate(SEPARABLE)]


@pytest.mark.parametrize("direction, distance, lateral", [(LEFT, 0.5, 1.2), (MIDDLE, 3.0, 4.5), (RIGHT, 0.5, 7.8)])
def test_a_separable_case_puts_most_probability_on_the_right_direction(direction: str, distance: float, lateral: float):
    distribution = logistic_stage().fit(separable_rows(), "position", "logistic").probabilities(probe(distance, lateral))
    assert most_likely(distribution) == direction
    assert distribution[direction] > 0.5


def test_a_separable_case_still_converges_because_the_weights_are_penalised():
    model = logistic_stage().fit(separable_rows(), "position", "logistic")
    assert all(math.isfinite(v) for line in model.coefficients for v in line)


def test_a_loose_tolerance_stops_early_and_answers_differently():
    """The tolerance is what stops the fit: one Newton step is not the optimum."""
    tight = logistic_stage().fit(fit_rows(), "position", "logistic")
    loose = logistic_stage(**{CONFIG_KEY_TOLERANCE: 1e6}).fit(fit_rows(), "position", "logistic")
    gap = max(
        abs(tight.probabilities(p)[d] - loose.probabilities(p)[d]) for p in LOGISTIC_PROBES for d in DIRECTIONS
    )
    assert gap > 1e-3


# ----------------------------------------------------------------------------
# 4. blend and most_likely
# ----------------------------------------------------------------------------

MODEL = {LEFT: 0.6, MIDDLE: 0.3, RIGHT: 0.1}
PRIOR = {LEFT: 0.1, MIDDLE: 0.2, RIGHT: 0.7}


def test_with_no_prior_blend_returns_the_model_unchanged():
    assert logistic_stage().blend(MODEL, None) == MODEL


@pytest.mark.parametrize("weight", [0.0, COACH_WEIGHT, 0.5, 1.0])
def test_blend_is_the_model_and_the_prior_mixed_by_the_coach_weight_exactly(weight: float):
    blended = logistic_stage(**{CONFIG_KEY_COACH_WEIGHT: weight}).blend(MODEL, PRIOR)
    assert blended == {d: (1 - weight) * MODEL[d] + weight * PRIOR[d] for d in DIRECTIONS}


def test_a_weight_of_one_gives_the_prior_and_zero_the_model():
    assert logistic_stage(**{CONFIG_KEY_COACH_WEIGHT: 1.0}).blend(MODEL, PRIOR) == PRIOR
    assert logistic_stage(**{CONFIG_KEY_COACH_WEIGHT: 0.0}).blend(MODEL, PRIOR) == MODEL


def test_blend_weights_the_rules_not_the_model():
    """``coach_weight`` to the rules: at 0.3 the result is nearer the model."""
    blended = logistic_stage(**{CONFIG_KEY_COACH_WEIGHT: 0.3}).blend(MODEL, PRIOR)
    assert blended[LEFT] == pytest.approx(0.7 * 0.6 + 0.3 * 0.1)


@pytest.mark.parametrize(
    "bad",
    [
        {LEFT: 0.5, MIDDLE: 0.5},
        {LEFT: 0.4, MIDDLE: 0.3, RIGHT: 0.2, "CENTRE": 0.1},
        {"left": 0.4, MIDDLE: 0.3, RIGHT: 0.3},
    ],
)
def test_blend_refuses_a_prior_not_over_exactly_the_three_directions(bad):
    with pytest.raises(ClassifyError, match=re.escape(f"the rules' distribution must hold exactly LEFT, MIDDLE, RIGHT, got {sorted(bad)}")):
        logistic_stage().blend(MODEL, bad)


def test_blend_refuses_a_model_not_over_exactly_the_three_directions_even_with_no_prior():
    bad = {LEFT: 0.5, RIGHT: 0.5}
    with pytest.raises(ClassifyError, match=re.escape("the model's distribution must hold exactly LEFT, MIDDLE, RIGHT")):
        logistic_stage().blend(bad, None)


@pytest.mark.parametrize("value", [-0.1, math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("where", [LEFT, RIGHT])
def test_blend_refuses_a_negative_or_non_finite_prior_value_naming_the_direction(value: float, where: str):
    bad = dict(PRIOR, **{where: value})
    with pytest.raises(ClassifyError, match=re.escape(f"the rules' distribution has a negative or non-finite value for {where}")):
        logistic_stage().blend(MODEL, bad)


@pytest.mark.parametrize("value", [-0.1, math.nan])
def test_blend_refuses_a_negative_or_non_finite_model_value(value: float):
    with pytest.raises(ClassifyError, match=re.escape("the model's distribution has a negative or non-finite value for MIDDLE")):
        logistic_stage().blend(dict(MODEL, **{MIDDLE: value}), PRIOR)


def test_blend_accepts_zeroes():
    assert logistic_stage().blend(MODEL, {LEFT: 0.0, MIDDLE: 1.0, RIGHT: 0.0})[MIDDLE] == pytest.approx(
        (1 - COACH_WEIGHT) * MODEL[MIDDLE] + COACH_WEIGHT
    )


@pytest.mark.parametrize(
    "distribution, expected",
    [
        ({LEFT: 0.4, MIDDLE: 0.4, RIGHT: 0.2}, LEFT),
        ({LEFT: 0.4, MIDDLE: 0.2, RIGHT: 0.4}, LEFT),
        ({LEFT: 0.2, MIDDLE: 0.4, RIGHT: 0.4}, MIDDLE),
        ({LEFT: 1 / 3, MIDDLE: 1 / 3, RIGHT: 1 / 3}, LEFT),
        ({LEFT: 0.1, MIDDLE: 0.2, RIGHT: 0.7}, RIGHT),
        ({LEFT: 0.1, MIDDLE: 0.5, RIGHT: 0.4}, MIDDLE),
    ],
)
def test_most_likely_takes_the_largest_ties_to_left_then_middle(distribution, expected):
    assert most_likely(distribution) == expected


def test_most_likely_refuses_a_distribution_missing_a_direction():
    with pytest.raises(ClassifyError, match=re.escape("the distribution must hold exactly LEFT, MIDDLE, RIGHT")):
        most_likely({LEFT: 0.5, MIDDLE: 0.5})


def test_most_likely_refuses_a_non_finite_value():
    with pytest.raises(ClassifyError, match=re.escape("the distribution has a negative or non-finite value for RIGHT")):
        most_likely({LEFT: 0.5, MIDDLE: 0.5, RIGHT: math.nan})


# ----------------------------------------------------------------------------
# 5. evaluate with the logistic estimator and the coach's priors
# ----------------------------------------------------------------------------


def held_out_reference(rows: Sequence[FeatureRow]) -> dict[str, dict[str, float]]:
    """Each row's reference probabilities from a fit on the other match."""
    names = FEATURE_SETS["position"]
    result = {}
    for match in sorted({r.match_id for r in rows}):
        train = [r for r in rows if r.match_id != match]
        test = [r for r in rows if r.match_id == match]
        for r, p in zip(test, reference_logistic(train, names, LOGISTIC_PENALTY, test)):
            result[r.clip_id] = p
    return result


def test_the_logistic_evaluation_records_every_row_s_held_out_probabilities():
    rows = fit_rows()
    evaluation = logistic_stage().evaluate(rows, "position", "logistic")
    expected = held_out_reference(rows)
    assert set(evaluation.probabilities) == {r.clip_id for r in rows}
    for clip, distribution in evaluation.probabilities.items():
        assert_same_distribution(dict(distribution), expected[clip])


def test_the_logistic_evaluation_predicts_each_row_s_most_likely_direction():
    evaluation = logistic_stage().evaluate(fit_rows(), "position", "logistic")
    for clip, distribution in evaluation.probabilities.items():
        assert evaluation.predictions[clip] == most_likely(distribution)


def test_the_logistic_evaluation_scores_its_own_predictions():
    rows = fit_rows()
    evaluation = logistic_stage().evaluate(rows, "position", "logistic")
    assert evaluation.pooled == score([r.direction for r in rows], [evaluation.predictions[r.clip_id] for r in rows])


def test_the_ridge_evaluation_records_no_probabilities_and_is_the_default():
    rows = fit_rows()
    default = logistic_stage().evaluate(rows, "position")
    assert default.probabilities == {}
    assert default == logistic_stage().evaluate(rows, "position", "ridge")


def test_priors_are_used_only_for_the_clips_given():
    rows = fit_rows()
    stage = logistic_stage()
    plain = stage.evaluate(rows, "position", "logistic")
    chosen = rows[0].clip_id
    with_prior = stage.evaluate(rows, "position", "logistic", {chosen: PRIOR, rows[1].clip_id: None})
    for r in rows:
        if r.clip_id == chosen:
            assert with_prior.probabilities[chosen] == stage.blend(plain.probabilities[chosen], PRIOR)
            assert with_prior.probabilities[chosen] != plain.probabilities[chosen]
        else:
            assert with_prior.probabilities[r.clip_id] == plain.probabilities[r.clip_id]


def test_blended_probabilities_still_sum_to_one():
    rows = fit_rows()
    priors = {r.clip_id: PRIOR for r in rows}
    evaluation = logistic_stage().evaluate(rows, "position", "logistic", priors)
    for distribution in evaluation.probabilities.values():
        assert sum(distribution.values()) == pytest.approx(1.0, abs=1e-12)


def test_a_one_hot_prior_on_the_truth_at_weight_one_makes_every_such_row_correct():
    rows = fit_rows()
    stage = logistic_stage(**{CONFIG_KEY_COACH_WEIGHT: 1.0})
    plain = stage.evaluate(rows, "position", "logistic")
    wrong = [r for r in rows if plain.predictions[r.clip_id] != r.direction]
    assert wrong, "the case must hold a row the model gets wrong"
    given = rows[: len(rows) // 2] + wrong
    priors = {r.clip_id: {d: 1.0 if d == r.direction else 0.0 for d in DIRECTIONS} for r in given}
    evaluation = stage.evaluate(rows, "position", "logistic", priors)
    for r in rows:
        if r.clip_id in priors:
            assert evaluation.predictions[r.clip_id] == r.direction
        else:
            assert evaluation.predictions[r.clip_id] == plain.predictions[r.clip_id]


def test_a_bad_prior_is_refused_naming_it():
    rows = fit_rows()
    with pytest.raises(ClassifyError, match=re.escape("the rules' distribution has a negative or non-finite value for LEFT")):
        logistic_stage().evaluate(rows, "position", "logistic", {rows[0].clip_id: dict(PRIOR, LEFT=-1.0)})


def test_a_prior_for_a_clip_not_in_the_rows_changes_nothing():
    rows = fit_rows()
    stage = logistic_stage()
    plain = stage.evaluate(rows, "position", "logistic")
    assert stage.evaluate(rows, "position", "logistic", {"elsewhere/1": PRIOR}) == plain


def test_the_ridge_still_reproduces_its_own_reference_under_the_new_keys():
    """The logistic keys leave the ridge alone: changing all four moves no ridge prediction."""
    rows = fit_rows()
    base = logistic_stage().evaluate(rows, "position")
    moved = logistic_stage(**{
        CONFIG_KEY_LOGISTIC_PENALTY: 7.0, CONFIG_KEY_MAX_ITERATIONS: 3,
        CONFIG_KEY_TOLERANCE: 0.5, CONFIG_KEY_COACH_WEIGHT: 1.0,
    }).evaluate(rows, "position")
    assert moved == base
