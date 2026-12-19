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
import json
import math
import re
import statistics
from pathlib import Path
from typing import Optional, Sequence

import pytest

from src.classify import cli
from src.classify.classifier import (
    CONFIG_KEY_PENALTY,
    DIRECTIONS,
    FEATURE_SETS,
    ClassifyError,
    DirectionClassifier,
    FeatureRow,
    score,
)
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
    """Return a stage built on a stub holding only the penalty."""
    return DirectionClassifier(StubConfig({CONFIG_KEY_PENALTY: penalty}))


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
    with pytest.raises(ClassifyError, match="the ridge system is singular; no penalty and a constant input"):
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
    """A config holding only the stage's key, independent of the shipped file."""
    path = tmp_path / "config.yaml"
    path.write_text(f"classify:\n  ridge_penalty: {PENALTY}\n", encoding="utf-8")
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
    assert "must be a finite number of at least 0, got -1" in capsys.readouterr().err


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


# The README's conclusion: "Only position beats the majority's raw count, by
# four rows, and it gets 2 of the 30 RIGHT sets right".
POSITION_LEAD_ROWS = 4
POSITION_RIGHT_CORRECT = 2


def test_only_position_beats_the_majoritys_raw_count_by_four_rows():
    """The README's own conclusion, checked against its table rather than restated."""
    results = readme_results()
    majority = results["majority"][0]
    beating = {name for name, (correct, *_) in results.items() if correct > majority}
    assert beating == {"position"}
    assert results["position"][0] - majority == POSITION_LEAD_ROWS


def test_position_gets_two_of_the_thirty_right_sets_on_the_shipped_table():
    from src.config.loader import DEFAULT_CONFIG_PATH, load_config

    stage = DirectionClassifier(load_config(DEFAULT_CONFIG_PATH))
    evaluation = stage.evaluate(cli.read_rows(SHIPPED_TABLE), "position")
    right = DIRECTIONS.index(RIGHT)
    assert sum(evaluation.pooled.confusion[right]) == SHIPPED_COUNTS[RIGHT]
    assert evaluation.pooled.confusion[right][right] == POSITION_RIGHT_CORRECT


def test_the_readme_s_count_of_rows_without_a_lateral_position_is_the_shipped_table_s():
    hit = re.search(r"(\d+) of the (\d+) rows have no lateral position", README.read_text(encoding="utf-8"))
    assert hit, "the README no longer states how many rows lack a lateral position"
    rows = cli.read_rows(SHIPPED_TABLE)
    assert int(hit.group(2)) == len(rows)
    assert int(hit.group(1)) == sum(r.lateral_position is None for r in rows)


def test_the_shipped_table_carries_a_lateral_position():
    """Without the column every position row would read as missing and the
    position sets would score as the distance set does."""
    with SHIPPED_TABLE.open(newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    assert header == list(export_reviewed.COLUMNS)
    rows = cli.read_rows(SHIPPED_TABLE)
    assert any(r.lateral_position is not None for r in rows)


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


def test_the_studys_saved_scores_reproduce(study_results: Path):
    """The module docstring: written to reproduce scores.csv exactly at 100 ms,
    paired, all rows, pooled and per held-out match."""
    with (study_results / "measurements.csv").open(newline="") as handle:
        study_match = {r["clip"]: r["match"] for r in csv.DictReader(handle)}
    rows = cli.read_rows(SHIPPED_TABLE)
    name_of = {r.match_id: study_match[r.clip_id] for r in rows}
    with (study_results / "scores.csv").open(newline="") as handle:
        saved = [
            r for r in csv.DictReader(handle)
            if r["ms"] == export_reviewed.CUTOFF_MS and r["source"] == export_reviewed.SOURCE and r["subset"] == "all"
        ]
    assert {r["model"] for r in saved} == {"majority", "distance", "orientation", "both"}
    stage = classifier(PENALTY)
    for model in {r["model"] for r in saved}:
        evaluation = stage.evaluate(rows, model)
        mine = {"pooled": evaluation.pooled} | {name_of[m]: s for m, s in evaluation.by_match.items()}
        for r in (r for r in saved if r["model"] == model):
            got = mine[r["holdout"]]
            assert (got.correct, got.total) == (int(r["correct"]), int(r["total"])), (model, r["holdout"])
            assert round(got.balanced, 3) == float(r["balanced"]), (model, r["holdout"])
            assert round(got.macro_f1, 3) == float(r["macro_f1"]), (model, r["holdout"])


# ----------------------------------------------------------------------------
# tools/export_reviewed.py
# ----------------------------------------------------------------------------

MEASUREMENT_COLUMNS = ("id", "clip", "match", "direction", "ms", "source", "distance_m", "angle_deg")


FLIGHT_COLUMNS = ("ms", "id", "clip", "direction", "net_distance", "court_x")
LATERAL = "4.5"
"""Every synthetic clip's ``court_x`` at the cutoff unless a test says otherwise."""
FLIGHT_NAME = "flight/rally_features.csv"
"""The flight file's path relative to the fixture's root, as the tool names it."""
STUDY_NAME = "study/measurements.csv"


@pytest.fixture
def export_paths(tmp_path, monkeypatch) -> tuple[Path, Path]:
    """Point the tool at a synthetic study and a table under a temporary root.

    The flight file is written from the study file when ``main`` runs, one
    cutoff row per clip at ``LATERAL``, unless a test wrote one itself.
    """
    study = tmp_path / "study" / "measurements.csv"
    study.parent.mkdir()
    flight = tmp_path / "flight" / "rally_features.csv"
    flight.parent.mkdir()
    table = tmp_path / "corpus" / "reviewed_features.csv"
    table.parent.mkdir()
    monkeypatch.setattr(export_reviewed, "ROOT", tmp_path)
    monkeypatch.setattr(export_reviewed, "STUDY", study)
    monkeypatch.setattr(export_reviewed, "FLIGHT", flight)
    monkeypatch.setattr(export_reviewed, "TABLE", table)
    real_write = export_reviewed._write

    def write_with_flight() -> int:
        if not flight.exists():
            with study.open(newline="") as handle:
                clips = sorted({r["clip"] for r in csv.DictReader(handle)})
            write_flight(flight, [flight_row(c, LATERAL) for c in clips])
        return real_write()

    monkeypatch.setattr(export_reviewed, "_write", write_with_flight)
    return study, table


def write_flight(path: Path, rows: Sequence[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FLIGHT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def flight_row(clip: str, court_x: str, ms: str = "100") -> dict[str, str]:
    return {
        "ms": ms, "id": "X", "clip": clip, "direction": "?", "net_distance": "99",
        "court_x": court_x,
    }


def write_measurements(path: Path, rows: Sequence[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MEASUREMENT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def measurement(id_: str, clip: str, direction: str, ms: str, source: str, distance: str, angle: str) -> dict[str, str]:
    return {
        "id": id_, "clip": clip, "match": "STUDY NAME", "direction": direction,
        "ms": ms, "source": source, "distance_m": distance, "angle_deg": angle,
    }


def read_table(path: Path) -> list[list[str]]:
    with path.open(newline="") as handle:
        return list(csv.reader(handle))


CUT, SRC = export_reviewed.CUTOFF_MS, export_reviewed.SOURCE


def test_the_export_keeps_the_primary_cutoff_and_estimator_only(export_paths, capsys):
    study, table = export_paths
    write_measurements(
        study,
        [
            measurement("L01", "m-a/rally_0002", LEFT, CUT, SRC, "1.5", "-20.5"),
            measurement("L01", "m-a/rally_0002", LEFT, "300", SRC, "9", "9"),
            measurement("L01", "m-a/rally_0002", LEFT, CUT, "mp", "8", "8"),
            measurement("R01", "m-b/rally_0001", RIGHT, CUT, SRC, "0.25", "45"),
        ],
    )
    assert export_reviewed.main() == 0
    written = read_table(table)
    assert written[0] == list(export_reviewed.COLUMNS)
    assert written[1:] == [
        ["m-a/rally_0002", "m-a", "L01", LEFT, "1.5", LATERAL, "-20.5"],
        ["m-b/rally_0001", "m-b", "R01", RIGHT, "0.25", LATERAL, "45"],
    ]
    assert "wrote 2 rows to corpus/reviewed_features.csv" in capsys.readouterr().out


def test_the_export_sorts_by_clip_and_takes_the_match_from_it(export_paths):
    study, table = export_paths
    write_measurements(
        study,
        [
            measurement("M02", "zz/rally_0001", MIDDLE, CUT, SRC, "1", "1"),
            measurement("M01", "aa/rally_0010", MIDDLE, CUT, SRC, "1", "1"),
            measurement("M03", "aa/rally_0002", MIDDLE, CUT, SRC, "1", "1"),
        ],
    )
    export_reviewed.main()
    assert [(r[0], r[1]) for r in read_table(table)[1:]] == [
        ("aa/rally_0002", "aa"), ("aa/rally_0010", "aa"), ("zz/rally_0001", "zz"),
    ]


@pytest.mark.parametrize("cell", ["", "nan", "inf", "-inf", "NaN"])
def test_the_export_writes_a_missing_or_non_finite_value_as_an_empty_cell(export_paths, cell: str):
    study, table = export_paths
    write_measurements(study, [measurement("L01", "a/r1", LEFT, CUT, SRC, cell, cell)])
    export_reviewed.main()
    written = dict(zip(export_reviewed.COLUMNS, read_table(table)[1]))
    assert (written["net_distance"], written["shoulder_angle"]) == ("", "")


def test_the_export_writes_finite_numbers_as_written():
    assert export_reviewed.number("1.500") == "1.500"
    assert export_reviewed.number("-0") == "-0"
    assert export_reviewed.number("nan") == ""


def test_the_exported_table_reads_back_into_the_stage(export_paths):
    study, table = export_paths
    write_measurements(
        study,
        [
            measurement("L01", "a/r1", LEFT, CUT, SRC, "1.5", ""),
            measurement("M01", "a/r2", MIDDLE, CUT, SRC, "nan", "30"),
        ],
    )
    export_reviewed.main()
    assert cli.read_rows(table) == [
        FeatureRow("a/r1", "a", LEFT, 1.5, None, float(LATERAL)),
        FeatureRow("a/r2", "a", MIDDLE, None, 30.0, float(LATERAL)),
    ]


def test_the_export_overwrites_an_existing_table(export_paths):
    study, table = export_paths
    table.write_text("stale\n")
    write_measurements(study, [measurement("L01", "a/r1", LEFT, CUT, SRC, "1", "2")])
    export_reviewed.main()
    assert "stale" not in table.read_text()


@pytest.mark.parametrize("column", ["distance_m", "angle_deg"])
def test_the_export_refuses_a_cell_that_is_not_a_number_naming_the_study(export_paths, capsys, column: str):
    study, table = export_paths
    bad = measurement("M01", "a/r2", MIDDLE, CUT, SRC, "1", "2") | {column: "n/a"}
    write_measurements(study, [measurement("L01", "a/r1", LEFT, CUT, SRC, "1", "2"), bad])
    assert export_reviewed.main() == 1
    printed = capsys.readouterr().out
    assert f"error: {STUDY_NAME} holds a cell that is not a number:" in printed
    assert FLIGHT_NAME not in printed
    assert "n/a" in printed
    assert "wrote" not in printed


def test_a_refused_export_leaves_the_existing_table_untouched(export_paths):
    """Every cell is read before the table is opened. The bad row sorts last,
    so a tool writing as it read would already have truncated the table."""
    study, table = export_paths
    table.write_text("the previous table\n")
    write_measurements(
        study,
        [
            measurement("L01", "a/r1", LEFT, CUT, SRC, "1", "2"),
            measurement("M01", "z/r9", MIDDLE, CUT, SRC, "1", "north"),
        ],
    )
    assert export_reviewed.main() == 1
    assert table.read_text() == "the previous table\n"


def test_a_bad_cell_outside_the_cutoff_does_not_stop_the_export(export_paths):
    study, table = export_paths
    write_measurements(
        study,
        [
            measurement("L01", "a/r1", LEFT, CUT, SRC, "1", "2"),
            measurement("L01", "a/r1", LEFT, "300", SRC, "n/a", "n/a"),
        ],
    )
    assert export_reviewed.main() == 0
    assert len(read_table(table)) == 2


def test_the_lateral_column_stands_between_net_distance_and_shoulder_angle():
    columns = export_reviewed.COLUMNS
    assert columns.index("lateral_position") == columns.index("net_distance") + 1
    assert columns.index("shoulder_angle") == columns.index("lateral_position") + 1


def test_the_lateral_position_is_the_flight_file_s_court_x_for_the_same_clip(export_paths):
    """Each clip's own court_x at the cutoff, whatever order the flight file
    holds them in, and not another cutoff's."""
    study, table = export_paths
    write_measurements(
        study,
        [
            measurement("L01", "a/r1", LEFT, CUT, SRC, "1", "2"),
            measurement("R01", "b/r7", RIGHT, CUT, SRC, "1", "2"),
        ],
    )
    write_flight(
        export_reviewed.FLIGHT,
        [
            flight_row("b/r7", "7.25"),
            flight_row("a/r1", "8.8", ms="300"),
            flight_row("a/r1", "1.75"),
            flight_row("b/r7", "0.1", ms="200"),
            flight_row("z/unused", "5"),
        ],
    )
    assert export_reviewed.main() == 0
    lateral = {r[0]: dict(zip(export_reviewed.COLUMNS, r))["lateral_position"] for r in read_table(table)[1:]}
    assert lateral == {"a/r1": "1.75", "b/r7": "7.25"}


@pytest.mark.parametrize("cell", ["", "nan", "inf", "-inf", "NaN"])
def test_a_missing_or_non_finite_court_x_is_an_empty_lateral_cell(export_paths, cell: str):
    study, table = export_paths
    write_measurements(study, [measurement("L01", "a/r1", LEFT, CUT, SRC, "1.5", "-3")])
    write_flight(export_reviewed.FLIGHT, [flight_row("a/r1", cell)])
    assert export_reviewed.main() == 0
    written = dict(zip(export_reviewed.COLUMNS, read_table(table)[1]))
    assert (written["net_distance"], written["lateral_position"], written["shoulder_angle"]) == (
        "1.5", "", "-3",
    )


def test_a_study_clip_with_no_flight_row_is_refused_naming_the_flight_file(export_paths, capsys):
    """Every clip without a row is named, sorted; a row at another cutoff does
    not count. The table is left as it was."""
    study, table = export_paths
    table.write_text("the previous table\n")
    write_measurements(
        study,
        [
            measurement("M02", "z/r9", MIDDLE, CUT, SRC, "1", "2"),
            measurement("L01", "a/r1", LEFT, CUT, SRC, "1", "2"),
            measurement("M01", "a/r2", MIDDLE, CUT, SRC, "1", "2"),
        ],
    )
    write_flight(export_reviewed.FLIGHT, [flight_row("a/r1", "3"), flight_row("a/r2", "3", ms="300")])
    assert export_reviewed.main() == 1
    printed = capsys.readouterr().out
    assert f"error: {FLIGHT_NAME} has no {CUT} ms row for a/r2, z/r9" in printed
    assert "wrote" not in printed
    assert table.read_text() == "the previous table\n"


def test_two_cutoff_rows_for_a_used_clip_are_refused_naming_the_clip(export_paths, capsys):
    study, table = export_paths
    table.write_text("the previous table\n")
    write_measurements(study, [measurement("L01", "a/r1", LEFT, CUT, SRC, "1", "2")])
    write_flight(export_reviewed.FLIGHT, [flight_row("a/r1", "3"), flight_row("a/r1", "3")])
    assert export_reviewed.main() == 1
    printed = capsys.readouterr().out
    assert f"error: {FLIGHT_NAME} has two {CUT} ms rows for a/r1" in printed
    assert table.read_text() == "the previous table\n"


def test_two_rows_for_a_clip_at_different_cutoffs_or_for_an_unused_clip_are_accepted(export_paths):
    study, table = export_paths
    write_measurements(study, [measurement("L01", "a/r1", LEFT, CUT, SRC, "1", "2")])
    write_flight(
        export_reviewed.FLIGHT,
        [
            flight_row("a/r1", "3"), flight_row("a/r1", "8", ms="300"),
            flight_row("z/unused", "5"), flight_row("z/unused", "6"),
        ],
    )
    assert export_reviewed.main() == 0
    assert dict(zip(export_reviewed.COLUMNS, read_table(table)[1]))["lateral_position"] == "3"


@pytest.mark.parametrize("ms", [CUT, "300"])
def test_a_bad_cell_for_a_clip_the_study_does_not_hold_does_not_stop_the_export(export_paths, ms):
    study, table = export_paths
    write_measurements(study, [measurement("L01", "a/r1", LEFT, CUT, SRC, "1", "2")])
    write_flight(export_reviewed.FLIGHT, [flight_row("a/r1", "3"), flight_row("z/unused", "n/a", ms=ms)])
    assert export_reviewed.main() == 0
    assert len(read_table(table)) == 2


def test_a_bad_cell_at_another_cutoff_of_a_used_clip_does_not_stop_the_export(export_paths):
    study, table = export_paths
    write_measurements(study, [measurement("L01", "a/r1", LEFT, CUT, SRC, "1", "2")])
    write_flight(export_reviewed.FLIGHT, [flight_row("a/r1", "3"), flight_row("a/r1", "n/a", ms="300")])
    assert export_reviewed.main() == 0


def test_a_court_x_that_is_not_a_number_is_refused_naming_the_flight_file(export_paths, capsys):
    study, table = export_paths
    table.write_text("the previous table\n")
    write_measurements(study, [measurement("L01", "a/r1", LEFT, CUT, SRC, "1", "2")])
    write_flight(export_reviewed.FLIGHT, [flight_row("a/r1", "wide")])
    assert export_reviewed.main() == 1
    printed = capsys.readouterr().out
    assert f"error: {FLIGHT_NAME} holds a cell that is not a number:" in printed
    assert STUDY_NAME not in printed
    assert "wide" in printed
    assert "wrote" not in printed
    assert table.read_text() == "the previous table\n"


@pytest.fixture
def flight_results() -> Path:
    """The flight-90 study's saved features, gitignored; absent on a fresh clone."""
    path = REPO_ROOT / "pose-results" / "flight-90" / "results" / "rally_features.csv"
    if not path.exists():
        pytest.skip("the flight-90 study's results are not in this working copy")
    return path


def test_the_shipped_table_is_what_the_export_writes(
    study_results: Path, flight_results: Path, tmp_path, monkeypatch
):
    monkeypatch.setattr(export_reviewed, "ROOT", tmp_path)
    monkeypatch.setattr(export_reviewed, "STUDY", study_results / "measurements.csv")
    monkeypatch.setattr(export_reviewed, "FLIGHT", flight_results)
    monkeypatch.setattr(export_reviewed, "TABLE", tmp_path / "out.csv")
    export_reviewed.main()
    assert (tmp_path / "out.csv").read_text() == SHIPPED_TABLE.read_text()
