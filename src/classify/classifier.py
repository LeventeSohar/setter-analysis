"""
The set direction from the setter's features (FR-34).

Scores how well the setter's net distance and shoulder orientation (FR-33, or
the developer's net-shoulders study) predict the set direction, LEFT, MIDDLE or
RIGHT, holding out one match at a time. The evaluation set is the 90 reviewed
sets in ``corpus/reviewed_features.csv``, by the developer's decision of
2026-12-19.

The model is the study's
------------------------
Class-balanced ridge regression on one-hot targets, the class with the largest
output predicted. Each class's rows weigh the training count over three times
the class's count, so a class seen half as often counts twice as much. The
penalty is ``classify.ridge_penalty`` (10, the study's), the intercept is not
penalised. Each training fold fills a missing value with the fold's median of
that input (0 when the fold has none), then centres and scales every input by
the fold's mean and standard deviation (an input constant over the fold is
centred only). Nothing about the held-out match enters the fit. The majority
model predicts the fold's most common direction, ties to the first of LEFT,
MIDDLE, RIGHT. Written to reproduce the study's saved scores exactly
(``pose-results/net-shoulders-90/results/scores.csv``, 100 ms, all rows).

Inputs
------
The angle enters as the cosine and sine of twice it, so a line and its reverse,
and +90 and -90, are the same input. The feature sets are fixed in
``FEATURE_SETS``: majority, distance, orientation, both (the study's four) and
``position`` (net distance and lateral position, the flight-90 study's
court-only model, 43 of the 90, added 2026-12-19), ``position_orientation``
(those and the angle), and ``both_missing``, which adds 1 where the angle is
missing and 0 where it is not: FR-33's span gate drops frames where one shoulder hides the other, half
of them a line at 60-90 degrees from the net (CONTEXT.md section 7), so a
missing angle carries information the median fill discards.

What it reports
---------------
For each feature set: one prediction per row, each made by the model fitted
without that row's match, and the correct count, accuracy, balanced accuracy
(the mean recall over the directions the rows hold), macro F1 (over the same
directions) and the confusion matrix, pooled and per held-out match. Rows that
cannot be scored raise ``ClassifyError``: a direction that is not one of the
three, fewer than two matches, or a training fold missing a direction, which
the study refuses as well.

What it deliberately does not do
--------------------------------
It measures no feature (FR-33), and chooses no window, estimator or model: the
study warns that the best of several on these three matches is not an
independent estimate. ``fit`` fits a feature set's model on all the rows for
the rally runner (FR-21, the developer's choice 2026-12-19); its accuracy is
the held-out one ``evaluate`` reports, not the fit's own.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol, Sequence

DIRECTIONS = ("LEFT", "MIDDLE", "RIGHT")
CONFIG_KEY_PENALTY = "classify.ridge_penalty"

FEATURE_SETS: Mapping[str, tuple[str, ...]] = {
    "majority": (),
    "distance": ("net_distance",),
    "orientation": ("shoulder_cos2", "shoulder_sin2"),
    "both": ("net_distance", "shoulder_cos2", "shoulder_sin2"),
    "both_missing": ("net_distance", "shoulder_cos2", "shoulder_sin2", "angle_missing"),
    "position": ("net_distance", "lateral_position"),
    "position_orientation": (
        "net_distance", "lateral_position", "shoulder_cos2", "shoulder_sin2",
    ),
}


class ClassifyError(Exception):
    """Raised when the rows or the config cannot be evaluated."""


class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""

    def get(self, key: str) -> Any:
        """Return the value stored under a dotted key."""
        ...


@dataclass(frozen=True)
class FeatureRow:
    """One reviewed set: its match, direction and the setter's features."""

    clip_id: str
    match_id: str
    direction: str
    net_distance: Optional[float]
    shoulder_angle: Optional[float]
    lateral_position: Optional[float] = None

    def inputs(self, names: Sequence[str]) -> list[Optional[float]]:
        """Return the named inputs, None where missing."""
        angle = self.shoulder_angle
        values = {
            "net_distance": self.net_distance,
            "lateral_position": self.lateral_position,
            "shoulder_cos2": None if angle is None else math.cos(math.radians(2 * angle)),
            "shoulder_sin2": None if angle is None else math.sin(math.radians(2 * angle)),
            "angle_missing": 1.0 if angle is None else 0.0,
        }
        return [values[name] for name in names]


@dataclass(frozen=True)
class Scores:
    """How one set of predictions compares with the truth."""

    correct: int
    total: int
    accuracy: float
    balanced: float
    macro_f1: float
    confusion: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Evaluation:
    """One feature set evaluated holding out each match in turn."""

    feature_set: str
    predictions: Mapping[str, str]
    pooled: Scores
    by_match: Mapping[str, Scores]


class DirectionClassifier:
    """Evaluates the study's ridge model on the setter's features (FR-34)."""

    def __init__(self, config: ConfigLike) -> None:
        """Read the penalty up front so an unset key fails here."""
        try:
            value = config.get(CONFIG_KEY_PENALTY)
        except Exception as error:
            raise ClassifyError(f"{CONFIG_KEY_PENALTY} is not available: {error}") from error
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ClassifyError(f"{CONFIG_KEY_PENALTY} must be a number, got {value!r}")
        if not math.isfinite(value) or value < 0:
            raise ClassifyError(
                f"{CONFIG_KEY_PENALTY} must be a finite number of at least 0, got {value!r}"
            )
        self._penalty = float(value)

    def evaluate(self, rows: Sequence[FeatureRow], feature_set: str) -> Evaluation:
        """Predict every row from a model fitted on the other matches, and score it."""
        if feature_set not in FEATURE_SETS:
            raise ClassifyError(
                f"unknown feature set {feature_set!r}; known: {', '.join(FEATURE_SETS)}"
            )
        for row in rows:
            if row.direction not in DIRECTIONS:
                raise ClassifyError(
                    f"{row.clip_id} has direction {row.direction!r}, not one of "
                    f"{', '.join(DIRECTIONS)}"
                )
        matches = sorted({row.match_id for row in rows})
        if len(matches) < 2:
            raise ClassifyError(
                f"rows from {len(matches)} match(es); holding one out needs at least two"
            )
        names = FEATURE_SETS[feature_set]
        predictions: dict[str, str] = {}
        for match in matches:
            train = [row for row in rows if row.match_id != match]
            test = [row for row in rows if row.match_id == match]
            missing = [d for d in DIRECTIONS if not any(r.direction == d for r in train)]
            if missing:
                raise ClassifyError(
                    f"holding out {match} leaves no {', '.join(missing)} to train on"
                )
            for row, label in zip(test, self._fit_predict(train, test, names)):
                predictions[row.clip_id] = label
        pooled = score([r.direction for r in rows], [predictions[r.clip_id] for r in rows])
        by_match = {
            match: score(
                [r.direction for r in rows if r.match_id == match],
                [predictions[r.clip_id] for r in rows if r.match_id == match],
            )
            for match in matches
        }
        return Evaluation(feature_set, predictions, pooled, by_match)

    def fit(self, rows: Sequence[FeatureRow], feature_set: str) -> "DirectionModel":
        """Fit one feature set's model on every row, for use on clips outside the evaluation.

        Added 2026-12-19 for the rally runner (FR-21), by the developer's
        choice: the same model and settings as ``evaluate``, fitted on all the
        rows; the held-out scores of ``evaluate`` stay its reported accuracy.
        Raises ``ClassifyError`` for an unknown feature set, a direction not one
        of the three, or rows missing a direction.
        """
        if feature_set not in FEATURE_SETS:
            raise ClassifyError(
                f"unknown feature set {feature_set!r}; known: {', '.join(FEATURE_SETS)}"
            )
        for row in rows:
            if row.direction not in DIRECTIONS:
                raise ClassifyError(
                    f"{row.clip_id} has direction {row.direction!r}, not one of "
                    f"{', '.join(DIRECTIONS)}"
                )
        missing = [d for d in DIRECTIONS if not any(r.direction == d for r in rows)]
        if missing:
            raise ClassifyError(f"the rows hold no {', '.join(missing)} to fit on")
        return self._fit(rows, FEATURE_SETS[feature_set])

    def _fit_predict(
        self, train: Sequence[FeatureRow], test: Sequence[FeatureRow], names: Sequence[str]
    ) -> list[str]:
        """Fit on the training rows and return a direction for each test row."""
        model = self._fit(train, names)
        return [model.predict(row) for row in test]

    def _fit(self, train: Sequence[FeatureRow], names: Sequence[str]) -> "DirectionModel":
        """Return the model fitted on the training rows."""
        y = [DIRECTIONS.index(row.direction) for row in train]
        counts = [y.count(k) for k in range(len(DIRECTIONS))]
        if not names:
            # max keeps the first of equals, so ties go to LEFT, then MIDDLE.
            best = max(range(len(DIRECTIONS)), key=lambda k: counts[k])
            return DirectionModel(names=(), majority=DIRECTIONS[best])
        raw_train = [row.inputs(names) for row in train]
        columns = list(zip(*raw_train))
        fills = [_median([v for v in column if v is not None]) for column in columns]
        filled_train = [[f if v is None else v for v, f in zip(r, fills)] for r in raw_train]
        means = [sum(c) / len(c) for c in zip(*filled_train)]
        scales = [
            math.sqrt(sum((v - m) ** 2 for v in c) / len(c)) or 1.0
            for c, m in zip(zip(*filled_train), means)
        ]
        model = DirectionModel(
            names=tuple(names), fills=tuple(fills), means=tuple(means), scales=tuple(scales)
        )
        a = [model.design(r) for r in filled_train]
        weights = [len(y) / (len(DIRECTIONS) * counts[k]) for k in y]
        size = len(a[0])
        normal = [
            [
                sum(w * row[i] * row[j] for w, row in zip(weights, a))
                + (self._penalty if i == j and i > 0 else 0.0)
                for j in range(size)
            ]
            for i in range(size)
        ]
        right = [
            [sum(w * row[i] * (1.0 if k == c else 0.0) for w, row, k in zip(weights, a, y))
             for c in range(len(DIRECTIONS))]
            for i in range(size)
        ]
        coefficients = _solve(normal, right)
        return dataclasses.replace(
            model, coefficients=tuple(tuple(row) for row in coefficients)
        )


@dataclass(frozen=True)
class DirectionModel:
    """A fitted model: its inputs' fills and scaling and its coefficients, or a majority."""

    names: tuple[str, ...]
    majority: Optional[str] = None
    fills: tuple[float, ...] = ()
    means: tuple[float, ...] = ()
    scales: tuple[float, ...] = ()
    coefficients: tuple[tuple[float, ...], ...] = ()

    def design(self, row: Sequence[float]) -> list[float]:
        """Return one row's design vector: 1 for the intercept, then its scaled inputs."""
        return [1.0] + [(v - m) / s for v, m, s in zip(row, self.means, self.scales)]

    def predict(self, row: FeatureRow) -> str:
        """Return the direction for one row, a missing input taking the training median."""
        if self.majority is not None:
            return self.majority
        values = [f if v is None else v for v, f in zip(row.inputs(self.names), self.fills)]
        x = self.design(values)
        outputs = [
            sum(x[i] * self.coefficients[i][c] for i in range(len(x)))
            for c in range(len(DIRECTIONS))
        ]
        # max keeps the first of equal outputs, as the study's argmax does.
        return DIRECTIONS[max(range(len(DIRECTIONS)), key=lambda c: outputs[c])]


def score(truth: Sequence[str], predicted: Sequence[str]) -> Scores:
    """Return the correct count, accuracy, balanced accuracy, macro F1 and confusion.

    Balanced accuracy and macro F1 average over the directions the truth holds.
    The confusion matrix has a row per true direction and a column per
    predicted one, in the order LEFT, MIDDLE, RIGHT.
    """
    if not truth or len(truth) != len(predicted):
        raise ClassifyError(
            f"cannot score {len(predicted)} predictions against {len(truth)} directions"
        )
    unknown = sorted({d for d in (*truth, *predicted) if d not in DIRECTIONS})
    if unknown:
        raise ClassifyError(
            f"cannot score {', '.join(map(repr, unknown))}: not one of {', '.join(DIRECTIONS)}"
        )
    n = len(DIRECTIONS)
    confusion = [[0] * n for _ in range(n)]
    for t, p in zip(truth, predicted):
        confusion[DIRECTIONS.index(t)][DIRECTIONS.index(p)] += 1
    present = [k for k in range(n) if sum(confusion[k])]
    hits = [confusion[k][k] for k in range(n)]
    recall = [hits[k] / sum(confusion[k]) for k in present]
    f1 = [
        2 * hits[k] / (sum(confusion[k]) + sum(confusion[j][k] for j in range(n)))
        for k in present
    ]
    correct = sum(hits)
    return Scores(
        correct=correct,
        total=len(truth),
        accuracy=correct / len(truth),
        balanced=sum(recall) / len(recall),
        macro_f1=sum(f1) / len(f1),
        confusion=tuple(tuple(row) for row in confusion),
    )


def _median(values: Sequence[float]) -> float:
    """Return the median, 0.0 for no values (the study's fill for an empty column)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _solve(matrix: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    """Solve ``matrix @ x = right`` by Gaussian elimination with partial pivoting."""
    size = len(matrix)
    width = len(right[0])
    rows = [list(matrix[i]) + list(right[i]) for i in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda r: abs(rows[r][column]))
        if rows[pivot][column] == 0:
            raise ClassifyError("the ridge system is singular; no penalty and a constant input")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for r in range(size):
            if r != column:
                factor = rows[r][column] / rows[column][column]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[column])]
    return [
        [rows[i][size + c] / rows[i][i] for c in range(width)]
        for i in range(size)
    ]
