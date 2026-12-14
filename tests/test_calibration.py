"""
Tests for FR-6/7, the image-to-court transform.

Covers the whole component, in three parts:

- `src/calibration/homography.py`, the mathematical core: the linear solver,
  the four-point and least-squares fits, projection and residuals, line
  intersection and the convex-quadrilateral check.
- `src/calibration/calibration.py`, the `CourtCalibration` stage: thresholds
  read and validated at construction, corners derived from the image rather
  than trusted, the three gates before the solver, and the confidence. That
  comes only from the cross lines held out of the fit: with none to check
  against it is zero, and the worst held-out error caps it. FR-4's confidence
  is a gate, not a cap — at zero the labelling is refused and nothing is
  calibrated, out of range it is a wiring error that raises, and any other
  value changes nothing in the result. Lines FR-4 placed without seeing them
  are flagged and never scale the confidence. A resolved result becomes the
  dataset's calibration record and survives a round trip through the file.
- `src/calibration/cli.py`, the command line: argument parsing, the 0 / 1 / 2
  exit codes and the summary it prints.

The cases that matter here are the ones where the solver returns something
plausible for the wrong question. Four points in a bow-tie order are not
singular: the solver finds a transform for them, with residuals at machine
precision, that maps the court inside out. That is FR-4's advertising banner
again — a confident answer nobody asked for — so the order is checked before the
solve rather than trusted.

Needs no video, no OpenCV and no other stage (NFR-R8). The stage tests need no
config file either; only the CLI tests write one, to a temporary directory.
"""

from __future__ import annotations

import math

import pytest

from src.calibration.homography import (
    IDENTITY,
    fit_transform,
    intersect,
    is_convex_quadrilateral,
    project,
    residuals,
    solve_linear_system,
)
from src.dataset.schema import Point

# An end-camera view of a 9x18 m court in a 1280x720 frame: the near baseline
# spans more pixels than the far one, which is what perspective does and what
# the stage will later assert.
IMAGE_CORNERS = (
    Point(x=352.0, y=650.0),
    Point(x=928.0, y=650.0),
    Point(x=815.0, y=300.0),
    Point(x=465.0, y=300.0),
)
COURT_CORNERS = (
    Point(x=0.0, y=0.0),
    Point(x=9.0, y=0.0),
    Point(x=9.0, y=18.0),
    Point(x=0.0, y=18.0),
)
CORRESPONDENCES = list(zip(IMAGE_CORNERS, COURT_CORNERS))

# Machine precision, not a tuning value. The measured worst residual on the
# correspondences above is 7.3e-15 m; this leaves two orders of headroom and
# would still catch a solver that had genuinely stopped working.
EXACT = 1e-12


@pytest.fixture(name="transform")
def transform_fixture() -> list[list[float]]:
    fitted = fit_transform(CORRESPONDENCES)
    assert fitted is not None
    return fitted


#The linear solver


def test_it_solves_a_small_system() -> None:
    solution = solve_linear_system([[2.0, 1.0], [1.0, 3.0]], [5.0, 10.0])
    assert solution is not None
    assert solution[0] == pytest.approx(1.0)
    assert solution[1] == pytest.approx(3.0)


def test_it_solves_a_system_needing_a_pivot_swap() -> None:
    """A zero in the first pivot position is ordinary, not a failure."""
    solution = solve_linear_system([[0.0, 1.0], [1.0, 0.0]], [2.0, 3.0])
    assert solution is not None
    assert solution[0] == pytest.approx(3.0)
    assert solution[1] == pytest.approx(2.0)


def test_a_singular_system_reports_rather_than_raises() -> None:
    assert solve_linear_system([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0]) is None


def test_a_misshapen_system_raises() -> None:
    """A wrong-sized matrix is a caller bug, not a finding about footage."""
    with pytest.raises(ValueError) as error:
        solve_linear_system([[1.0, 2.0], [3.0]], [1.0, 2.0])
    assert "2x2" in str(error.value)


#Fitting the transform


def test_four_corners_fit_exactly(transform: list[list[float]]) -> None:
    assert max(residuals(transform, CORRESPONDENCES)) < EXACT


def test_four_corners_can_never_disagree(transform: list[list[float]]) -> None:
    """Why the fit residual cannot be the stage's confidence.

    Eight unknowns and eight equations: the residual is zero by construction, so
    it measures arithmetic and not whether the corners were the right corners.
    FR-4 learned the same thing one dimension down — three cross lines fit a
    camera exactly and could never contradict it, which is why it needs four.
    Confidence for FR-6/7 has to come from lines the fit did not use.
    """
    nonsense = [
        (image, Point(x=court.y, y=court.x))
        for image, court in CORRESPONDENCES
    ]
    swapped = fit_transform(nonsense)
    assert swapped is not None
    assert max(residuals(swapped, nonsense)) < EXACT


def test_it_projects_each_corner_onto_its_court_position(
    transform: list[list[float]],
) -> None:
    for image, court in CORRESPONDENCES:
        placed = project(transform, image)
        assert placed is not None
        assert placed.x == pytest.approx(court.x, abs=EXACT)
        assert placed.y == pytest.approx(court.y, abs=EXACT)


def test_it_round_trips_through_its_own_inverse(transform: list[list[float]]) -> None:
    """A court point projected to pixels and back must come home."""
    inverse = fit_transform([(court, image) for image, court in CORRESPONDENCES])
    assert inverse is not None

    worst = 0.0
    for across in (0.0, 2.25, 4.5, 6.75, 9.0):
        for along in (0.0, 4.5, 9.0, 13.5, 18.0):
            start = Point(x=across, y=along)
            pixels = project(inverse, start)
            assert pixels is not None
            back = project(transform, pixels)
            assert back is not None
            worst = max(worst, abs(back.x - start.x), abs(back.y - start.y))
    assert worst < 1e-9, f"worst round-trip error was {worst}"


def test_fewer_than_four_pairs_reports_rather_than_guessing() -> None:
    for count in (0, 1, 2, 3):
        assert fit_transform(CORRESPONDENCES[:count]) is None


def test_collinear_corners_report() -> None:
    """Four points on a line carry less information than eight unknowns need."""
    collinear = [
        (Point(x=float(step), y=float(step)), Point(x=float(step), y=0.0))
        for step in range(4)
    ]
    assert fit_transform(collinear) is None


def test_coincident_corners_report() -> None:
    repeated = [(Point(x=5.0, y=5.0), Point(x=0.0, y=0.0))] * 4
    assert fit_transform(repeated) is None


def test_extra_correspondences_are_fitted_by_least_squares() -> None:
    """A fifth point that agrees leaves the exact fit alone."""
    centre_image = project(
        fit_transform([(court, image) for image, court in CORRESPONDENCES]),
        Point(x=4.5, y=9.0),
    )
    assert centre_image is not None
    extended = CORRESPONDENCES + [(centre_image, Point(x=4.5, y=9.0))]

    fitted = fit_transform(extended)
    assert fitted is not None
    assert max(residuals(fitted, extended)) < 1e-9


def test_a_disagreeing_fifth_point_spreads_error_rather_than_hiding_it() -> None:
    """Least squares must not quietly satisfy the four and dump the error on one.

    If it did, a bad correspondence would look like one outlier instead of a
    calibration that cannot be trusted anywhere.
    """
    wrong = CORRESPONDENCES + [(Point(x=640.0, y=475.0), Point(x=4.5, y=9.0))]
    fitted = fit_transform(wrong)
    assert fitted is not None

    errors = residuals(fitted, wrong)
    assert min(errors) > 0.1, f"the error collapsed onto one point: {errors}"


#Projection edge cases


def test_projecting_the_identity_changes_nothing() -> None:
    point = Point(x=3.0, y=4.0)
    assert project(IDENTITY, point) == point


def test_a_point_on_the_horizon_reports_rather_than_exploding() -> None:
    """The divisor vanishes, and no answer beats a very large wrong one."""
    horizon = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    assert project(horizon, Point(x=0.0, y=5.0)) is None


def test_an_unplaceable_correspondence_counts_as_the_worst_fit() -> None:
    horizon = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    errors = residuals(horizon, [(Point(x=0.0, y=1.0), Point(x=0.0, y=0.0))])
    assert math.isinf(errors[0])


#Intersecting lines to find a corner


def test_it_finds_the_crossing_of_two_lines() -> None:
    crossing = intersect(
        (Point(x=0.0, y=650.0), Point(x=1280.0, y=650.0)),
        (Point(x=352.0, y=0.0), Point(x=352.0, y=720.0)),
    )
    assert crossing == Point(x=352.0, y=650.0)


def test_it_extends_segments_that_stop_short_of_the_corner() -> None:
    """Court paint is occluded and fades, so a detected line rarely reaches.

    The segments below both stop well before the crossing, and the corner they
    define is the same one.
    """
    crossing = intersect(
        (Point(x=500.0, y=650.0), Point(x=900.0, y=650.0)),
        (Point(x=352.0, y=300.0), Point(x=352.0, y=500.0)),
    )
    assert crossing == Point(x=352.0, y=650.0)


def test_parallel_lines_report() -> None:
    assert (
        intersect(
            (Point(x=0.0, y=0.0), Point(x=1.0, y=0.0)),
            (Point(x=0.0, y=1.0), Point(x=1.0, y=1.0)),
        )
        is None
    )


def test_a_zero_length_segment_reports() -> None:
    """It defines no direction, so it crosses nothing."""
    assert (
        intersect(
            (Point(x=5.0, y=5.0), Point(x=5.0, y=5.0)),
            (Point(x=0.0, y=0.0), Point(x=10.0, y=10.0)),
        )
        is None
    )


#Rejecting a corner order before it reaches the solver


def test_the_camera_view_is_convex_in_order() -> None:
    assert is_convex_quadrilateral(IMAGE_CORNERS)


def test_a_bow_tie_is_rejected() -> None:
    """The case the solver cannot catch: it fits a bow tie happily."""
    bow_tie = (IMAGE_CORNERS[0], IMAGE_CORNERS[1], IMAGE_CORNERS[3], IMAGE_CORNERS[2])
    assert not is_convex_quadrilateral(bow_tie)

    fitted = fit_transform(list(zip(bow_tie, COURT_CORNERS)))
    assert fitted is not None, "the solver accepts a bow tie, which is the point"
    assert max(residuals(fitted, list(zip(bow_tie, COURT_CORNERS)))) < EXACT


def test_three_collinear_points_are_not_a_quadrilateral() -> None:
    assert not is_convex_quadrilateral(
        (Point(x=0.0, y=0.0), Point(x=1.0, y=1.0), Point(x=2.0, y=2.0), Point(x=0.0, y=3.0))
    )


@pytest.mark.parametrize("count", (0, 1, 2, 3, 5))
def test_only_four_points_can_be_a_quadrilateral(count: int) -> None:
    assert not is_convex_quadrilateral([Point(x=float(i), y=0.0) for i in range(count)])


def test_the_order_is_rejected_whichever_way_it_winds() -> None:
    """Clockwise and anticlockwise are both convex; only crossings are not."""
    assert is_convex_quadrilateral(tuple(reversed(IMAGE_CORNERS)))


# ===========================================================================
# The stage
# ===========================================================================

from src.calibration.calibration import (  # noqa: E402
    CONFIG_KEY_MAX_CHECK_ERROR,
    CONFIG_KEY_MIN_CONFIDENCE,
    CalibrationError,
    CourtBoundary,
    CourtCalibration,
    CrossLineCheck,
)
from src.calibration.cli import (  # noqa: E402
    EXIT_FAILED,
    EXIT_RESOLVED,
    EXIT_UNRESOLVED,
    describe,
    main,
    parse_check,
    parse_segment,
)
from src.courtmodel.model import CourtModel  # noqa: E402
from src.dataset.io import read_dataset, write_dataset  # noqa: E402
from src.dataset.schema import (  # noqa: E402
    ClipMetadata,
    CourtLineSegment,
    Dataset,
    Size,
)

SETTINGS = {
    CONFIG_KEY_MIN_CONFIDENCE: 0.5,
    CONFIG_KEY_MAX_CHECK_ERROR: 0.5,
}

# The same end-camera view as above, expressed as lines rather than corners.
# The sidelines are given right-first on purpose: which is left is the stage's
# job to work out, and passing them in the obvious order would not test it.
NEAR_BASELINE = (Point(x=0.0, y=650.0), Point(x=1280.0, y=650.0))
FAR_BASELINE = (Point(x=0.0, y=300.0), Point(x=1280.0, y=300.0))
RIGHT_SIDELINE = (Point(x=928.0, y=650.0), Point(x=815.0, y=300.0))
LEFT_SIDELINE = (Point(x=352.0, y=650.0), Point(x=465.0, y=300.0))

BOUNDARY = CourtBoundary(
    near_baseline=NEAR_BASELINE,
    far_baseline=FAR_BASELINE,
    first_sideline=RIGHT_SIDELINE,
    second_sideline=LEFT_SIDELINE,
)


class StubConfig:
    """A config object with no loader behind it, keyed on dotted names."""

    def __init__(self, values: dict[str, object]) -> None:
        self._values = dict(values)

    def get(self, key: str) -> object:
        if key not in self._values:
            raise KeyError(f"{key} is not set")
        return self._values[key]


@pytest.fixture(name="stage")
def stage_fixture() -> CourtCalibration:
    return CourtCalibration(StubConfig(SETTINGS))


def cross_line_at(distance: float, stage: CourtCalibration) -> tuple[Point, Point]:
    """Return where a cross line at ``distance`` metres truly lies in pixels."""
    corners = stage.corners_from_boundary(BOUNDARY)
    assert corners is not None
    inverse = fit_transform(list(zip(stage.court_corners, corners)))
    assert inverse is not None
    left = project(inverse, Point(x=0.0, y=distance))
    right = project(inverse, Point(x=stage.court.width, y=distance))
    assert left is not None and right is not None
    return (left, right)


#Construction validates every threshold


def test_an_unset_threshold_fails_at_construction() -> None:
    """Not mid-clip, three frames down, after the video is already open."""
    with pytest.raises(CalibrationError) as error:
        CourtCalibration(StubConfig({CONFIG_KEY_MAX_CHECK_ERROR: 0.5}))
    assert CONFIG_KEY_MIN_CONFIDENCE in str(error.value)
    assert "not available" in str(error.value)


@pytest.mark.parametrize("value", (-0.1, 1.1))
def test_a_confidence_outside_zero_to_one_is_refused(value: float) -> None:
    with pytest.raises(CalibrationError) as error:
        CourtCalibration(StubConfig({**SETTINGS, CONFIG_KEY_MIN_CONFIDENCE: value}))
    assert "between 0 and 1" in str(error.value)


@pytest.mark.parametrize("value", (0.0, -1.0))
def test_a_tolerance_of_zero_or_less_is_refused(value: float) -> None:
    """Zero tolerance would divide by zero and report every line as perfect."""
    with pytest.raises(CalibrationError) as error:
        CourtCalibration(StubConfig({**SETTINGS, CONFIG_KEY_MAX_CHECK_ERROR: value}))
    assert "greater than 0" in str(error.value)


@pytest.mark.parametrize("value", ("0.5", None, True))
def test_a_threshold_that_is_not_a_number_is_refused(value: object) -> None:
    """``True`` included: it is an int in Python and 1.0 is a plausible-looking
    confidence, so a boolean slipping through would be invisible."""
    with pytest.raises(CalibrationError) as error:
        CourtCalibration(StubConfig({**SETTINGS, CONFIG_KEY_MIN_CONFIDENCE: value}))
    assert "must be a number" in str(error.value)


def test_nothing_is_computed_in_the_constructor(stage: CourtCalibration) -> None:
    """The runner builds every stage and fails on config before touching data."""
    assert stage.court == CourtModel()


#The court's own corners come from CourtModel


def test_the_court_corners_are_read_from_the_model(stage: CourtCalibration) -> None:
    assert stage.court_corners == (
        Point(x=0.0, y=0.0),
        Point(x=9.0, y=0.0),
        Point(x=9.0, y=18.0),
        Point(x=0.0, y=18.0),
    )


def test_a_different_court_moves_the_corners() -> None:
    """NFR-R5: no dimension is restated here, so changing the court changes these."""
    small = CourtCalibration(StubConfig(SETTINGS), court=CourtModel(width=8.0, half_length=8.0))
    assert small.court_corners[2] == Point(x=8.0, y=16.0)


#Working out which corner is which


def test_the_corners_come_back_in_traversal_order(stage: CourtCalibration) -> None:
    """Near-left first, derived from the image and not from the argument order."""
    corners = stage.corners_from_boundary(BOUNDARY)
    assert corners == (
        Point(x=352.0, y=650.0),
        Point(x=928.0, y=650.0),
        Point(x=815.0, y=300.0),
        Point(x=465.0, y=300.0),
    )


def test_the_sidelines_may_arrive_in_either_order(stage: CourtCalibration) -> None:
    swapped = CourtBoundary(
        near_baseline=NEAR_BASELINE,
        far_baseline=FAR_BASELINE,
        first_sideline=LEFT_SIDELINE,
        second_sideline=RIGHT_SIDELINE,
    )
    assert stage.corners_from_boundary(swapped) == stage.corners_from_boundary(BOUNDARY)


def test_the_baselines_may_arrive_in_either_order(stage: CourtCalibration) -> None:
    """Near is the one lower in the frame, whichever argument it was passed as."""
    swapped = CourtBoundary(
        near_baseline=FAR_BASELINE,
        far_baseline=NEAR_BASELINE,
        first_sideline=RIGHT_SIDELINE,
        second_sideline=LEFT_SIDELINE,
    )
    assert stage.corners_from_boundary(swapped) == stage.corners_from_boundary(BOUNDARY)


def test_parallel_bounding_lines_have_no_corner(stage: CourtCalibration) -> None:
    parallel = CourtBoundary(
        near_baseline=NEAR_BASELINE,
        far_baseline=FAR_BASELINE,
        first_sideline=(Point(x=0.0, y=500.0), Point(x=1280.0, y=500.0)),
        second_sideline=LEFT_SIDELINE,
    )
    assert stage.corners_from_boundary(parallel) is None


def test_a_clip_with_no_corner_reports_rather_than_raising(
    stage: CourtCalibration,
) -> None:
    parallel = CourtBoundary(
        near_baseline=NEAR_BASELINE,
        far_baseline=FAR_BASELINE,
        first_sideline=(Point(x=0.0, y=500.0), Point(x=1280.0, y=500.0)),
        second_sideline=LEFT_SIDELINE,
    )
    result = stage.calibrate(parallel)
    assert not result.is_resolved
    assert result.transform is None
    assert "do not cross" in " ".join(result.notes)


#The gates


def test_a_camera_in_front_of_the_court_is_rejected(stage: CourtCalibration) -> None:
    """The far baseline spanning more pixels than the near one is impossible.

    Built by mirroring the sidelines vertically, which is what a camera on the
    wrong side of the net would see.
    """
    inverted = CourtBoundary(
        near_baseline=NEAR_BASELINE,
        far_baseline=FAR_BASELINE,
        first_sideline=(Point(x=465.0, y=650.0), Point(x=352.0, y=300.0)),
        second_sideline=(Point(x=815.0, y=650.0), Point(x=928.0, y=300.0)),
    )
    result = stage.calibrate(inverted)
    assert not result.is_resolved
    assert result.transform is None
    assert "always sees the near one wider" in " ".join(result.notes)


def test_crossing_sidelines_are_rejected(stage: CourtCalibration) -> None:
    """Two sidelines that cross between the baselines make a bow tie.

    The only route to the convexity gate through this stage's own API, and it
    had no test until a mutation run showed that deleting the gate changed
    nothing. The corner derivation assigns left and right by image x, so it
    cannot produce a crossed order on its own — but left and right are carried
    to the far baseline by which sideline they came from, so sidelines that swap
    sides on the way up put far-left to the right of far-right.

    Two misdetected lines crossing inside the court is ordinary footage, not a
    contrived input, which is why the gate is not dead code.
    """
    crossing = CourtBoundary(
        near_baseline=NEAR_BASELINE,
        far_baseline=FAR_BASELINE,
        first_sideline=(Point(x=352.0, y=650.0), Point(x=815.0, y=300.0)),
        second_sideline=(Point(x=928.0, y=650.0), Point(x=465.0, y=300.0)),
    )
    corners = stage.corners_from_boundary(crossing)
    assert corners is not None, "all four pairs still cross, so corners exist"

    result = stage.calibrate(crossing)
    assert not result.is_resolved
    assert result.transform is None
    assert "map the court inside out" in " ".join(result.notes)


def test_a_bow_tie_would_otherwise_fit_perfectly(stage: CourtCalibration) -> None:
    """Why the gate cannot be left to the residual: the solver likes bow ties."""
    crossing = CourtBoundary(
        near_baseline=NEAR_BASELINE,
        far_baseline=FAR_BASELINE,
        first_sideline=(Point(x=352.0, y=650.0), Point(x=815.0, y=300.0)),
        second_sideline=(Point(x=928.0, y=650.0), Point(x=465.0, y=300.0)),
    )
    corners = stage.corners_from_boundary(crossing)
    assert corners is not None

    fitted = fit_transform(list(zip(corners, stage.court_corners)))
    assert fitted is not None
    assert max(residuals(fitted, list(zip(corners, stage.court_corners)))) < EXACT


def test_the_gate_runs_before_the_solver(stage: CourtCalibration) -> None:
    """A rejected arrangement produces no transform at all, not a bad one."""
    inverted = CourtBoundary(
        near_baseline=NEAR_BASELINE,
        far_baseline=FAR_BASELINE,
        first_sideline=(Point(x=465.0, y=650.0), Point(x=352.0, y=300.0)),
        second_sideline=(Point(x=815.0, y=650.0), Point(x=928.0, y=300.0)),
    )
    result = stage.calibrate(inverted)
    assert result.transform is None
    assert result.corners is not None, "the corners are still reported, for inspection"


#Confidence comes from the lines held out of the fit


def test_a_calibration_nothing_can_contradict_scores_zero(
    stage: CourtCalibration,
) -> None:
    """The whole point of the design. No check means no evidence, not good news."""
    result = stage.calibrate(BOUNDARY)
    assert result.transform is not None, "the transform is still computed"
    assert result.confidence == 0.0
    assert not result.is_resolved
    assert result.max_check_error is None
    assert "nothing can contradict it" in " ".join(result.notes)


def test_an_agreeing_cross_line_resolves_the_calibration(
    stage: CourtCalibration,
) -> None:
    check = CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 9.0)
    result = stage.calibrate(BOUNDARY, checks=[check])
    assert result.is_resolved
    assert result.confidence > 0.999
    assert result.max_check_error is not None
    assert result.max_check_error < 1e-5


def test_a_disagreeing_cross_line_refuses_the_calibration(
    stage: CourtCalibration,
) -> None:
    """The corners fit perfectly and are still the wrong corners."""
    check = CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 12.0)
    result = stage.calibrate(BOUNDARY, checks=[check])
    assert not result.is_resolved
    assert result.confidence == 0.0
    assert result.check_errors["CENTRE_LINE"] == pytest.approx(3.0, abs=1e-6)
    assert "probably not the court's corners" in " ".join(result.notes)


def test_three_agreeing_cross_lines_are_all_reported(stage: CourtCalibration) -> None:
    checks = [
        CrossLineCheck("NEAR_ATTACK_LINE", cross_line_at(3.0, stage), 3.0),
        CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 9.0),
        CrossLineCheck("FAR_ATTACK_LINE", cross_line_at(15.0, stage), 15.0),
    ]
    result = stage.calibrate(BOUNDARY, checks=checks)
    assert sorted(result.check_errors) == [
        "CENTRE_LINE",
        "FAR_ATTACK_LINE",
        "NEAR_ATTACK_LINE",
    ]
    assert result.is_resolved


def test_the_worst_check_caps_the_confidence(stage: CourtCalibration) -> None:
    """One bad line is not averaged away by two good ones."""
    checks = [
        CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 9.0),
        CrossLineCheck("FAR_ATTACK_LINE", cross_line_at(15.0, stage), 15.0),
        CrossLineCheck("NEAR_ATTACK_LINE", cross_line_at(3.0, stage), 3.25),
    ]
    result = stage.calibrate(BOUNDARY, checks=checks)
    assert result.confidence == pytest.approx(1.0 - 0.25 / 0.5, abs=1e-5)


#FR-4's confidence gates at zero and never caps (2026-12-14)

# A held-out line drawn at the true centre line but claimed a little further up
# the court, so its agreement is strictly between zero and one. A perfect check
# would score 1.0, and 1.0 is also the default detection_confidence: a cap and
# a gate would then be indistinguishable.
CHECK_OFFSET_METRES = 0.1
OFFSET_AGREEMENT = 1.0 - CHECK_OFFSET_METRES / SETTINGS[CONFIG_KEY_MAX_CHECK_ERROR]

# The smallest positive float: as close to zero as FR-4 can get without refusing.
TINIEST_DETECTION_CONFIDENCE = math.ulp(0.0)


def offset_check(stage: CourtCalibration) -> CrossLineCheck:
    """Return a held-out line that agrees well but not perfectly."""
    return CrossLineCheck(
        "CENTRE_LINE", cross_line_at(9.0, stage), 9.0 + CHECK_OFFSET_METRES
    )


@pytest.mark.parametrize(
    "detection_confidence", (1.0, 0.5, 0.01, TINIEST_DETECTION_CONFIDENCE)
)
def test_the_held_out_lines_alone_set_the_confidence(
    stage: CourtCalibration, detection_confidence: float
) -> None:
    """A calibration checked in metres is not marked down by FR-4's pixel fit."""
    result = stage.calibrate(
        BOUNDARY,
        checks=[offset_check(stage)],
        detection_confidence=detection_confidence,
    )
    assert result.confidence == pytest.approx(OFFSET_AGREEMENT, abs=1e-6)
    assert result.is_resolved
    assert result.transform is not None


def test_a_low_detection_confidence_changes_nothing_in_the_result(
    stage: CourtCalibration,
) -> None:
    """Not only the confidence: notes, errors and transform are the same too."""
    confident = stage.calibrate(
        BOUNDARY, checks=[offset_check(stage)], detection_confidence=1.0
    )
    shaky = stage.calibrate(
        BOUNDARY, checks=[offset_check(stage)], detection_confidence=0.01
    )
    assert shaky == confident


def test_a_good_detection_cannot_rescue_disagreeing_lines(
    stage: CourtCalibration,
) -> None:
    """The gate only ever refuses; FR-4 at full confidence lends nothing."""
    check = CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 12.0)
    result = stage.calibrate(BOUNDARY, checks=[check], detection_confidence=1.0)
    assert result.confidence == 0.0
    assert not result.is_resolved


def test_a_refused_detection_is_not_calibrated_even_when_it_would_fit(
    stage: CourtCalibration,
) -> None:
    """FR-4 at zero stood behind none of its labelling, so its lines are not used,
    however well a perfect held-out line would have agreed with them."""
    check = CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 9.0)
    assert stage.calibrate(BOUNDARY, checks=[check]).is_resolved, (
        "the same input must calibrate perfectly when FR-4 stands behind it"
    )

    result = stage.calibrate(BOUNDARY, checks=[check], detection_confidence=0.0)
    assert not result.is_resolved
    assert result.transform is None
    assert result.confidence == 0.0
    assert result.check_errors == {}, "nothing was fitted, so nothing was checked"
    assert result.as_calibration() is None
    assert result.to_court(Point(x=352.0, y=650.0)) is None


def test_a_refused_detection_says_why_in_a_note(stage: CourtCalibration) -> None:
    check = CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 9.0)
    result = stage.calibrate(BOUNDARY, checks=[check], detection_confidence=0.0)
    text = " ".join(result.notes)
    assert "FR-4's confidence is zero" in text
    assert "refused" in text
    assert "nothing to contradict it" in text


def test_a_refused_detection_is_reported_not_raised(stage: CourtCalibration) -> None:
    """Zero is a finding about the footage, not a wiring fault."""
    result = stage.calibrate(BOUNDARY, detection_confidence=0.0)
    assert not result.is_resolved


@pytest.mark.parametrize(
    "detection_confidence",
    (-0.01, 1.01, math.nan, math.inf, -math.inf),
    ids=("below-zero", "above-one", "nan", "inf", "minus-inf"),
)
def test_a_detection_confidence_outside_zero_to_one_is_a_wiring_error(
    stage: CourtCalibration, detection_confidence: float
) -> None:
    """NaN included: every comparison with it is false, so a check written as
    ``< 0 or > 1`` would let it through and calibrate."""
    check = CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 9.0)
    with pytest.raises(
        CalibrationError, match=r"detection_confidence must be between 0 and 1"
    ):
        stage.calibrate(
            BOUNDARY, checks=[check], detection_confidence=detection_confidence
        )


def test_a_bad_detection_confidence_raises_even_on_footage_with_no_corner(
    stage: CourtCalibration,
) -> None:
    """A wiring fault is not hidden behind a footage finding."""
    parallel = CourtBoundary(
        near_baseline=NEAR_BASELINE,
        far_baseline=FAR_BASELINE,
        first_sideline=(Point(x=0.0, y=500.0), Point(x=1280.0, y=500.0)),
        second_sideline=LEFT_SIDELINE,
    )
    with pytest.raises(CalibrationError, match=r"detection_confidence"):
        stage.calibrate(parallel, detection_confidence=2.0)


def test_a_check_on_the_horizon_counts_as_the_worst_error(
    stage: CourtCalibration,
) -> None:
    check = CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 9.0)
    good = stage.calibrate(BOUNDARY, checks=[check])
    assert good.is_resolved

    unplaceable = CrossLineCheck(
        "CENTRE_LINE", (Point(x=0.0, y=300.0), Point(x=1280.0, y=300.0)), 9.0
    )
    result = stage.calibrate(BOUNDARY, checks=[unplaceable])
    assert not result.is_resolved
    assert result.check_errors["CENTRE_LINE"] > 0.5


#Inference is flagged, never priced


def test_a_corner_resting_on_a_predicted_line_is_flagged(
    stage: CourtCalibration,
) -> None:
    check = CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 9.0)
    result = stage.calibrate(
        BOUNDARY, checks=[check], predicted_lines=["FAR_BASELINE"]
    )
    assert result.rests_on_inference
    assert result.predicted_lines == ("FAR_BASELINE",)
    assert "without seeing it" in " ".join(result.notes)


def test_a_flagged_calibration_still_resolves(stage: CourtCalibration) -> None:
    """A flag, not a penalty: any coefficient would be an unmeasured threshold."""
    check = CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 9.0)
    result = stage.calibrate(
        BOUNDARY, checks=[check], predicted_lines=["FAR_BASELINE"]
    )
    assert result.is_resolved


def test_inference_never_scales_the_confidence(stage: CourtCalibration) -> None:
    """Asserted on an imperfect check: at 1.0 a penalty could hide under a clamp,
    and a resolved flag alone would survive any penalty short of the minimum."""
    seen = stage.calibrate(BOUNDARY, checks=[offset_check(stage)])
    inferred = stage.calibrate(
        BOUNDARY,
        checks=[offset_check(stage)],
        predicted_lines=["FAR_BASELINE", "NEAR_BASELINE"],
    )
    assert inferred.confidence == seen.confidence
    assert inferred.is_resolved == seen.is_resolved


def test_nothing_is_flagged_when_every_line_was_seen(stage: CourtCalibration) -> None:
    check = CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 9.0)
    result = stage.calibrate(BOUNDARY, checks=[check])
    assert not result.rests_on_inference
    assert result.predicted_lines == ()


#Using the result


def test_it_places_an_image_point_in_court_metres(stage: CourtCalibration) -> None:
    check = CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 9.0)
    result = stage.calibrate(BOUNDARY, checks=[check])
    placed = result.to_court(Point(x=352.0, y=650.0))
    assert placed is not None
    assert placed.x == pytest.approx(0.0, abs=1e-9)
    assert placed.y == pytest.approx(0.0, abs=1e-9)


def test_an_unresolved_result_places_nothing(stage: CourtCalibration) -> None:
    parallel = CourtBoundary(
        near_baseline=NEAR_BASELINE,
        far_baseline=FAR_BASELINE,
        first_sideline=(Point(x=0.0, y=500.0), Point(x=1280.0, y=500.0)),
        second_sideline=LEFT_SIDELINE,
    )
    assert stage.calibrate(parallel).to_court(Point(x=1.0, y=1.0)) is None


def test_the_corner_residual_is_arithmetic_noise(stage: CourtCalibration) -> None:
    """Exposed for reporting, and this test is why it must never be the confidence."""
    check = CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 9.0)
    result = stage.calibrate(BOUNDARY, checks=[check])
    assert result.transform is not None and result.corners is not None
    assert stage.corner_residual(result.transform, result.corners) < EXACT


#Becoming the dataset record


def test_an_unresolved_result_becomes_no_calibration(stage: CourtCalibration) -> None:
    """`Dataset.calibration` stays None rather than holding an unusable transform."""
    assert stage.calibrate(BOUNDARY).as_calibration() is None


def test_a_resolved_result_becomes_the_dataset_record(
    stage: CourtCalibration,
) -> None:
    check = CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 9.0)
    result = stage.calibrate(BOUNDARY, checks=[check])

    lines = [
        CourtLineSegment(line="NEAR_BASELINE", start=NEAR_BASELINE[0], end=NEAR_BASELINE[1])
    ]
    record = result.as_calibration(court_lines=lines, missing_lines=["FAR_ATTACK_LINE"])
    assert record is not None
    assert record.confidence == result.confidence
    assert record.court_lines == lines
    assert record.missing_lines == ["FAR_ATTACK_LINE"]
    assert record.camera_model is None, "the camera model is FR-4's, not this stage's"


def test_the_record_survives_a_round_trip_through_the_file(
    stage: CourtCalibration, tmp_path
) -> None:
    """The transform is plain lists, so it compares with == after being read."""
    check = CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 9.0)
    record = stage.calibrate(BOUNDARY, checks=[check]).as_calibration()
    assert record is not None

    dataset = Dataset(
        clip=ClipMetadata(
            id="calibration-round-trip",
            source_file="synthetic:calibration",
            duration=1.0,
            frame_rate=30.0,
            resolution=Size(width=1280, height=720),
        ),
        calibration=record,
    )
    path = write_dataset(dataset, tmp_path / "clip.json")
    assert read_dataset(path).calibration == record


#The command line (NFR-R1)


def test_it_parses_a_line() -> None:
    assert parse_segment("1,2,3,4") == (Point(x=1.0, y=2.0), Point(x=3.0, y=4.0))


@pytest.mark.parametrize("text", ("1,2,3", "1,2,3,4,5", "a,b,c,d", ""))
def test_a_malformed_line_names_what_was_typed(text: str) -> None:
    with pytest.raises(ValueError) as error:
        parse_segment(text)
    assert repr(text) in str(error.value)


def test_it_parses_a_check() -> None:
    check = parse_check("CENTRE_LINE:1,2,3,4:9.0")
    assert check.name == "CENTRE_LINE"
    assert check.distance == 9.0
    assert check.segment == (Point(x=1.0, y=2.0), Point(x=3.0, y=4.0))


@pytest.mark.parametrize(
    ("text", "message"),
    (
        # Two fields, not three: the message names the expected shape and the
        # whole text typed.
        ("CENTRE_LINE:1,2,3,4", "a check is NAME:x1,y1,x2,y2:distance, got "
         + repr("CENTRE_LINE:1,2,3,4")),
        # A distance that is not a number: the message names the distance
        # field alone, not Python's bare conversion error.
        ("CENTRE_LINE:1,2,3,4:x", repr("x") + " is not a distance in metres"),
    ),
)
def test_a_malformed_check_is_refused(text: str, message: str) -> None:
    with pytest.raises(ValueError) as error:
        parse_check(text)
    assert message in str(error.value)


@pytest.fixture(name="config_file")
def config_file_fixture(tmp_path):
    path = tmp_path / "calibration.yaml"
    path.write_text(
        "calibration:\n  min_confidence: 0.5\n  max_check_error_metres: 0.5\n"
    )
    return path


def cli_arguments(config_file, check: str | None) -> list[str]:
    """Return a working argv, optionally with a held-out line check."""
    arguments = [
        "--near-baseline", "0,650,1280,650",
        "--far-baseline", "0,300,1280,300",
        "--sideline", "928,650,815,300",
        "--sideline", "352,650,465,300",
        "--config", str(config_file),
    ]
    if check is not None:
        arguments += ["--check", check]
    return arguments


def test_the_cli_exits_zero_on_a_resolved_calibration(
    config_file, stage: CourtCalibration, capsys
) -> None:
    left, right = cross_line_at(9.0, stage)
    check = f"CENTRE_LINE:{left.x},{left.y},{right.x},{right.y}:9.0"
    assert main(cli_arguments(config_file, check)) == EXIT_RESOLVED
    assert '"isResolved": true' in capsys.readouterr().out


def test_the_cli_exits_two_when_nothing_can_check_the_fit(
    config_file, capsys
) -> None:
    """An unverifiable calibration is a finding, not a crash."""
    assert main(cli_arguments(config_file, None)) == EXIT_UNRESOLVED
    assert '"isResolved": false' in capsys.readouterr().out


def test_the_cli_exits_two_when_fr4_refused(
    config_file, stage: CourtCalibration, capsys
) -> None:
    """Zero is FR-4 refusing: a finding, even with a perfect held-out line."""
    left, right = cross_line_at(9.0, stage)
    check = f"CENTRE_LINE:{left.x},{left.y},{right.x},{right.y}:9.0"
    arguments = cli_arguments(config_file, check) + ["--detection-confidence", "0"]
    assert main(arguments) == EXIT_UNRESOLVED
    out = capsys.readouterr().out
    assert '"isResolved": false' in out
    assert "FR-4's confidence is zero" in out


def test_the_cli_resolves_a_low_but_nonzero_detection(
    config_file, stage: CourtCalibration, capsys
) -> None:
    left, right = cross_line_at(9.0, stage)
    check = f"CENTRE_LINE:{left.x},{left.y},{right.x},{right.y}:9.0"
    arguments = cli_arguments(config_file, check) + ["--detection-confidence", "0.01"]
    assert main(arguments) == EXIT_RESOLVED
    assert '"isResolved": true' in capsys.readouterr().out


@pytest.mark.parametrize("value", ("1.5", "-0.5", "nan"))
def test_the_cli_exits_one_on_a_detection_confidence_out_of_range(
    config_file, capsys, value: str
) -> None:
    """A wiring fault: an error line naming the argument, not a traceback."""
    arguments = cli_arguments(config_file, None) + ["--detection-confidence", value]
    assert main(arguments) == EXIT_FAILED
    out = capsys.readouterr().out
    assert out.startswith("error:")
    assert "detection_confidence must be between 0 and 1" in out


def test_the_cli_exits_one_on_a_malformed_line(config_file, capsys) -> None:
    arguments = cli_arguments(config_file, None)
    arguments[1] = "0,650"
    assert main(arguments) == EXIT_FAILED
    assert "four comma-separated numbers" in capsys.readouterr().out


def test_the_cli_needs_exactly_two_sidelines(config_file, capsys) -> None:
    """Checked before the boundary is built: one sideline would be used twice."""
    arguments = [
        "--near-baseline", "0,650,1280,650",
        "--far-baseline", "0,300,1280,300",
        "--sideline", "928,650,815,300",
        "--config", str(config_file),
    ]
    assert main(arguments) == EXIT_FAILED
    assert "needed exactly twice" in capsys.readouterr().out


def test_the_cli_exits_one_on_a_missing_config(tmp_path, capsys) -> None:
    arguments = cli_arguments(tmp_path / "absent.yaml", None)
    assert main(arguments) == EXIT_FAILED
    assert "error:" in capsys.readouterr().out


def test_the_summary_reports_every_field_a_caller_needs(
    stage: CourtCalibration,
) -> None:
    check = CrossLineCheck("CENTRE_LINE", cross_line_at(9.0, stage), 9.0)
    summary = describe(stage.calibrate(BOUNDARY, checks=[check]))
    assert set(summary) == {
        "isResolved",
        "confidence",
        "restsOnInference",
        "corners",
        "transform",
        "checkErrors",
        "maxCheckError",
        "predictedLines",
        "notes",
    }
