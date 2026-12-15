"""Tests for court line detection (FR-4).

Every test but the integration section runs with no video, no image, no
OpenCV and no numpy: ``CourtDetector`` talks to a ``LineDetector`` Protocol,
and the classification works on ``LineSegment`` values the tests build
themselves (NFR-R8).

The synthetic frames are generated *from* a camera model, which is what makes
the interesting case testable without footage: a horizontal placed off the
floor plane — the net's lower edge — can be put in every frame at a known
offset and the detector must refuse to call it a court line.

Court lines are drawn from one side line to the other at their row, as painted
lines are, so the spanning check passes them and only what a test is about can
fail it. The frames are many and identical unless a test is about the split
into even and odd halves: one frame cannot be split, and scores zero.
"""

from __future__ import annotations

import math
import re

from pathlib import Path

import pytest

from src.court.detector import (
    CONFIG_KEY_BAND_MARGIN,
    CONFIG_KEY_MAX_CROSS_ANGLE,
    CONFIG_KEY_MAX_DISAGREEMENT,
    CONFIG_KEY_MAX_FIT_RESIDUAL,
    CONFIG_KEY_MAX_OVERHANG,
    CONFIG_KEY_MERGE_TOLERANCE,
    CONFIG_KEY_MIN_COVERAGE,
    CONFIG_KEY_MIN_FRAME_SUPPORT,
    CONFIG_KEY_MIN_LINE_LENGTH,
    CONFIG_KEY_MIN_SIDE_ANGLE,
    CourtDetection,
    CourtDetector,
    CourtError,
    LineSegment,
    _wrap_degrees,
)
from src.court.perspective import PerspectiveModel, fit
from src.courtmodel.model import CORNER_LINES, CourtLine, CourtModel
from src.dataset.schema import Point, Size

FRAME = Size(width=1280, height=720)

DEFAULTS = {
    CONFIG_KEY_MIN_LINE_LENGTH: 0.15,
    CONFIG_KEY_MAX_CROSS_ANGLE: 25.0,
    CONFIG_KEY_MIN_SIDE_ANGLE: 50.0,
    # The shipped value: every sampling of rally_0001 and rally_0011 labels
    # correctly from 6 to 12, and at 14 rally_0011's far baseline merges into
    # the net.
    CONFIG_KEY_MERGE_TOLERANCE: 10.0,
    CONFIG_KEY_MIN_FRAME_SUPPORT: 0.6,
    CONFIG_KEY_MAX_FIT_RESIDUAL: 2.5,
    # Between court lines (0.99 or more) and the floor arrows (0.24-0.53),
    # measured on rally_0001 and rally_0011.
    CONFIG_KEY_MIN_COVERAGE: 0.8,
    # Between court lines (0.012 at most) and the net and banner (0.16 or
    # more), measured on the same two clips.
    CONFIG_KEY_MAX_OVERHANG: 0.05,
    # The shipped value, between correct labellings' half-sample disagreement
    # (1.8 px at most) and wrong ones' (13.7 px or more), on the same clips.
    CONFIG_KEY_MAX_DISAGREEMENT: 5.0,
    # The shipped value, the 10 px the band had when it borrowed the merge
    # tolerance. On rally_0001 and rally_0011 the court lines sit 8 px or more
    # inside the band, and the net and banner lie 6-10 px outside it.
    CONFIG_KEY_BAND_MARGIN: 10.0,
}

# How far the net's tape and the banner run past both side lines on the two
# measured clips, as a fraction of the court's width at their row.
NET_OVERHANG_FRACTION = 0.16

# The middle of the floor arrows' measured coverage, 0.24-0.53.
FLOOR_GRAPHIC_COVERAGE = 0.4

# The camera fitted to the reference clip, to 0.44px across four lines.
REFERENCE_CAMERA = PerspectiveModel(a=-369.0, b=38982.0, c=36.78, max_residual=0.0)

# The net's lower edge on that clip: persistent, unoccluded, and 17px from
# where the far baseline belongs.
NET_EDGE_Y = 326.0


# A key the config declares but does not set. The stub's error deliberately
# does not name the key, so a test that finds the key in the message has
# found it in the stage's own message.
UNSET = object()


class StubConfig:
    """Minimal stand-in for the config object: dotted keys, no defaults."""

    def __init__(self, **overrides: object) -> None:
        self._values = dict(DEFAULTS)
        self._values.update(overrides)
        self.requested: list[str] = []

    def get(self, key: str) -> object:
        self.requested.append(key)
        if key not in self._values:
            raise KeyError(key)
        if self._values[key] is UNSET:
            raise LookupError("declared but not set")
        return self._values[key]


# The OpenCV detector's five keys, by the name of the constant ``src.court.hough``
# exports for each. That module imports cv2, so it is reached through the
# ``hough`` fixture and the constants are looked up on it there; a renamed
# constant fails as an AttributeError rather than reading a stale string.
HOUGH_VALUES = {
    "CONFIG_KEY_CANNY_LOW": 60,
    "CONFIG_KEY_CANNY_HIGH": 180,
    "CONFIG_KEY_HOUGH_THRESHOLD": 80,
    "CONFIG_KEY_HOUGH_MIN_LENGTH": 90,
    "CONFIG_KEY_HOUGH_MAX_GAP": 12,
}


class StubHoughConfig:
    """Config for the OpenCV detector's own five keys, no defaults."""

    def __init__(self, hough, **overrides: object) -> None:
        self._values = {
            getattr(hough, name): value for name, value in HOUGH_VALUES.items()
        }
        for name, value in overrides.items():
            self._values[getattr(hough, name)] = value

    def get(self, key: str) -> object:
        if key not in self._values:
            raise KeyError(key)
        if self._values[key] is UNSET:
            raise LookupError("declared but not set")
        return self._values[key]


class StubLineDetector:
    """Returns a prepared set of segments per frame, so no image is needed."""

    def __init__(self, frames: list[list[LineSegment]]) -> None:
        self._frames = frames
        self.calls = 0

    def detect(self, image: object) -> tuple[LineSegment, ...]:
        segments = self._frames[self.calls]
        self.calls += 1
        return tuple(segments)


def cross(y: float, x0: float = 200.0, x1: float = 1000.0) -> LineSegment:
    """A horizontal segment at an image row, long enough to be a court line."""
    return LineSegment(start=Point(x=x0, y=y), end=Point(x=x1, y=y))


def left_side() -> LineSegment:
    """A sideline on the camera's left, steep enough to be one."""
    return LineSegment(start=Point(x=100.0, y=700.0), end=Point(x=300.0, y=300.0))


def right_side() -> LineSegment:
    """A sideline on the camera's right."""
    return LineSegment(start=Point(x=1100.0, y=700.0), end=Point(x=900.0, y=300.0))


def side_column(segment: LineSegment, row: float) -> float:
    """Return the column where a side line, extended, crosses an image row."""
    slope = (segment.end.x - segment.start.x) / (segment.end.y - segment.start.y)
    return segment.start.x + slope * (row - segment.start.y)


def court_span(row: float) -> tuple[float, float]:
    """Return the left and right side lines' columns at an image row."""
    return side_column(left_side(), row), side_column(right_side(), row)


def court_cross(row: float) -> LineSegment:
    """A cross line painted from one side line to the other, as a court line is."""
    left, right = court_span(row)
    return cross(row, x0=left, x1=right)


def spanning(
    row: float, *, left_overhang: float = 0.0, right_overhang: float = 0.0,
    coverage: float = 1.0,
) -> LineSegment:
    """A horizontal at a row, sized as fractions of the court's width there.

    ``coverage`` below one shrinks it about the court's centre; the overhangs
    extend it past the left and right side lines.
    """
    left, right = court_span(row)
    width = right - left
    centre = (left + right) / 2.0
    half = width * coverage / 2.0
    return cross(
        row,
        x0=centre - half - left_overhang * width,
        x1=centre + half + right_overhang * width,
    )


def court_rows(court: CourtModel | None = None) -> dict[CourtLine, float]:
    """Return the image row each cross line projects to under the reference camera."""
    model = CourtModel() if court is None else court
    return {
        line: REFERENCE_CAMERA.image_y(model.line_distance(line))
        for line in model.cross_lines()
    }


def frames_of(
    *,
    include: list[CourtLine] | None = None,
    extra_rows: list[float] | None = None,
    sides: bool = True,
    count: int = 10,
) -> list[list[LineSegment]]:
    """Build identical frames holding the chosen court lines and any extras."""
    rows = court_rows()
    chosen = list(rows) if include is None else include
    segments = [court_cross(rows[line]) for line in chosen]
    segments.extend(court_cross(row) for row in (extra_rows or []))
    if sides:
        segments.extend([left_side(), right_side()])
    return [list(segments) for _ in range(count)]


def detect(frames: list[list[LineSegment]], **config: object) -> CourtDetection:
    """Run the detector over prepared frames."""
    return CourtDetector(StubConfig(**config)).classify(frames, FRAME)


# -- LineSegment geometry -----------------------------------------------------


def test_length_is_euclidean():
    segment = LineSegment(start=Point(x=0.0, y=0.0), end=Point(x=3.0, y=4.0))
    assert segment.length == pytest.approx(5.0)


def test_a_horizontal_segment_has_zero_angle():
    assert cross(100.0).angle_degrees == pytest.approx(0.0)


def test_angle_ignores_the_direction_a_detector_reported():
    forward = LineSegment(start=Point(x=0.0, y=0.0), end=Point(x=10.0, y=10.0))
    backward = LineSegment(start=Point(x=10.0, y=10.0), end=Point(x=0.0, y=0.0))
    assert forward.angle_degrees == pytest.approx(backward.angle_degrees)


def test_a_vertical_segment_has_a_ninety_degree_angle():
    segment = LineSegment(start=Point(x=5.0, y=0.0), end=Point(x=5.0, y=50.0))
    assert abs(segment.angle_degrees) == pytest.approx(90.0)


def test_angle_stays_within_plus_or_minus_ninety():
    for segment in (left_side(), right_side(), cross(10.0)):
        assert -90.0 < segment.angle_degrees <= 90.0


def test_midpoint_is_halfway():
    segment = LineSegment(start=Point(x=0.0, y=0.0), end=Point(x=10.0, y=20.0))
    assert (segment.midpoint.x, segment.midpoint.y) == (5.0, 10.0)


# -- the camera model ---------------------------------------------------------


def test_fit_recovers_a_known_camera():
    rows = [REFERENCE_CAMERA.image_y(d) for d in (0.0, 6.0, 9.0, 12.0, 18.0)]
    model = fit([0.0, 6.0, 9.0, 12.0, 18.0], rows)
    assert model.max_residual < 0.01


def test_fit_predicts_a_line_it_was_not_given():
    model = fit([0.0, 6.0, 9.0, 12.0], [REFERENCE_CAMERA.image_y(d) for d in (0, 6, 9, 12)])
    assert model.image_y(18.0) == pytest.approx(REFERENCE_CAMERA.image_y(18.0), abs=1.0)


def test_fit_needs_four_lines():
    """Three would fix three parameters exactly, so no residual could disagree."""
    assert fit([0.0, 6.0, 9.0], [691.0, 542.0, 482.0]) is None


def test_fit_accepts_exactly_four():
    assert fit([0.0, 6.0, 9.0, 12.0], [691.0, 542.0, 482.0, 430.0]) is not None


def test_the_reference_clip_lines_fit_to_under_a_pixel():
    """The four lines confirmed by eye on rally_0001."""
    model = fit([0.0, 6.0, 9.0, 12.0], [691.0, 542.0, 482.0, 430.0])
    assert model.max_residual < 1.0


def test_the_net_edge_costs_far_more_residual_than_the_true_line():
    """3.9px against 0.5px: the whole reason FR-4 fits a camera at all."""
    with_net = fit([0.0, 6.0, 9.0, 12.0, 18.0], [691.0, 542.0, 482.0, 430.0, 326.0])
    with_line = fit([0.0, 6.0, 9.0, 12.0, 18.0], [691.0, 542.0, 482.0, 430.0, 341.0])
    assert with_net.max_residual > 5.0 * with_line.max_residual


def test_fit_rejects_mismatched_input_lengths():
    with pytest.raises(ValueError):
        fit([0.0, 6.0, 9.0, 12.0], [1.0, 2.0, 3.0])


def test_fit_rejects_repeated_distances():
    with pytest.raises(ValueError):
        fit([0.0, 6.0, 6.0, 12.0], [691.0, 542.0, 482.0, 430.0])


def test_is_consistent_compares_against_a_tolerance():
    model = PerspectiveModel(a=0.0, b=1.0, c=1.0, max_residual=3.0)
    assert model.is_consistent(3.0)
    assert not model.is_consistent(2.9)


# -- construction and config --------------------------------------------------


def test_reads_only_its_own_keys():
    config = StubConfig()
    CourtDetector(config)
    assert set(config.requested) == set(DEFAULTS)


# Every key CourtDetector reads, so each guard below is checked on each key.
DETECTOR_KEYS = sorted(DEFAULTS)

# Values that are not a number at all; each must be refused by type, not by a
# range check that happens to catch it.
NOT_NUMBERS = [True, False, "5", None, [5.0]]

# Numbers that are not finite. NaN fails every comparison, so a range check
# written as ``value <= 0`` lets it through; infinity passes any lower bound.
NOT_FINITE = [math.nan, math.inf, -math.inf]


@pytest.mark.parametrize("key", DETECTOR_KEYS)
def test_an_unset_key_fails_at_construction_naming_it(key: str):
    with pytest.raises(CourtError, match=f"^{re.escape(key)} is not available"):
        CourtDetector(StubConfig(**{key: UNSET}))


@pytest.mark.parametrize("key", DETECTOR_KEYS)
def test_an_absent_key_fails_at_construction_naming_it(key: str):
    values = {k: v for k, v in DEFAULTS.items() if k != key}

    class Without(StubConfig):
        def __init__(self) -> None:
            super().__init__()
            self._values = values

    with pytest.raises(CourtError, match=f"^{re.escape(key)} is not available"):
        CourtDetector(Without())


@pytest.mark.parametrize("value", NOT_NUMBERS, ids=repr)
@pytest.mark.parametrize("key", DETECTOR_KEYS)
def test_a_key_that_is_not_a_number_fails_naming_it(key: str, value: object):
    """A boolean too: ``true`` in the file would otherwise read as 1.0."""
    with pytest.raises(CourtError, match=f"^{re.escape(key)} must be a number"):
        CourtDetector(StubConfig(**{key: value}))


@pytest.mark.parametrize("value", NOT_FINITE, ids=repr)
@pytest.mark.parametrize("key", DETECTOR_KEYS)
def test_a_key_that_is_not_finite_fails_naming_it(key: str, value: float):
    with pytest.raises(
        CourtError, match=f"^{re.escape(key)} must be a finite number"
    ):
        CourtDetector(StubConfig(**{key: value}))


# A whole-number value inside every key's range, so an int is tested on its
# own merits and not refused for its size.
WHOLE_VALUES = {
    CONFIG_KEY_MIN_LINE_LENGTH: 1,
    CONFIG_KEY_MAX_CROSS_ANGLE: 25,
    CONFIG_KEY_MIN_SIDE_ANGLE: 50,
    CONFIG_KEY_MERGE_TOLERANCE: 10,
    CONFIG_KEY_MIN_FRAME_SUPPORT: 1,
    CONFIG_KEY_MAX_FIT_RESIDUAL: 3,
    CONFIG_KEY_MIN_COVERAGE: 1,
    CONFIG_KEY_MAX_OVERHANG: 0,
    CONFIG_KEY_MAX_DISAGREEMENT: 5,
    CONFIG_KEY_BAND_MARGIN: 0,
}


def test_whole_values_cover_every_key():
    """The precondition for the test after it."""
    assert set(WHOLE_VALUES) == set(DEFAULTS)
    assert all(type(value) is int for value in WHOLE_VALUES.values())


@pytest.mark.parametrize("key", DETECTOR_KEYS)
def test_a_whole_number_is_accepted_for_every_key(key: str):
    """YAML reads ``5`` as an int; the stage must not insist on ``5.0``."""
    config = StubConfig(**{key: WHOLE_VALUES[key]})
    CourtDetector(config)
    assert key in config.requested


def test_whole_number_tolerances_label_a_court_as_their_float_equivalents_do():
    whole = {
        key: WHOLE_VALUES[key]
        for key in (
            CONFIG_KEY_MAX_CROSS_ANGLE,
            CONFIG_KEY_MIN_SIDE_ANGLE,
            CONFIG_KEY_MERGE_TOLERANCE,
            CONFIG_KEY_MAX_DISAGREEMENT,
        )
    }
    as_floats = {key: float(value) for key, value in whole.items()}
    from_ints = detect(frames_of(), **whole)
    from_floats = detect(frames_of(), **as_floats)
    assert from_ints.is_resolved
    assert from_ints.lines == from_floats.lines
    assert from_ints.confidence == from_floats.confidence


@pytest.mark.parametrize("value", [0.0, -0.1, 1.5])
def test_rejects_an_out_of_range_length_fraction(value: float):
    with pytest.raises(CourtError):
        CourtDetector(StubConfig(**{CONFIG_KEY_MIN_LINE_LENGTH: value}))


@pytest.mark.parametrize("value", [0.0, 90.0, -5.0])
def test_rejects_an_out_of_range_cross_angle(value: float):
    with pytest.raises(CourtError):
        CourtDetector(StubConfig(**{CONFIG_KEY_MAX_CROSS_ANGLE: value}))


def test_rejects_a_side_angle_below_the_cross_angle():
    """Otherwise a segment would be both a cross line and a side line."""
    with pytest.raises(CourtError) as caught:
        CourtDetector(
            StubConfig(
                **{CONFIG_KEY_MAX_CROSS_ANGLE: 60.0, CONFIG_KEY_MIN_SIDE_ANGLE: 50.0}
            )
        )
    assert CONFIG_KEY_MIN_SIDE_ANGLE in str(caught.value)
    assert CONFIG_KEY_MAX_CROSS_ANGLE in str(caught.value)


def test_rejects_equal_angle_bounds():
    with pytest.raises(CourtError):
        CourtDetector(
            StubConfig(
                **{CONFIG_KEY_MAX_CROSS_ANGLE: 25.0, CONFIG_KEY_MIN_SIDE_ANGLE: 25.0}
            )
        )


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_rejects_a_non_positive_merge_tolerance(value: float):
    with pytest.raises(CourtError):
        CourtDetector(StubConfig(**{CONFIG_KEY_MERGE_TOLERANCE: value}))


@pytest.mark.parametrize("value", [0.0, 1.5, -0.2])
def test_rejects_an_out_of_range_frame_support(value: float):
    with pytest.raises(CourtError):
        CourtDetector(StubConfig(**{CONFIG_KEY_MIN_FRAME_SUPPORT: value}))


def test_rejects_a_non_positive_fit_residual():
    with pytest.raises(CourtError):
        CourtDetector(StubConfig(**{CONFIG_KEY_MAX_FIT_RESIDUAL: 0.0}))


def test_construction_does_not_touch_the_detector():
    stub = StubLineDetector([[]])
    CourtDetector(StubConfig(), detector=stub)
    assert stub.calls == 0


def test_court_is_exposed():
    assert isinstance(CourtDetector(StubConfig()).court, CourtModel)


# -- the clean case -----------------------------------------------------------


def test_a_full_court_resolves():
    detection = detect(frames_of())
    assert detection.is_resolved


def test_a_full_court_finds_every_line():
    detection = detect(frames_of())
    assert len(detection.lines) == 7


def test_every_cross_line_is_labelled_correctly():
    rows = court_rows()
    detection = detect(frames_of())
    for line, row in rows.items():
        assert detection.lines[line].midpoint.y == pytest.approx(row, abs=1.0)


def test_the_left_sideline_is_the_one_on_the_cameras_left():
    detection = detect(frames_of())
    left = detection.lines[CourtLine.LEFT_SIDELINE]
    right = detection.lines[CourtLine.RIGHT_SIDELINE]
    assert left.midpoint.x < right.midpoint.x


def test_a_full_court_fits_a_camera_model():
    detection = detect(frames_of())
    assert detection.model is not None
    assert detection.model.max_residual < 1.0


def test_a_full_court_is_confident():
    assert detect(frames_of()).confidence > 0.9


def test_every_line_has_full_frame_support():
    detection = detect(frames_of())
    assert all(value == pytest.approx(1.0) for value in detection.support.values())


def test_has_corners_is_true_for_a_full_court():
    assert detect(frames_of()).has_corners()


def test_nothing_is_missing_from_a_full_court():
    assert detect(frames_of()).missing() == ()


# -- the net's lower edge -----------------------------------------------------


def test_the_net_edge_is_not_called_a_court_line():
    """The headline case: 17px off the floor plane, in every frame."""
    detection = detect(frames_of(extra_rows=[NET_EDGE_Y]))
    rows = [segment.midpoint.y for segment in detection.lines.values()]
    assert NET_EDGE_Y not in rows


def test_the_net_edge_does_not_displace_the_far_baseline():
    detection = detect(frames_of(extra_rows=[NET_EDGE_Y]))
    expected = court_rows()[CourtLine.FAR_BASELINE]
    assert detection.lines[CourtLine.FAR_BASELINE].midpoint.y == pytest.approx(
        expected, abs=1.0
    )


def test_the_net_edge_is_reported_as_rejected():
    detection = detect(frames_of(extra_rows=[NET_EDGE_Y]))
    assert any(segment.midpoint.y == NET_EDGE_Y for segment in detection.rejected)


def test_a_rejected_near_miss_is_explained_as_the_net():
    detection = detect(frames_of(extra_rows=[NET_EDGE_Y]))
    assert any("net" in note for note in detection.notes)


def test_the_court_still_resolves_with_the_net_present():
    assert detect(frames_of(extra_rows=[NET_EDGE_Y])).is_resolved


def test_a_full_frame_banner_is_rejected_by_the_sideline_band():
    """The DECATHLON board sits above the court, outside the sidelines' span."""
    detection = detect(frames_of(extra_rows=[120.0]))
    assert any("outside the band" in note for note in detection.notes)


# -- an occluded far baseline, as on the reference clip ------------------------


def test_a_missing_far_baseline_leaves_the_court_unresolved():
    detection = detect(
        frames_of(include=[l for l in court_rows() if l is not CourtLine.FAR_BASELINE])
    )
    assert not detection.is_resolved


def test_a_missing_corner_line_is_named():
    detection = detect(
        frames_of(include=[l for l in court_rows() if l is not CourtLine.FAR_BASELINE])
    )
    assert any("FAR_BASELINE" in note for note in detection.notes)


def test_the_model_still_places_a_line_it_never_saw():
    detection = detect(
        frames_of(include=[l for l in court_rows() if l is not CourtLine.FAR_BASELINE])
    )
    predicted = detection.predicted_y(CourtLine.FAR_BASELINE)
    assert predicted == pytest.approx(court_rows()[CourtLine.FAR_BASELINE], abs=2.0)


def test_a_predicted_line_is_not_reported_as_detected():
    """Inference must never be mistaken for detection."""
    detection = detect(
        frames_of(include=[l for l in court_rows() if l is not CourtLine.FAR_BASELINE])
    )
    assert CourtLine.FAR_BASELINE not in detection.lines
    assert CourtLine.FAR_BASELINE in detection.missing()


def test_the_net_edge_is_not_promoted_when_the_far_baseline_is_absent():
    """The exact failure seen on rally_0001 before the camera model existed."""
    detection = detect(
        frames_of(
            include=[l for l in court_rows() if l is not CourtLine.FAR_BASELINE],
            extra_rows=[NET_EDGE_Y],
        )
    )
    assert CourtLine.FAR_BASELINE not in detection.lines


def test_predicted_y_is_none_for_a_sideline():
    """The camera model maps distance along the court, not across it."""
    assert detect(frames_of()).predicted_y(CourtLine.LEFT_SIDELINE) is None


def test_predicted_y_is_none_without_a_model():
    assert CourtDetection().predicted_y(CourtLine.FAR_BASELINE) is None


# -- frame support ------------------------------------------------------------


def test_a_line_in_too_few_frames_is_dropped():
    frames = frames_of(count=10)
    frames[0].append(cross(600.0))
    detection = detect(frames)
    assert all(
        segment.midpoint.y != 600.0 for segment in detection.lines.values()
    )


def test_dropping_an_unsupported_line_is_reported():
    frames = frames_of(count=10)
    frames[0].append(cross(600.0))
    assert any("fewer than" in note for note in detect(frames).notes)


def test_a_line_in_most_frames_is_kept():
    rows = court_rows()
    frames = frames_of(count=10, include=list(rows))
    for frame in frames[:2]:
        frame.remove(court_cross(rows[CourtLine.CENTRE_LINE]))
    detection = detect(frames)
    assert CourtLine.CENTRE_LINE in detection.lines
    assert detection.support[CourtLine.CENTRE_LINE] == pytest.approx(0.8)


def test_support_is_reported_per_line():
    detection = detect(frames_of())
    assert set(detection.support) == set(detection.lines)


def test_confidence_is_capped_by_the_weakest_support():
    rows = court_rows()
    frames = frames_of(count=10, include=list(rows))
    for frame in frames[:3]:
        frame.remove(court_cross(rows[CourtLine.CENTRE_LINE]))
    assert detect(frames).confidence <= 0.7 + 1e-9


# -- merging fragments --------------------------------------------------------


def test_fragments_of_one_line_become_one_line():
    """A Hough transform splits a real line; the stage must not count them twice."""
    rows = court_rows()
    frames = frames_of()
    for frame in frames:
        frame.append(cross(rows[CourtLine.CENTRE_LINE] + 4.0, x0=300.0, x1=900.0))
    assert len(detect(frames).lines) == 7


def test_the_line_runs_to_the_furthest_end_of_its_fragments():
    """The spanning segment, not any one fragment, represents the line.

    Changed with the spanning check: this used to add a fragment running the
    whole frame width, 0-1270px, which now overhangs both side lines and is
    rightly refused. It now overhangs the right side line only.

    The two fragments lie 3 px apart in rows and make up half the group each,
    so the line's angle, a median over pairs of endpoints since 2026-12-15,
    need not be exactly level: pairs from one row to the other lean a little.
    Every such pair leans less than the steepest one, 3 px over the 100 px the
    fragments' left ends are apart, and so does the median; and no endpoint
    lies more than 3 px off the line. Projecting an end onto a line that
    leans that much moves it along the row by at most 3 px times the sine of
    that lean, which is the tolerance. It used to be float precision, which
    held only while the line came out exactly level.
    """
    rows = court_rows()
    row = rows[CourtLine.NEAR_BASELINE]
    left, _ = court_span(row)
    offset_rows, stagger = 3.0, 100.0
    frames = frames_of()
    for frame in frames:
        frame.append(cross(row + offset_rows, x0=left + stagger, x1=1270.0))
    segment = detect(frames).lines[CourtLine.NEAR_BASELINE]
    tolerance = offset_rows * math.sin(math.atan2(offset_rows, stagger))
    assert min(segment.start.x, segment.end.x) == pytest.approx(left, abs=tolerance)
    assert max(segment.start.x, segment.end.x) == pytest.approx(1270.0, abs=tolerance)


# -- what a group's fragments make of the line ---------------------------------
#
# ``_spanning_segment`` documents the line's angle as the median direction over
# every pair of its members' endpoints (since 2026-12-15; it was the median of
# the members' own angles) and its offset as the median of their offsets along
# its normal, with its ends at the furthest
# projections of their endpoints onto it. So a minority of stray fragments
# that joined a group can neither tilt nor shift it, though they can lengthen
# it. Each stray test below first checks that the rule it replaced, joining the
# two furthest endpoints, *would* have moved the line, so the test can fail.

# Strays are added to this many of ``frames_of()``'s ten frames: a minority of
# the group's members in the whole and in each half.
STRAY_FRAMES = 2

# A near-vertical fragment, as a standing player's leg returns one. It leans
# the same way as the left sideline, so it is grouped with it when its rho
# matches, which ``steep_stray`` arranges.
STRAY_LEG_ANGLE_DEGREES = -88.0

# The far baseline's strays on rotation_4 lay 8 px below it, per the docstring;
# inside the 10 px merge tolerance, so they join its group.
STRAY_ROW_OFFSET_PIXELS = 8.0

# How far the cross-line stray runs past the right side line, as a fraction of
# the court's width there: past the 0.05 overhang a court line may have on
# both sides, which one side only is allowed to exceed.
STRAY_OVERHANG_FRACTION = 0.25

# The old rule's tilt and shift, below, are required to exceed these, so the
# stray tests can tell the two rules apart by a wide margin.
OLD_RULE_TILT_DEGREES = 5.0
OLD_RULE_SHIFT_PIXELS = 1.0


def assert_same_segment(found: LineSegment, expected: LineSegment) -> None:
    """Assert two segments have the same ends, either way round, to float precision."""
    ends = {(round(p.x, 6), round(p.y, 6)) for p in (found.start, found.end)}
    wanted = {(round(p.x, 6), round(p.y, 6)) for p in (expected.start, expected.end)}
    assert ends == wanted


def centre_row(segment: LineSegment) -> float:
    """Return where a near-horizontal segment's line crosses the frame's centre column."""
    slope = (segment.end.y - segment.start.y) / (segment.end.x - segment.start.x)
    return segment.start.y + slope * (FRAME.width / 2.0 - segment.start.x)


def steep_stray(side: LineSegment, angle_degrees: float) -> LineSegment:
    """A segment at ``angle_degrees`` with the same rho as ``side``, over the same rows.

    Rho is ``|-dy*x + dx*y|`` for a unit direction (dx, dy); the column at each
    row is solved so it equals ``side``'s.
    """
    theta = math.radians(angle_degrees)
    dx, dy = math.cos(theta), math.sin(theta)

    def column(row: float) -> float:
        return (dx * row - side.rho) / dy

    return LineSegment(
        start=Point(x=column(side.start.y), y=side.start.y),
        end=Point(x=column(side.end.y), y=side.end.y),
    )


def far_baseline_stray() -> LineSegment:
    """A short-of-the-left, past-the-right fragment a few px below the far baseline."""
    row = court_rows()[CourtLine.FAR_BASELINE]
    left, right = court_span(row)
    width = right - left
    return cross(
        row + STRAY_ROW_OFFSET_PIXELS,
        x0=left + width * (1.0 - FLOOR_GRAPHIC_COVERAGE),
        x1=right + width * STRAY_OVERHANG_FRACTION,
    )


def with_strays(stray: LineSegment) -> list[list[LineSegment]]:
    """A full court with ``stray`` added to the first ``STRAY_FRAMES`` frames."""
    frames = frames_of()
    for frame in frames[:STRAY_FRAMES]:
        frame.append(stray)
    return frames


def test_the_leg_stray_joins_the_left_sideline_and_the_old_rule_would_tilt_it():
    """Preconditions: same leaning, same rho, steep enough, and a real tilt to undo."""
    stray = steep_stray(left_side(), STRAY_LEG_ANGLE_DEGREES)
    assert stray.angle_degrees == pytest.approx(STRAY_LEG_ANGLE_DEGREES)
    assert stray.rho == pytest.approx(left_side().rho)
    assert (stray.angle_degrees < 0.0) == (left_side().angle_degrees < 0.0)
    assert abs(stray.angle_degrees) >= DEFAULTS[CONFIG_KEY_MIN_SIDE_ANGLE]
    old = furthest_pair([left_side(), stray])
    assert abs(old.angle_degrees - left_side().angle_degrees) > OLD_RULE_TILT_DEGREES
    assert 2 * STRAY_FRAMES < len(frames_of())


def test_a_steep_stray_in_the_side_lines_group_does_not_tilt_it():
    """The leg fragment shares the sideline's rho; the majority's angle holds."""
    detection = detect(with_strays(steep_stray(left_side(), STRAY_LEG_ANGLE_DEGREES)))
    line = detection.lines[CourtLine.LEFT_SIDELINE]
    # It joined the group: its top end, projected onto the line, reaches
    # higher than the drawn sideline does. Apart, it would change nothing.
    assert min(line.start.y, line.end.y) < min(left_side().start.y, left_side().end.y)
    assert line.angle_degrees == pytest.approx(left_side().angle_degrees, abs=1e-9)
    assert side_column(line, FRAME.height / 2.0) == pytest.approx(
        side_column(left_side(), FRAME.height / 2.0), abs=1e-9
    )
    assert detection.is_resolved


def test_the_cross_stray_joins_the_far_baseline_and_the_old_rule_would_shift_it():
    """Preconditions: within the merge tolerance, past one side line, a real shift."""
    row = court_rows()[CourtLine.FAR_BASELINE]
    stray = far_baseline_stray()
    _, right = court_span(row)
    assert STRAY_ROW_OFFSET_PIXELS < DEFAULTS[CONFIG_KEY_MERGE_TOLERANCE]
    assert stray.end.x > right
    assert stray.end.x < FRAME.width
    old = furthest_pair([court_cross(row), stray])
    assert abs(centre_row(old) - row) > OLD_RULE_SHIFT_PIXELS


def test_stray_fragments_off_a_cross_line_do_not_move_its_row():
    """Two strays 8 px below the far baseline, as on rotation_4, leave it where it is."""
    row = court_rows()[CourtLine.FAR_BASELINE]
    detection = detect(with_strays(far_baseline_stray()))
    line = detection.lines[CourtLine.FAR_BASELINE]
    # It joined the group: the line reaches past the right side line, as only
    # the stray does. Apart, it would change nothing.
    assert max(line.start.x, line.end.x) > court_span(row)[1]
    assert centre_row(line) == pytest.approx(row, abs=1e-9)
    assert line.start.y == pytest.approx(row, abs=1e-9)
    assert line.end.y == pytest.approx(row, abs=1e-9)
    assert detection.is_resolved


def test_a_stray_reaching_past_the_others_lengthens_the_line_along_itself():
    """The far end is the stray's end projected onto the line, not the stray's end."""
    row = court_rows()[CourtLine.FAR_BASELINE]
    stray = far_baseline_stray()
    left, _ = court_span(row)
    line = detect(with_strays(stray)).lines[CourtLine.FAR_BASELINE]
    far_end = max((line.start, line.end), key=lambda point: point.x)
    near_end = min((line.start, line.end), key=lambda point: point.x)
    assert far_end.x == pytest.approx(stray.end.x)
    assert far_end.y == pytest.approx(row, abs=1e-9)
    assert near_end.x == pytest.approx(left)


def test_a_collinear_fragment_past_a_side_lines_end_extends_it_to_that_end():
    """A fragment further up the same sideline moves the top end there, and only that."""
    top = Point(x=side_column(left_side(), 200.0), y=200.0)
    extension = LineSegment(start=left_side().end, end=top)
    frames = frames_of()
    for frame in frames:
        frame.append(extension)
    line = detect(frames).lines[CourtLine.LEFT_SIDELINE]
    assert_same_segment(line, LineSegment(start=left_side().start, end=top))


def test_every_line_drawn_whole_in_every_frame_comes_back_as_drawn():
    """With nothing stray, the median line is the drawn line, ends included."""
    rows = court_rows()
    detection = detect(frames_of())
    drawn = {line: court_cross(row) for line, row in rows.items()}
    drawn[CourtLine.LEFT_SIDELINE] = left_side()
    drawn[CourtLine.RIGHT_SIDELINE] = right_side()
    assert set(detection.lines) == set(drawn)
    for line, segment in drawn.items():
        assert_same_segment(detection.lines[line], segment)


# -- a lean finer than one fragment can show ----------------------------------
#
# ``_spanning_segment`` says a fragment's endpoints are whole pixels, so a
# 110 px fragment of a line leaning -0.3 degrees reads either 0 or -0.51, and a
# median of the fragments' own angles took one or the other; the line's angle
# is now the median direction between pairs of endpoints, which resolves the
# lean finely when fragments lie far apart along it. Japan - Oman's camera is
# rolled -0.34 to -0.61 degrees, measured on the paint.

# The fragment length the docstring's example uses.
LEAN_FRAGMENT_PIXELS = 110.0

# Between fragments, as where a player stands on the line. Any gap would do;
# this one gives the near baseline seven fragments.
LEAN_GAP_PIXELS = 30.0

# The docstring's example, the two ends of the measured roll, and the example
# leaning the other way.
SUB_PIXEL_LEANS = (-0.3, -0.34, -0.61, 0.3)

# A floor graphic's edge crossing the line, inside the cross-angle limit and
# far steeper than any lean above, so an average that let it in would show.
STRAY_TILT_DEGREES = 4.0

# Two such strays in every frame, against the near baseline's seven fragments:
# under the docstring's "about three in ten" in every frame and both halves.
STRAYS_PER_FRAME = 2

# The docstring's bound on the strays the angle withstands.
ANGLE_BREAKDOWN_FRACTION = 0.3

# Half a pixel: what rounding an endpoint to a whole pixel can move it.
HALF_PIXEL = 0.5


def lean_row(lean_degrees: float, column: float) -> float:
    """The row of a near baseline leaning ``lean_degrees`` about the frame's centre."""
    row = court_rows()[CourtLine.NEAR_BASELINE]
    return row + math.tan(math.radians(lean_degrees)) * (column - FRAME.width / 2.0)


def whole_pixel_fragments(lean_degrees: float) -> list[LineSegment]:
    """The leaning near baseline from side line to side line, broken and rounded.

    Each fragment's ends are the true line's points rounded to whole pixels,
    as a Hough transform reports them.
    """
    left, right = court_span(court_rows()[CourtLine.NEAR_BASELINE])
    fragments = []
    column = left
    while column + LEAN_FRAGMENT_PIXELS <= right:
        end = column + LEAN_FRAGMENT_PIXELS
        fragments.append(
            LineSegment(
                start=Point(x=round(column), y=round(lean_row(lean_degrees, column))),
                end=Point(x=round(end), y=round(lean_row(lean_degrees, end))),
            )
        )
        column = end + LEAN_GAP_PIXELS
    return fragments


def court_with_near_baseline(segments: list[LineSegment]) -> list[list[LineSegment]]:
    """A full court whose near baseline is ``segments`` in every frame."""
    others = [line for line in court_rows() if line != CourtLine.NEAR_BASELINE]
    frames = frames_of(include=others)
    for frame in frames:
        frame.extend(segments)
    return frames


def one_pixel_lean_degrees() -> float:
    """One pixel over the near baseline's span: the finest lean whole pixels can express across it."""
    left, right = court_span(court_rows()[CourtLine.NEAR_BASELINE])
    return math.degrees(math.atan2(1.0, right - left))


def row_on(segment: LineSegment, column: float) -> float:
    """Return the row where a near-horizontal segment's line crosses a column."""
    slope = (segment.end.y - segment.start.y) / (segment.end.x - segment.start.x)
    return segment.start.y + slope * (column - segment.start.x)


def tilted_strays(lean_degrees: float) -> list[LineSegment]:
    """Fragments crossing the leaning line at ``STRAY_TILT_DEGREES``, centred on it."""
    left, right = court_span(court_rows()[CourtLine.NEAR_BASELINE])
    rise = math.tan(math.radians(STRAY_TILT_DEGREES)) * LEAN_FRAGMENT_PIXELS / 2.0
    strays = []
    for index in range(STRAYS_PER_FRAME):
        centre = left + (right - left) * (index + 1) / (STRAYS_PER_FRAME + 1)
        middle = lean_row(lean_degrees, centre)
        strays.append(
            LineSegment(
                start=Point(x=round(centre - LEAN_FRAGMENT_PIXELS / 2.0), y=round(middle - rise)),
                end=Point(x=round(centre + LEAN_FRAGMENT_PIXELS / 2.0), y=round(middle + rise)),
            )
        )
    return strays


@pytest.mark.parametrize("lean", SUB_PIXEL_LEANS)
def test_no_whole_pixel_fragment_can_show_a_sub_pixel_lean(lean: float):
    """Precondition: each fragment, and so their median, misses the lean."""
    fragments = whole_pixel_fragments(lean)
    tolerance = one_pixel_lean_degrees()
    assert len(fragments) > 2
    for fragment in fragments:
        assert abs(fragment.angle_degrees - lean) > tolerance
    angles = sorted(fragment.angle_degrees for fragment in fragments)
    middle = len(angles) // 2
    fragment_median = (
        angles[middle] if len(angles) % 2 else (angles[middle - 1] + angles[middle]) / 2.0
    )
    assert abs(fragment_median - lean) > tolerance


@pytest.mark.parametrize("lean", SUB_PIXEL_LEANS)
def test_a_lean_finer_than_a_fragment_shows_is_recovered_to_one_pixel_across_the_court(
    lean: float,
):
    """The line leans as the paint does, though none of its fragments can say so."""
    detection = detect(court_with_near_baseline(whole_pixel_fragments(lean)))
    assert detection.is_resolved
    line = detection.lines[CourtLine.NEAR_BASELINE]
    assert line.angle_degrees == pytest.approx(lean, abs=one_pixel_lean_degrees())


@pytest.mark.parametrize("lean", SUB_PIXEL_LEANS)
def test_a_sub_pixel_lean_puts_both_corners_within_half_a_pixel(lean: float):
    """Where the line meets each side line, the row is the paint's to rounding."""
    detection = detect(court_with_near_baseline(whole_pixel_fragments(lean)))
    line = detection.lines[CourtLine.NEAR_BASELINE]
    for column in court_span(court_rows()[CourtLine.NEAR_BASELINE]):
        assert row_on(line, column) == pytest.approx(
            lean_row(lean, column), abs=HALF_PIXEL
        )


@pytest.mark.parametrize("lean", SUB_PIXEL_LEANS)
def test_the_tilted_strays_are_a_minority_an_average_would_follow(lean: float):
    """Precondition: under three in ten members, yet enough to tilt a mean."""
    fragments = whole_pixel_fragments(lean)
    strays = tilted_strays(lean)
    members = fragments + strays
    assert len(strays) / len(members) < ANGLE_BREAKDOWN_FRACTION
    mean_angle = sum(member.angle_degrees for member in members) / len(members)
    assert abs(mean_angle - lean) > one_pixel_lean_degrees()
    # They join the line's group: their middles lie on it, inside the merge tolerance.
    for stray in strays:
        assert abs(stray.midpoint.y - lean_row(lean, stray.midpoint.x)) < DEFAULTS[
            CONFIG_KEY_MERGE_TOLERANCE
        ]


@pytest.mark.parametrize("lean", SUB_PIXEL_LEANS)
def test_a_minority_of_tilted_strays_does_not_tilt_a_sub_pixel_lean(lean: float):
    """Two crossing fragments in every frame leave the lean where the paint has it."""
    frames = court_with_near_baseline(whole_pixel_fragments(lean) + tilted_strays(lean))
    detection = detect(frames)
    assert detection.is_resolved
    line = detection.lines[CourtLine.NEAR_BASELINE]
    assert line.angle_degrees == pytest.approx(lean, abs=one_pixel_lean_degrees())


# -- a near-vertical side line, across the -90/90 wrap ------------------------
#
# Angles are undirected and kept in (-90, 90], so a near-vertical line's pairs
# of endpoints read either just under 90 or just over -90: the same direction,
# 180 degrees apart as numbers. ``_wrap_degrees`` turns each pair's difference
# from the rough angle back into a small turn.

# A vertical right side line, its paint one pixel wide: Hough reports the
# column on either side of it, ``RIGHT_EDGE_COLUMN`` or the next.
RIGHT_EDGE_COLUMN = 1000.0
VERTICAL_TRUE_COLUMN = RIGHT_EDGE_COLUMN + HALF_PIXEL

# The rows it spans: inside the frame, around every cross line's row.
VERTICAL_TOP_ROW = 300.0
VERTICAL_BOTTOM_ROW = 700.0
VERTICAL_FRAGMENT_PIXELS = 80.0
VERTICAL_GAP_PIXELS = 20.0

# Per frame, cycled: the columns a fragment runs from at its bottom to its top.
VERTICAL_CASES = {
    # The paint's two edges in alternate frames, every fragment exactly vertical.
    "edges_in_alternate_frames": (
        (RIGHT_EDGE_COLUMN, RIGHT_EDGE_COLUMN),
        (RIGHT_EDGE_COLUMN + 1.0, RIGHT_EDGE_COLUMN + 1.0),
    ),
    # Every fragment one pixel off vertical, rounding the half-pixel column
    # up at its bottom and down at its top.
    "each_fragment_one_pixel_off": ((RIGHT_EDGE_COLUMN + 1.0, RIGHT_EDGE_COLUMN),),
}


def vertical_right_side_frames(columns: tuple[tuple[float, float], ...]) -> list[list[LineSegment]]:
    """A court whose right side line is vertical, its cross lines spanning to it."""
    frames = []
    for index in range(len(frames_of())):
        bottom_x, top_x = columns[index % len(columns)]
        segments = [left_side()]
        row = VERTICAL_BOTTOM_ROW
        while row - VERTICAL_FRAGMENT_PIXELS >= VERTICAL_TOP_ROW:
            segments.append(
                LineSegment(
                    start=Point(x=bottom_x, y=row),
                    end=Point(x=top_x, y=row - VERTICAL_FRAGMENT_PIXELS),
                )
            )
            row -= VERTICAL_FRAGMENT_PIXELS + VERTICAL_GAP_PIXELS
        for cross_row in court_rows().values():
            segments.append(
                cross(cross_row, x0=side_column(left_side(), cross_row), x1=VERTICAL_TRUE_COLUMN)
            )
        frames.append(segments)
    return frames


@pytest.mark.parametrize("case", sorted(VERTICAL_CASES))
def test_the_vertical_side_lines_pairs_read_either_side_of_the_wrap(case: str):
    """Precondition: every fragment leans the right side line's way, and pairs straddle 90."""
    frames = vertical_right_side_frames(VERTICAL_CASES[case])
    fragments = [
        segment
        for frame in frames
        for segment in frame
        if abs(segment.angle_degrees) >= DEFAULTS[CONFIG_KEY_MIN_SIDE_ANGLE]
        and segment != left_side()
    ]
    assert all(fragment.angle_degrees > 0.0 for fragment in fragments)
    rising_right = LineSegment(
        start=Point(x=RIGHT_EDGE_COLUMN, y=VERTICAL_BOTTOM_ROW),
        end=Point(x=RIGHT_EDGE_COLUMN + 1.0, y=VERTICAL_TOP_ROW),
    )
    rising_left = LineSegment(
        start=Point(x=RIGHT_EDGE_COLUMN + 1.0, y=VERTICAL_BOTTOM_ROW),
        end=Point(x=RIGHT_EDGE_COLUMN, y=VERTICAL_TOP_ROW),
    )
    assert rising_right.angle_degrees < -DEFAULTS[CONFIG_KEY_MIN_SIDE_ANGLE]
    assert rising_left.angle_degrees > DEFAULTS[CONFIG_KEY_MIN_SIDE_ANGLE]


@pytest.mark.parametrize("case", sorted(VERTICAL_CASES))
def test_a_vertical_side_line_comes_out_vertical_across_the_wrap(case: str):
    """Both ends land within half a pixel of the column midway between its edges."""
    detection = detect(vertical_right_side_frames(VERTICAL_CASES[case]))
    assert detection.is_resolved
    line = detection.lines[CourtLine.RIGHT_SIDELINE]
    for end in (line.start, line.end):
        assert end.x == pytest.approx(VERTICAL_TRUE_COLUMN, abs=HALF_PIXEL)


# -- _wrap_degrees ------------------------------------------------------------


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (0.0, 0.0),
        (45.0, 45.0),
        (-45.0, -45.0),
        (89.5, 89.5),
        (-89.5, -89.5),
        # The two ends of the range: 90 is kept and -90 becomes 90, as
        # ``LineSegment.angle_degrees`` keeps a vertical at 90.
        (90.0, 90.0),
        (-90.0, 90.0),
        (90.5, -89.5),
        (-90.5, 89.5),
        # The docstring's example: a turn of 179 is a turn of -1.
        (179.0, -1.0),
        (-179.0, 1.0),
        (180.0, 0.0),
        (-180.0, 0.0),
    ],
)
def test_wrap_degrees_maps_a_turn_between_undirected_lines_into_the_range(
    angle: float, expected: float
):
    assert _wrap_degrees(angle) == pytest.approx(expected)


def test_wrap_degrees_agrees_with_a_segments_angle_about_a_vertical():
    """A vertical is 90, never -90, in both, so a wrapped turn and a segment's angle compare."""
    vertical = LineSegment(start=Point(x=0.0, y=1.0), end=Point(x=0.0, y=0.0))
    assert vertical.angle_degrees == 90.0
    assert _wrap_degrees(-90.0) == vertical.angle_degrees


def test_wrap_degrees_returns_the_same_line_within_the_range():
    """Any difference of two angles in the range comes back in (-90, 90], a whole turn of a line away.

    Two angles in (-90, 90] differ by less than 180 either way, so the sweep
    covers every input the stage can give it, a tenth of a degree apart.
    """
    for tenths in range(-1799, 1800):
        angle = tenths / 10.0
        wrapped = _wrap_degrees(angle)
        assert -90.0 < wrapped <= 90.0, angle
        turns = (wrapped - angle) / 180.0
        assert turns == pytest.approx(round(turns)), angle


# -- rejection ----------------------------------------------------------------


def test_a_short_segment_is_rejected():
    frames = frames_of()
    stub = cross(650.0, x0=500.0, x1=560.0)
    for frame in frames:
        frame.append(stub)
    assert stub in detect(frames).rejected


def test_a_diagonal_segment_is_rejected():
    """Neither flat enough for a cross line nor steep enough for a sideline."""
    frames = frames_of()
    diagonal = LineSegment(start=Point(x=300.0, y=400.0), end=Point(x=800.0, y=700.0))
    for frame in frames:
        frame.append(diagonal)
    assert diagonal in detect(frames).rejected


def test_no_frames_reports_rather_than_raising():
    detection = detect([])
    assert not detection.is_resolved
    assert detection.notes


def test_nothing_usable_reports_rather_than_raising():
    detection = detect([[cross(100.0, x0=0.0, x1=10.0)] for _ in range(5)])
    assert not detection.is_resolved
    assert detection.confidence == 0.0


def test_an_empty_detection_has_no_confidence():
    assert CourtDetection().confidence == 0.0


# -- errors -------------------------------------------------------------------


def test_court_error_base_takes_a_plain_message():
    assert str(CourtError("plain")) == "plain"


def test_a_zero_frame_size_raises():
    """Bad wiring raises; bad footage reports."""
    with pytest.raises(CourtError):
        CourtDetector(StubConfig()).detect([object()], Size(width=0, height=720))


def test_a_missing_opencv_becomes_a_court_error(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "src.court.hough":
            raise ModuleNotFoundError("No module named 'cv2'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(CourtError) as caught:
        CourtDetector(StubConfig()).detector
    assert "opencv-python" in str(caught.value)


def test_detect_calls_the_line_detector_once_per_frame():
    stub = StubLineDetector(frames_of(count=4))
    CourtDetector(StubConfig(), detector=stub).detect([object()] * 4, FRAME)
    assert stub.calls == 4


def test_detect_and_classify_agree():
    frames = frames_of(count=3)
    stub = StubLineDetector([list(frame) for frame in frames])
    through_detect = CourtDetector(StubConfig(), detector=stub).detect(
        [object()] * 3, FRAME
    )
    through_classify = CourtDetector(StubConfig()).classify(frames, FRAME)
    assert through_detect.lines.keys() == through_classify.lines.keys()


# -- corner lines -------------------------------------------------------------


def test_corner_lines_are_the_four_that_bound_the_court():
    assert CORNER_LINES == {
        CourtLine.NEAR_BASELINE,
        CourtLine.FAR_BASELINE,
        CourtLine.LEFT_SIDELINE,
        CourtLine.RIGHT_SIDELINE,
    }


def test_resolved_means_every_corner_line_was_found():
    detection = detect(frames_of())
    assert detection.is_resolved == CORNER_LINES.issubset(detection.lines)


def test_losing_a_sideline_loses_the_court():
    frames = [[segment for segment in frame if segment != right_side()] for frame in frames_of()]
    assert not detect(frames).is_resolved


# -- the spanning keys --------------------------------------------------------


@pytest.mark.parametrize("value", [0.0, -0.1, 1.01, math.nan])
def test_a_coverage_fraction_outside_zero_to_one_fails_naming_the_key(value: float):
    with pytest.raises(CourtError, match=re.escape(CONFIG_KEY_MIN_COVERAGE)):
        CourtDetector(StubConfig(**{CONFIG_KEY_MIN_COVERAGE: value}))


def test_a_coverage_fraction_of_exactly_one_is_accepted():
    """A line must reach both side lines; demanding all of it is legal."""
    config = StubConfig(**{CONFIG_KEY_MIN_COVERAGE: 1.0})
    CourtDetector(config)
    assert CONFIG_KEY_MIN_COVERAGE in config.requested


@pytest.mark.parametrize("value", [-0.01, -1.0, math.nan, math.inf])
def test_a_negative_nan_or_infinite_overhang_fraction_fails_naming_the_key(
    value: float,
):
    """Infinity would switch the overhang check off entirely."""
    with pytest.raises(CourtError, match=re.escape(CONFIG_KEY_MAX_OVERHANG)):
        CourtDetector(StubConfig(**{CONFIG_KEY_MAX_OVERHANG: value}))


def test_an_overhang_fraction_of_zero_is_accepted():
    """No overhang at all past both side lines is a legal, strict setting."""
    config = StubConfig(**{CONFIG_KEY_MAX_OVERHANG: 0.0})
    CourtDetector(config)
    assert CONFIG_KEY_MAX_OVERHANG in config.requested


# -- side lines lean one way or the other -------------------------------------


def leaning_the_other_way(side: LineSegment, row: float) -> LineSegment:
    """A segment as steep as ``side``, leaning the other way, with the same rho.

    Rho is ``|-dy*x + dx*y| / length``; reflecting the direction across the
    vertical flips the lean, and the start column is solved so rho is kept.
    """
    dx = -(side.end.x - side.start.x)
    dy = side.end.y - side.start.y
    length = math.hypot(dx, dy)
    x = (dx * row - side.rho * length) / dy
    return LineSegment(start=Point(x=x, y=row), end=Point(x=x - dx, y=row - dy))


def test_the_other_leaning_fragment_really_shares_the_sidelines_rho():
    """The precondition for the two tests after it."""
    stray = leaning_the_other_way(left_side(), row=300.0)
    assert stray.rho == pytest.approx(left_side().rho)
    assert (stray.angle_degrees > 0.0) != (left_side().angle_degrees > 0.0)
    assert abs(stray.angle_degrees) >= DEFAULTS[CONFIG_KEY_MIN_SIDE_ANGLE]


def test_a_fragment_leaning_the_other_way_does_not_change_the_side_line():
    """Rho alone would join it, and the spanning segment would run through it."""
    stray = leaning_the_other_way(left_side(), row=300.0)
    frames = frames_of()
    for frame in frames[:2]:
        frame.append(stray)
    assert_same_segment(detect(frames).lines[CourtLine.LEFT_SIDELINE], left_side())


def test_a_fragment_leaning_the_other_way_is_a_candidate_of_its_own():
    """Seen in two frames of ten, it is dropped for support, not absorbed."""
    stray = leaning_the_other_way(left_side(), row=300.0)
    frames = frames_of()
    for frame in frames[:2]:
        frame.append(stray)
    notes = detect(frames).notes
    assert any(
        note.startswith("dropped 1 side-line candidate(s) appearing in fewer than")
        for note in notes
    )


# -- a cross line spans the court between the side lines ----------------------


def without(line: CourtLine) -> list[CourtLine]:
    """Every cross line but one."""
    return [other for other in court_rows() if other is not line]


def net_at_far_baseline() -> LineSegment:
    """A horizontal on the far baseline's row, running past both side lines."""
    return spanning(
        court_rows()[CourtLine.FAR_BASELINE],
        left_overhang=NET_OVERHANG_FRACTION,
        right_overhang=NET_OVERHANG_FRACTION,
    )


def frames_with(segment: LineSegment, missing: CourtLine) -> list[list[LineSegment]]:
    """A full court lacking one cross line, with a segment added to every frame."""
    frames = frames_of(include=without(missing))
    for frame in frames:
        frame.append(segment)
    return frames


def test_a_horizontal_running_past_both_side_lines_is_not_a_court_line():
    """The net and the banner run the width of the frame."""
    net = net_at_far_baseline()
    detection = detect(frames_with(net, CourtLine.FAR_BASELINE))
    assert CourtLine.FAR_BASELINE not in detection.lines
    assert net in detection.rejected


def test_the_camera_fit_alone_would_take_that_horizontal_for_the_far_baseline():
    """Control: it sits exactly where the far baseline projects."""
    net = net_at_far_baseline()
    detection = detect(
        frames_with(net, CourtLine.FAR_BASELINE),
        **{CONFIG_KEY_MAX_OVERHANG: 2.0 * NET_OVERHANG_FRACTION},
    )
    assert detection.lines[CourtLine.FAR_BASELINE] == net


def test_a_floor_graphic_covering_part_of_the_width_is_not_a_court_line():
    graphic = spanning(
        court_rows()[CourtLine.CENTRE_LINE], coverage=FLOOR_GRAPHIC_COVERAGE
    )
    # Refused for its coverage, not its length.
    assert graphic.length >= DEFAULTS[CONFIG_KEY_MIN_LINE_LENGTH] * FRAME.width
    detection = detect(frames_with(graphic, CourtLine.CENTRE_LINE))
    assert CourtLine.CENTRE_LINE not in detection.lines
    assert graphic in detection.rejected


def test_the_camera_fit_alone_would_take_the_floor_graphic_for_the_centre_line():
    """Control: it lies on the centre line's row."""
    graphic = spanning(
        court_rows()[CourtLine.CENTRE_LINE], coverage=FLOOR_GRAPHIC_COVERAGE
    )
    detection = detect(
        frames_with(graphic, CourtLine.CENTRE_LINE),
        **{CONFIG_KEY_MIN_COVERAGE: FLOOR_GRAPHIC_COVERAGE / 2.0},
    )
    assert detection.lines[CourtLine.CENTRE_LINE] == graphic


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_court_line_running_past_one_side_line_only_is_kept(side: str):
    """A detected extent can run past the corner it defines (section 7)."""
    line = spanning(
        court_rows()[CourtLine.NEAR_ATTACK_LINE],
        **{f"{side}_overhang": NET_OVERHANG_FRACTION},
    )
    detection = detect(frames_with(line, CourtLine.NEAR_ATTACK_LINE))
    assert detection.lines[CourtLine.NEAR_ATTACK_LINE] == line


def test_the_spanning_rejection_names_its_count_and_both_thresholds():
    detection = detect(frames_with(net_at_far_baseline(), CourtLine.FAR_BASELINE))
    notes = [note for note in detection.notes if "not spanning the court" in note]
    assert len(notes) == 1
    assert notes[0].startswith("rejected 1 horizontal candidate(s) not spanning")
    assert f"under {DEFAULTS[CONFIG_KEY_MIN_COVERAGE]:.0%}" in notes[0]
    assert f"more than {DEFAULTS[CONFIG_KEY_MAX_OVERHANG]:.0%}" in notes[0]


def test_a_full_court_reports_no_spanning_rejection():
    assert not any("not spanning" in note for note in detect(frames_of()).notes)


# -- the band of rows the side lines span --------------------------------------
#
# The band and the merge tolerance used to be one key. Each now moves only its
# own decision, and the band's margin is what keeps a court line whose detected
# side lines stop a few pixels short of it.

# How far below the side lines' detected ends the near baseline is put: a few
# pixels, as a side line occluded at its foot leaves it. Chosen inside the
# shipped margin and well clear of zero.
NEAR_BASELINE_GAP_PIXELS = 4.0

# The furthest outside the band the net and banner lie on rally_0001 and
# rally_0011 (6-10 px), which the shipped margin lets through to be refused by
# the spanning check instead.
NET_FURTHEST_OUTSIDE_BAND_PIXELS = 10.0

BAND_NOTE = "outside the band spanned by the side lines"


def side_ending_at(side: LineSegment, bottom: float) -> LineSegment:
    """The same side line, its detected segment stopping at image row ``bottom``."""
    return LineSegment(
        start=Point(x=side_column(side, bottom), y=bottom), end=side.end
    )


def short_sides_row() -> float:
    """Return the row the shortened side lines stop at."""
    return court_rows()[CourtLine.NEAR_BASELINE] - NEAR_BASELINE_GAP_PIXELS


def frames_with_short_sides(count: int = 10) -> list[list[LineSegment]]:
    """A full court whose side lines stop just above the near baseline."""
    bottom = short_sides_row()
    segments = [court_cross(row) for row in court_rows().values()]
    segments.extend(
        [side_ending_at(left_side(), bottom), side_ending_at(right_side(), bottom)]
    )
    return [list(segments) for _ in range(count)]


def band_notes(detection: CourtDetection) -> list[str]:
    """Return the notes rejecting horizontals as outside the side lines' band."""
    return [note for note in detection.notes if BAND_NOTE in note]


def test_the_short_side_lines_really_stop_above_the_near_baseline():
    """Precondition: the near baseline lies outside the bare band, inside the margin."""
    rows = court_rows()
    for side in (left_side(), right_side()):
        shortened = side_ending_at(side, short_sides_row())
        assert max(shortened.start.y, shortened.end.y) < rows[CourtLine.NEAR_BASELINE]
        assert shortened.length >= DEFAULTS[CONFIG_KEY_MIN_LINE_LENGTH] * FRAME.width
    assert 0.0 < NEAR_BASELINE_GAP_PIXELS < DEFAULTS[CONFIG_KEY_BAND_MARGIN]


def test_a_near_baseline_below_where_the_side_lines_stop_is_labelled_within_the_margin():
    detection = detect(frames_with_short_sides())
    assert detection.is_resolved
    assert detection.lines[CourtLine.NEAR_BASELINE].start.y == pytest.approx(
        court_rows()[CourtLine.NEAR_BASELINE]
    )
    assert band_notes(detection) == []


def test_with_no_band_margin_that_near_baseline_is_rejected_as_outside_the_band():
    detection = detect(frames_with_short_sides(), **{CONFIG_KEY_BAND_MARGIN: 0.0})
    assert CourtLine.NEAR_BASELINE not in detection.lines
    assert not detection.is_resolved
    notes = band_notes(detection)
    assert len(notes) == 1
    assert notes[0].startswith(f"rejected 1 horizontal candidate(s) {BAND_NOTE}")
    assert court_cross(court_rows()[CourtLine.NEAR_BASELINE]) in detection.rejected


def test_the_band_rejection_names_the_rows_the_side_lines_span():
    detection = detect(frames_with_short_sides(), **{CONFIG_KEY_BAND_MARGIN: 0.0})
    top = left_side().end.y
    assert band_notes(detection)[0].endswith(
        f"{top:.0f}-{short_sides_row():.0f}px"
    )


# Merge tolerances either side of the gap, so a band that still read the merge
# tolerance would decide differently across them.
MERGE_TOLERANCES_AROUND_THE_GAP = [
    NEAR_BASELINE_GAP_PIXELS / 2.0,
    NEAR_BASELINE_GAP_PIXELS * 2.0,
    NEAR_BASELINE_GAP_PIXELS * 5.0,
]


@pytest.mark.parametrize("merge", MERGE_TOLERANCES_AROUND_THE_GAP)
@pytest.mark.parametrize(
    ("margin", "considered"),
    [(0.0, False), (NEAR_BASELINE_GAP_PIXELS / 2.0, False),
     (NEAR_BASELINE_GAP_PIXELS * 2.0, True)],
)
def test_whether_a_horizontal_just_outside_the_band_is_considered_is_the_band_margins_alone(
    merge: float, margin: float, considered: bool
):
    detection = detect(
        frames_with_short_sides(),
        **{CONFIG_KEY_MERGE_TOLERANCE: merge, CONFIG_KEY_BAND_MARGIN: margin},
    )
    assert (CourtLine.NEAR_BASELINE in detection.lines) is considered
    assert (band_notes(detection) == []) is considered


def test_a_horizontal_exactly_at_the_band_margin_is_considered():
    """The band includes its edge."""
    row = court_rows()[CourtLine.NEAR_BASELINE]
    assert short_sides_row() + NEAR_BASELINE_GAP_PIXELS == row
    detection = detect(
        frames_with_short_sides(),
        **{CONFIG_KEY_BAND_MARGIN: NEAR_BASELINE_GAP_PIXELS},
    )
    assert CourtLine.NEAR_BASELINE in detection.lines
    assert band_notes(detection) == []


# A fragment of the near baseline this far below it, running past the right
# side line only, so whether it merged shows in the line's extent.
FRAGMENT_OFFSET_PIXELS = 3.0


def frames_with_near_baseline_fragment() -> list[list[LineSegment]]:
    """A full court plus a fragment just below the near baseline."""
    row = court_rows()[CourtLine.NEAR_BASELINE]
    left, _ = court_span(row)
    frames = frames_of()
    for frame in frames:
        frame.append(cross(row + FRAGMENT_OFFSET_PIXELS, x0=left + 100.0, x1=1270.0))
    return frames


@pytest.mark.parametrize(
    ("merge", "margin", "merged"),
    [
        # Merge tolerance above the offset: one line, whatever the margin.
        (FRAGMENT_OFFSET_PIXELS * 2.0, 0.0, True),
        (FRAGMENT_OFFSET_PIXELS * 2.0, 1000.0, True),
        # Merge tolerance below it: two candidates, whatever the margin.
        (FRAGMENT_OFFSET_PIXELS / 2.0, 0.0, False),
        (FRAGMENT_OFFSET_PIXELS / 2.0, FRAGMENT_OFFSET_PIXELS * 5.0, False),
    ],
)
def test_the_band_margin_does_not_decide_which_fragments_merge(
    merge: float, margin: float, merged: bool
):
    detection = detect(
        frames_with_near_baseline_fragment(),
        **{CONFIG_KEY_MERGE_TOLERANCE: merge, CONFIG_KEY_BAND_MARGIN: margin},
    )
    assert detection.is_resolved
    segment = detection.lines[CourtLine.NEAR_BASELINE]
    reaches_fragment_end = max(segment.start.x, segment.end.x) == pytest.approx(1270.0)
    assert reaches_fragment_end is merged
    assert len(detection.rejected) == (0 if merged else 1)


@pytest.mark.parametrize("value", [-0.01, -1.0, -10])
def test_a_negative_band_margin_fails_naming_the_key(value: float):
    with pytest.raises(
        CourtError, match=f"^{re.escape(CONFIG_KEY_BAND_MARGIN)} must be zero or more"
    ):
        CourtDetector(StubConfig(**{CONFIG_KEY_BAND_MARGIN: value}))


@pytest.mark.parametrize("value", [0.0, 0])
def test_a_band_margin_of_zero_is_accepted(value: float):
    config = StubConfig(**{CONFIG_KEY_BAND_MARGIN: value})
    CourtDetector(config)
    assert CONFIG_KEY_BAND_MARGIN in config.requested


def test_the_shipped_band_margin_is_the_tests_default(shipped_config):
    assert shipped_config.get(CONFIG_KEY_BAND_MARGIN) == DEFAULTS[CONFIG_KEY_BAND_MARGIN]


def test_the_shipped_band_margin_passes_the_net_to_the_spanning_check(shipped_config):
    """The net furthest outside the band is refused for overhanging, not for its row."""
    top = left_side().end.y
    net = spanning(
        top - NET_FURTHEST_OUTSIDE_BAND_PIXELS,
        left_overhang=NET_OVERHANG_FRACTION,
        right_overhang=NET_OVERHANG_FRACTION,
    )
    frames = frames_of()
    for frame in frames:
        frame.append(net)
    detection = detect(
        frames, **{CONFIG_KEY_BAND_MARGIN: shipped_config.get(CONFIG_KEY_BAND_MARGIN)}
    )
    assert band_notes(detection) == []
    assert any("not spanning the court" in note for note in detection.notes)
    assert net in detection.rejected
    assert detection.is_resolved


# -- the frames labelled again as two halves ----------------------------------


def refusals(detection: CourtDetection) -> list[str]:
    """Return the notes refusing a labelling."""
    return [note for note in detection.notes if note.startswith("refused:")]


def test_one_frame_keeps_its_labelling_but_scores_zero():
    """Nothing can contradict a labelling from one frame (FR-6/7's rule)."""
    detection = detect(frames_of(count=1))
    assert detection.is_resolved
    assert len(detection.lines) == len(CourtModel().court_lines())
    assert detection.confidence == 0.0
    assert any(
        note.startswith("one frame cannot be split into two samples")
        for note in detection.notes
    )


def test_two_identical_frames_are_as_confident_as_ten():
    assert detect(frames_of(count=2)).confidence == pytest.approx(
        detect(frames_of(count=10)).confidence
    )


def test_an_unresolved_single_frame_is_returned_without_the_split_note():
    detection = detect(frames_of(count=1, include=without(CourtLine.FAR_BASELINE)))
    assert not detection.is_resolved
    assert not any("cannot be split" in note for note in detection.notes)


def test_halves_that_agree_leave_the_labelling_alone():
    detection = detect(frames_of())
    assert detection.is_resolved
    assert refusals(detection) == []


def test_a_line_one_half_does_not_find_refuses_the_labelling():
    """Centre line in every odd frame and in frame 0: 6 of 10, but 1 of 5 even."""
    row = court_rows()[CourtLine.CENTRE_LINE]
    frames = frames_of()
    for frame in frames[2::2]:
        frame.remove(court_cross(row))
    detection = detect(frames)
    assert not detection.is_resolved
    assert detection.confidence == 0.0
    [note] = refusals(detection)
    assert f"the even frames do not find {CourtLine.CENTRE_LINE.value}" in note
    assert "odd frames" not in note


def test_a_refused_labelling_keeps_its_lines_and_model():
    """So the refusal can be inspected."""
    row = court_rows()[CourtLine.CENTRE_LINE]
    frames = frames_of()
    for frame in frames[2::2]:
        frame.remove(court_cross(row))
    detection = detect(frames)
    assert len(detection.lines) == len(CourtModel().court_lines())
    assert detection.model is not None
    assert detection.notes[-1].startswith("refused:")


def test_a_line_only_one_half_finds_refuses_the_labelling():
    """Centre line in the odd frames only: 5 of 10 overall, 5 of 5 odd."""
    row = court_rows()[CourtLine.CENTRE_LINE]
    frames = frames_of()
    for frame in frames[0::2]:
        frame.remove(court_cross(row))
    detection = detect(frames)
    assert CourtLine.CENTRE_LINE not in detection.lines
    assert not detection.is_resolved
    [note] = refusals(detection)
    assert f"the odd frames also find {CourtLine.CENTRE_LINE.value}" in note


def shifted(segment: LineSegment, dx: float) -> LineSegment:
    """The same segment moved sideways by ``dx`` pixels."""
    return LineSegment(
        start=Point(x=segment.start.x + dx, y=segment.start.y),
        end=Point(x=segment.end.x + dx, y=segment.end.y),
    )


def test_a_half_placing_a_line_elsewhere_refuses_the_labelling():
    """The left sideline sits in a different place in the odd frames.

    Support is lowered so both placements survive the whole clip, where the
    better-supported pair is kept; each half sees only one of them.
    """
    shift = 4.0 * DEFAULTS[CONFIG_KEY_MERGE_TOLERANCE]
    frames = frames_of()
    for frame in frames[1::2]:
        frame[frame.index(left_side())] = shifted(left_side(), shift)
    detection = detect(frames, **{CONFIG_KEY_MIN_FRAME_SUPPORT: 0.4})
    assert not detection.is_resolved
    assert detection.confidence == 0.0
    [note] = refusals(detection)
    assert f"the odd frames put {CourtLine.LEFT_SIDELINE.value} at" in note
    assert "even frames" not in note


# -- the two tolerances: merging fragments, and halves disagreeing -------------
#
# ``court.merge_tolerance_pixels`` decides which fragments are one line;
# ``court.max_sample_disagreement_pixels`` decides how far a half-sample may
# place a line from the whole before the labelling is refused. Each must move
# only its own decision.
#
# The construction: three of the five even frames see the left sideline
# shifted sideways by a few pixels, close enough in rho to merge with the other
# frames' copy. ``_spanning_segment`` documents the line as the median of its
# members' angles and offsets; the copies are parallel, so the median is
# whichever copy holds the majority. The whole clip has seven unshifted copies
# against three shifted, the odd half five against none, and the even half
# three shifted against two: the whole and the odd half put the line where it
# was drawn, the even half where it was moved. Every distance below follows
# from that count, where the line crosses the frame's centre row, which is
# where the stage says it compares.

# Which frames of ``frames_of()``'s ten see the shifted copy: a majority of the
# even half, a minority of the whole and none of the odd half.
SHIFTED_FRAMES = (0, 2, 4)


def centre_column(segment: LineSegment) -> float:
    """Return where a side line crosses the frame's centre row."""
    return side_column(segment, FRAME.height / 2.0)


def furthest_pair(segments: list[LineSegment]) -> LineSegment:
    """The rule ``_spanning_segment`` used before 2026-12-14, for preconditions only.

    The segment joining the two furthest endpoints. Each test about a stray
    fragment checks that this rule *would* have moved the line, so the test
    can tell the two rules apart.
    """
    points = [p for segment in segments for p in (segment.start, segment.end)]
    best = max(
        ((a, b) for i, a in enumerate(points) for b in points[i + 1 :]),
        key=lambda pair: math.hypot(pair[1].x - pair[0].x, pair[1].y - pair[0].y),
    )
    return LineSegment(start=best[0], end=best[1])


def split_left_sideline(shift: float) -> list[list[LineSegment]]:
    """Frames with the left sideline moved ``shift`` px sideways in ``SHIFTED_FRAMES``."""
    frames = frames_of()
    for index in SHIFTED_FRAMES:
        frame = frames[index]
        frame[frame.index(left_side())] = shifted(left_side(), shift)
    return frames


def half_disagreements(shift: float) -> tuple[float, float, float, float]:
    """Return (whole, even, odd) centre columns and the larger disagreement.

    Each is the column of the copy holding the majority of that sample.
    """
    drawn = centre_column(left_side())
    moved = centre_column(shifted(left_side(), shift))
    whole, even, odd = drawn, moved, drawn
    return whole, even, odd, max(abs(whole - even), abs(whole - odd))


def rho_gap(shift: float) -> float:
    """How far apart in rho the two copies of the sideline are."""
    return abs(shifted(left_side(), shift).rho - left_side().rho)


def test_the_shifted_copy_is_a_majority_of_the_even_half_only():
    """Precondition for ``half_disagreements``: the counts the medians follow."""
    count = len(frames_of())
    even = range(0, count, 2)
    odd = range(1, count, 2)
    assert sum(index in SHIFTED_FRAMES for index in even) > len(even) / 2.0
    assert not any(index in SHIFTED_FRAMES for index in odd)
    assert len(SHIFTED_FRAMES) < count / 2.0


# Shifted by this much, the even half disagrees with the whole by more than the
# shipped 5 px and the rho gap stays under the shipped 10 px merge tolerance.
SPLIT_SHIFT = 8.0

# The nearest other line to the left sideline in rho is the right sideline; any
# merge tolerance from the rho gap up to well short of that leaves clustering
# exactly as it is. These are tried below.
MERGE_TOLERANCES_THAT_DO_NOT_CHANGE_CLUSTERING = [8.0, 10.0, 14.0, 20.0]


def test_the_split_construction_merges_under_every_tolerance_tried():
    """Preconditions: one cluster in the whole, and the larger gap is the even half's."""
    whole, even, odd, worst = half_disagreements(SPLIT_SHIFT)
    assert rho_gap(SPLIT_SHIFT) < min(MERGE_TOLERANCES_THAT_DO_NOT_CHANGE_CLUSTERING)
    assert max(MERGE_TOLERANCES_THAT_DO_NOT_CHANGE_CLUSTERING) < abs(
        right_side().rho - left_side().rho
    )
    assert worst == pytest.approx(abs(whole - even))
    assert abs(whole - odd) < DEFAULTS[CONFIG_KEY_MAX_DISAGREEMENT] < worst


@pytest.mark.parametrize("merge", MERGE_TOLERANCES_THAT_DO_NOT_CHANGE_CLUSTERING)
def test_a_half_beyond_the_disagreement_tolerance_is_refused_whatever_the_merge_tolerance(
    merge: float,
):
    whole, even, _, worst = half_disagreements(SPLIT_SHIFT)
    detection = detect(
        split_left_sideline(SPLIT_SHIFT),
        **{CONFIG_KEY_MERGE_TOLERANCE: merge, CONFIG_KEY_MAX_DISAGREEMENT: worst - 1.0},
    )
    assert not detection.is_resolved
    assert detection.confidence == 0.0
    [note] = refusals(detection)
    assert (
        f"the even frames put {CourtLine.LEFT_SIDELINE.value} at {even:.0f}px, "
        f"not {whole:.0f}px"
    ) in note
    assert "odd frames" not in note


@pytest.mark.parametrize("merge", MERGE_TOLERANCES_THAT_DO_NOT_CHANGE_CLUSTERING)
def test_the_same_half_within_the_disagreement_tolerance_is_kept_whatever_the_merge_tolerance(
    merge: float,
):
    *_, worst = half_disagreements(SPLIT_SHIFT)
    detection = detect(
        split_left_sideline(SPLIT_SHIFT),
        **{CONFIG_KEY_MERGE_TOLERANCE: merge, CONFIG_KEY_MAX_DISAGREEMENT: worst + 1.0},
    )
    assert detection.is_resolved
    assert refusals(detection) == []
    assert detection.confidence > 0.0


def test_the_disagreement_tolerance_does_not_decide_what_merges():
    """A fragment beside a line merges or not by the merge tolerance alone.

    A short fragment 4 px off the centre line, covering too little of the court
    to span it: merged, it is part of the centre line; apart, it is refused as
    not spanning. The halves see identical frames, so they agree whatever the
    disagreement tolerance is.
    """
    row = court_rows()[CourtLine.CENTRE_LINE]
    gap = 4.0
    fragment = spanning(row + gap, coverage=FLOOR_GRAPHIC_COVERAGE)
    frames = frames_of()
    for frame in frames:
        frame.append(fragment)

    def refused_as_not_spanning(merge: float, disagreement: float) -> bool:
        notes = detect(
            frames,
            **{
                CONFIG_KEY_MERGE_TOLERANCE: merge,
                CONFIG_KEY_MAX_DISAGREEMENT: disagreement,
            },
        ).notes
        return any("not spanning" in note for note in notes)

    for disagreement in (gap / 4.0, gap, 10.0 * gap):
        assert not refused_as_not_spanning(2.0 * gap, disagreement)
        assert refused_as_not_spanning(gap / 2.0, disagreement)


# Measured on rally_0001 and rally_0011 (config/default.yaml's comment on the
# key): half-samples of correct labellings stay within this of the whole...
CORRECT_LABELLING_WORST_DISAGREEMENT_PIXELS = 1.8
# ...and every wrong labelling put some line at least this far away.
WRONG_LABELLING_LEAST_DISAGREEMENT_PIXELS = 13.7


@pytest.fixture
def shipped_config():
    """The shipped config, through the loader, for the one test that needs it."""
    from src.config.loader import load_config

    return load_config(Path(__file__).resolve().parents[1] / "config" / "default.yaml")


def test_the_shipped_disagreement_tolerance_lies_between_the_measured_bounds(
    shipped_config,
):
    shipped = shipped_config.get(CONFIG_KEY_MAX_DISAGREEMENT)
    assert (
        CORRECT_LABELLING_WORST_DISAGREEMENT_PIXELS
        < shipped
        < WRONG_LABELLING_LEAST_DISAGREEMENT_PIXELS
    )


def shift_for_disagreement(target: float) -> float:
    """Solve for the sideline shift whose worst half disagrees by ``target`` px."""
    low, high = 0.0, 100.0
    for _ in range(100):
        middle = (low + high) / 2.0
        if half_disagreements(middle)[3] < target:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


@pytest.mark.parametrize(
    ("measured", "kept"),
    [
        (CORRECT_LABELLING_WORST_DISAGREEMENT_PIXELS, True),
        (WRONG_LABELLING_LEAST_DISAGREEMENT_PIXELS, False),
    ],
)
def test_the_shipped_tolerance_keeps_a_correct_split_and_refuses_a_wrong_one(
    shipped_config, measured: float, kept: bool
):
    """The two measured disagreements, built, under the shipped tolerance.

    The merge tolerance is raised so the larger shift still clusters as one
    line; that is the only thing it is used for here.
    """
    shift = shift_for_disagreement(measured)
    merge = 2.0 * rho_gap(shift) + 1.0
    detection = detect(
        split_left_sideline(shift),
        **{
            CONFIG_KEY_MERGE_TOLERANCE: merge,
            CONFIG_KEY_MAX_DISAGREEMENT: shipped_config.get(CONFIG_KEY_MAX_DISAGREEMENT),
        },
    )
    assert detection.is_resolved is kept
    if kept:
        assert refusals(detection) == []
    else:
        [note] = refusals(detection)
        assert f"frames put {CourtLine.LEFT_SIDELINE.value} at" in note


# The boundary test needs the stage's arithmetic and the test's to agree to the
# last bit, which a side line cannot give: its line is rebuilt through a cosine
# and a sine of its median angle. A horizontal line's angle is exactly zero, so
# its rebuilt row is its members' row with no rounding at all. The construction
# is the side line's again, turned on its side: the centre line moved down by
# this many pixels in ``SHIFTED_FRAMES``, a majority of the even half only. Small
# enough that the moved line still fits the camera within the shipped 2.5 px.
EXACT_ROW_SHIFT = 2.0


def split_centre_line(shift: float) -> list[list[LineSegment]]:
    """Frames with the centre line moved ``shift`` px down in ``SHIFTED_FRAMES``."""
    row = court_rows()[CourtLine.CENTRE_LINE]
    frames = frames_of()
    for index in SHIFTED_FRAMES:
        frame = frames[index]
        frame[frame.index(court_cross(row))] = court_cross(row + shift)
    return frames


def test_a_horizontal_line_comes_back_at_its_row_to_the_last_bit():
    """Precondition: the whole's row is the drawn row, bit for bit."""
    row = court_rows()[CourtLine.CENTRE_LINE]
    detection = detect(
        split_centre_line(EXACT_ROW_SHIFT),
        **{CONFIG_KEY_MAX_DISAGREEMENT: 10.0 * EXACT_ROW_SHIFT},
    )
    line = detection.lines[CourtLine.CENTRE_LINE]
    assert detection.is_resolved
    assert line.start.y == row
    assert line.end.y == row
    assert EXACT_ROW_SHIFT < DEFAULTS[CONFIG_KEY_MERGE_TOLERANCE]


def test_a_half_exactly_at_the_disagreement_tolerance_is_kept():
    """The tolerance is how far a half MAY be; only beyond it is refused."""
    row = court_rows()[CourtLine.CENTRE_LINE]
    worst = abs(row - (row + EXACT_ROW_SHIFT))
    detection = detect(
        split_centre_line(EXACT_ROW_SHIFT), **{CONFIG_KEY_MAX_DISAGREEMENT: worst}
    )
    assert detection.is_resolved
    assert refusals(detection) == []


def test_a_half_just_beyond_the_disagreement_tolerance_is_refused_naming_it():
    """The other side of the same boundary, so the pair pins the comparison."""
    row = court_rows()[CourtLine.CENTRE_LINE]
    worst = abs(row - (row + EXACT_ROW_SHIFT))
    detection = detect(
        split_centre_line(EXACT_ROW_SHIFT),
        **{CONFIG_KEY_MAX_DISAGREEMENT: math.nextafter(worst, 0.0)},
    )
    assert not detection.is_resolved
    [note] = refusals(detection)
    assert (
        f"the even frames put {CourtLine.CENTRE_LINE.value} at "
        f"{row + EXACT_ROW_SHIFT:.0f}px, not {row:.0f}px"
    ) in note
    assert "odd frames" not in note


@pytest.mark.parametrize("value", [0.0, -1.0, 0])
def test_a_disagreement_tolerance_of_zero_or_less_fails_naming_the_key(value: float):
    with pytest.raises(
        CourtError, match=f"^{re.escape(CONFIG_KEY_MAX_DISAGREEMENT)} must be positive"
    ):
        CourtDetector(StubConfig(**{CONFIG_KEY_MAX_DISAGREEMENT: value}))


# A slight camera roll tilts a court line. A tight merge tolerance makes the
# tilt needed to separate the stretches' ends small: 5px against the shipped
# 10px, so a 10px gap between ends is twice the tolerance.
TIGHT_MERGE_TOLERANCE = 5.0


def tilted_stretch(row: float, slope: float, inset: float) -> LineSegment:
    """A cross line through the court's centre at ``row``, tilted by ``slope``.

    ``inset`` trims both ends by that fraction of the court's width, so every
    stretch of one line has the same midpoint and the camera fit is unmoved.
    """
    left, right = court_span(row)
    centre = (left + right) / 2.0
    x0 = left + inset * (right - left)
    x1 = right - inset * (right - left)
    return LineSegment(
        start=Point(x=x0, y=row + slope * (x0 - centre)),
        end=Point(x=x1, y=row + slope * (x1 - centre)),
    )


def test_halves_seeing_different_stretches_of_a_tilted_cross_line_agree():
    """The even frames see all of it, the odd frames its middle: one line.

    Their spanning segments start more than the merge tolerance apart, so a
    comparison of where the segments start, rather than where the line
    crosses the frame's centre, would refuse a correct labelling.
    """
    row = court_rows()[CourtLine.NEAR_ATTACK_LINE]
    inset = (1.0 - DEFAULTS[CONFIG_KEY_MIN_COVERAGE]) / 2.0 * 0.9
    left, right = court_span(row)
    slope = 2.0 * TIGHT_MERGE_TOLERANCE / (inset * (right - left))
    whole = tilted_stretch(row, slope, 0.0)
    middle = tilted_stretch(row, slope, inset)
    assert abs(whole.start.y - middle.start.y) > TIGHT_MERGE_TOLERANCE
    assert abs(whole.angle_degrees) < DEFAULTS[CONFIG_KEY_MAX_CROSS_ANGLE]
    frames = frames_of(include=without(CourtLine.NEAR_ATTACK_LINE))
    for index, frame in enumerate(frames):
        frame.append(whole if index % 2 == 0 else middle)
    detection = detect(frames, **{CONFIG_KEY_MERGE_TOLERANCE: TIGHT_MERGE_TOLERANCE})
    assert CourtLine.NEAR_ATTACK_LINE in detection.lines
    assert detection.is_resolved
    assert refusals(detection) == []


def test_halves_seeing_different_stretches_of_a_side_line_agree():
    """The odd frames see only the middle of the left sideline: one line."""
    full = left_side()
    trim = 0.125
    dx = full.end.x - full.start.x
    dy = full.end.y - full.start.y
    middle = LineSegment(
        start=Point(x=full.start.x + trim * dx, y=full.start.y + trim * dy),
        end=Point(x=full.end.x - trim * dx, y=full.end.y - trim * dy),
    )
    assert abs(full.start.x - middle.start.x) > DEFAULTS[CONFIG_KEY_MERGE_TOLERANCE]
    frames = frames_of()
    for frame in frames[1::2]:
        frame[frame.index(full)] = middle
    detection = detect(frames)
    assert detection.is_resolved
    assert refusals(detection) == []


def test_an_unresolved_clip_is_returned_as_is_whatever_its_halves_find():
    """Far baseline in the odd frames only: the whole lacks it, the odd half has it."""
    row = court_rows()[CourtLine.FAR_BASELINE]
    frames = frames_of()
    for frame in frames[0::2]:
        frame.remove(court_cross(row))
    detection = detect(frames)
    assert not detection.is_resolved
    assert refusals(detection) == []


# -- confidence ---------------------------------------------------------------


def test_confidence_is_the_smallest_part_not_the_average():
    """One line missing caps it at coverage; fit and support are both near one."""
    lines = len(CourtModel().court_lines())
    detection = detect(frames_of(include=without(CourtLine.CENTRE_LINE)))
    assert detection.confidence == pytest.approx((lines - 1) / lines)


# -- integration: the real Hough detector against a drawn court ---------------
#
# OpenCV is requested through a fixture, never imported at module level: a
# module-level pytest.importorskip skips the whole file, unit tests included.


@pytest.fixture
def cv2():
    """OpenCV, or skip just the tests that need a real detector."""
    return pytest.importorskip("cv2", reason="OpenCV is not installed")


@pytest.fixture
def hough(cv2):
    """The OpenCV seam module, imported only once OpenCV is known present."""
    from src.court import hough as module

    return module


@pytest.fixture
def drawn_court(cv2, tmp_path: Path) -> list[Path]:
    """Draw a court under the reference camera, plus the net's lower edge."""
    np = pytest.importorskip("numpy", reason="numpy is not installed")

    rows = court_rows()
    paths: list[Path] = []
    for index in range(4):
        image = np.full((FRAME.height, FRAME.width, 3), 40, dtype=np.uint8)
        # Side line to side line, as painted; the impostor too, so that only
        # the camera model can refuse it.
        for row in [*rows.values(), NET_EDGE_Y]:
            left, right = court_span(row)
            cv2.line(
                image, (int(left), int(row)), (int(right), int(row)), (235, 235, 235), 2
            )
        for segment in (left_side(), right_side()):
            cv2.line(
                image,
                (int(segment.start.x), int(segment.start.y)),
                (int(segment.end.x), int(segment.end.y)),
                (235, 235, 235),
                2,
            )
        path = tmp_path / f"frame_{index}.png"
        cv2.imwrite(str(path), image)
        paths.append(path)
    return paths


def test_the_hough_detector_finds_segments(drawn_court: list[Path], cv2, hough):
    image = cv2.imread(str(drawn_court[0]))
    assert hough.HoughLineDetector(StubHoughConfig(hough)).detect(image)


def test_the_hough_detector_rejects_a_frame_of_the_wrong_shape(hough):
    import numpy as np

    with pytest.raises(CourtError, match="expected a 2D or 3D frame"):
        hough.HoughLineDetector(StubHoughConfig(hough)).detect(np.zeros((2, 2, 2, 2)))


def test_the_hough_detector_rejects_no_frame(hough):
    with pytest.raises(CourtError, match="no frame was given"):
        hough.HoughLineDetector(StubHoughConfig(hough)).detect(None)


# -- the OpenCV detector's keys -----------------------------------------------

HOUGH_KEYS = sorted(HOUGH_VALUES)

# Not a whole number, each for its own reason: a boolean is an int to Python,
# 60.7 would truncate under int(), and 60.0 is whole in value but not in type.
NOT_WHOLE = [True, False, 60.7, 60.0, "60", None]


@pytest.mark.parametrize("name", HOUGH_KEYS)
def test_an_unset_hough_key_fails_at_construction_naming_it(hough, name: str):
    key = getattr(hough, name)
    with pytest.raises(CourtError, match=f"^{re.escape(key)} is not available"):
        hough.HoughLineDetector(StubHoughConfig(hough, **{name: UNSET}))


@pytest.mark.parametrize("value", NOT_WHOLE, ids=repr)
@pytest.mark.parametrize("name", HOUGH_KEYS)
def test_a_hough_key_that_is_not_a_whole_number_fails_naming_it(
    hough, name: str, value: object
):
    key = getattr(hough, name)
    with pytest.raises(
        CourtError, match=f"^{re.escape(key)} must be a whole number"
    ):
        hough.HoughLineDetector(StubHoughConfig(hough, **{name: value}))


def test_the_shipped_hough_values_are_accepted(hough):
    detector = hough.HoughLineDetector(StubHoughConfig(hough))
    for value in HOUGH_VALUES.values():
        assert str(value) in repr(detector)


@pytest.mark.parametrize("value", [0, -1])
def test_a_canny_low_of_zero_or_less_fails_naming_the_key(hough, value: int):
    with pytest.raises(
        CourtError, match=f"^{re.escape(hough.CONFIG_KEY_CANNY_LOW)} must be positive"
    ):
        hough.HoughLineDetector(
            StubHoughConfig(hough, CONFIG_KEY_CANNY_LOW=value, CONFIG_KEY_CANNY_HIGH=180)
        )


@pytest.mark.parametrize("offset", [0, -1])
def test_canny_high_must_exceed_canny_low(hough, offset: int):
    low = HOUGH_VALUES["CONFIG_KEY_CANNY_LOW"]
    expected = (
        f"^{re.escape(hough.CONFIG_KEY_CANNY_HIGH)} must exceed "
        f"{re.escape(hough.CONFIG_KEY_CANNY_LOW)}"
    )
    with pytest.raises(CourtError, match=expected):
        hough.HoughLineDetector(
            StubHoughConfig(hough, CONFIG_KEY_CANNY_HIGH=low + offset)
        )


def test_canny_high_one_above_low_is_accepted(hough):
    low = HOUGH_VALUES["CONFIG_KEY_CANNY_LOW"]
    hough.HoughLineDetector(StubHoughConfig(hough, CONFIG_KEY_CANNY_HIGH=low + 1))


@pytest.mark.parametrize(
    "name", ["CONFIG_KEY_HOUGH_THRESHOLD", "CONFIG_KEY_HOUGH_MIN_LENGTH"]
)
def test_a_zero_hough_count_fails_naming_the_key(hough, name: str):
    key = getattr(hough, name)
    with pytest.raises(CourtError, match=f"^{re.escape(key)} must be positive"):
        hough.HoughLineDetector(StubHoughConfig(hough, **{name: 0}))


def test_a_negative_hough_gap_fails_naming_the_key(hough):
    key = hough.CONFIG_KEY_HOUGH_MAX_GAP
    with pytest.raises(CourtError, match=f"^{re.escape(key)} must not be negative"):
        hough.HoughLineDetector(StubHoughConfig(hough, CONFIG_KEY_HOUGH_MAX_GAP=-1))


def test_a_hough_gap_of_zero_is_accepted(hough):
    """Zero means fragments are never bridged, which is strict, not wrong."""
    hough.HoughLineDetector(StubHoughConfig(hough, CONFIG_KEY_HOUGH_MAX_GAP=0))


def test_the_cli_resolves_a_drawn_court(drawn_court: list[Path], capsys):
    import json

    from src.court.cli import main

    assert main([str(path) for path in drawn_court]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["isResolved"] is True
    assert summary["linesFound"] == 7


def test_the_cli_reports_the_camera_model(drawn_court: list[Path], capsys):
    import json

    from src.court.cli import main

    main([str(path) for path in drawn_court])
    model = json.loads(capsys.readouterr().out)["cameraModel"]
    assert model is not None
    assert model["maxResidualPixels"] < 2.5


def test_the_cli_writes_a_summary_file(drawn_court: list[Path], tmp_path: Path):
    import json

    from src.court.cli import main

    out = tmp_path / "court.json"
    assert main([str(path) for path in drawn_court] + ["--output", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["frameCount"] == 4


def test_the_cli_exits_one_on_a_missing_frame(tmp_path: Path, capsys, cv2):
    from src.court.cli import main

    assert main([str(tmp_path / "absent.png")]) == 1
    assert "error:" in capsys.readouterr().err


def test_the_cli_exits_one_on_mixed_frame_sizes(drawn_court, tmp_path: Path, cv2, capsys):
    """Frames of different sizes cannot be from one clip of a static camera."""
    import numpy as np

    from src.court.cli import main

    odd = tmp_path / "odd.png"
    cv2.imwrite(str(odd), np.zeros((100, 100, 3), dtype=np.uint8))
    assert main([str(drawn_court[0]), str(odd)]) == 1
    assert "same size" in capsys.readouterr().err


def test_the_cli_exits_two_when_no_court_resolves(tmp_path: Path, cv2, capsys):
    import numpy as np

    from src.court.cli import main

    blank = tmp_path / "blank.png"
    cv2.imwrite(str(blank), np.zeros((720, 1280, 3), dtype=np.uint8))
    assert main([str(blank)]) == 2