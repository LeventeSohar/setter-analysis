"""
Tests for FR-3, the ball's path.

The stage joins ball boxes into paths and keeps the paths that go somewhere, so
that is what these test: which candidates are considered, which pairs are
joined, when a path closes, which paths survive, and which path places the ball
in each frame. Every test feeds synthetic candidates, or a stub ``BallFinder``;
no model, no image, no network and no OpenCV (NFR-R8).

The YOLO seam and the frame reader are never imported at module level. The CLI
tests replace both in ``sys.modules`` through fixtures, and the seam's own
``balls()`` is reached through a fixture with a fake model injected.

Timestamps are multiples of an eighth of a second so every elapsed time, and
every speed built from one, is exact in binary floating point: the inclusive
boundaries below would otherwise be decided by rounding.
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
import types
from pathlib import Path
from typing import Any, Iterable, Sequence

import pytest

from src.dataset.io import read_dataset, write_dataset
from src.dataset.schema import ClipMetadata, Dataset, Frame, Point, Rect, Size
from src.detect.ball import (
    CONFIG_KEY_FEET_BAND,
    CONFIG_KEY_MAX_GAP,
    CONFIG_KEY_MAX_SPEED,
    CONFIG_KEY_MIN_CONFIDENCE,
    CONFIG_KEY_MIN_POINTS,
    CONFIG_KEY_MIN_TRAVEL,
    BallCandidate,
    BallError,
    BallResult,
    BallTracker,
    apply_ball,
)
from src.detect.cli import EXIT_EMPTY, EXIT_FAILED, EXIT_FOUND, describe_ball, main
from src.detect.detector import (
    CONFIG_KEY_CONFIDENCE,
    CONFIG_KEY_COURT_MARGIN,
    CONFIG_KEY_FAR_MARGIN,
    CONFIG_KEY_MIN_BOX_HEIGHT,
    CONFIG_KEY_OCCLUDER_FRACTION,
    CONFIG_KEY_OCCLUDER_TOLERANCE,
)

# Seconds between frames: exact in binary, so elapsed times compare exactly.
FRAME = 0.125
# Pixels a path may move per frame; the speed limit is derived from it.
STEP = 10.0
MAX_SPEED = STEP / FRAME
# Two frames: a path last seen two frames ago continues, three frames ago closes.
MAX_GAP = 2 * FRAME
MIN_CONFIDENCE = 0.3
MIN_POINTS = 3
MIN_TRAVEL = 15.0
# A quarter of a box height: exact in binary, so the band's edge is exact too.
FEET_BAND = 0.25

SETTINGS = {
    CONFIG_KEY_MIN_CONFIDENCE: MIN_CONFIDENCE,
    CONFIG_KEY_MAX_SPEED: MAX_SPEED,
    CONFIG_KEY_MAX_GAP: MAX_GAP,
    CONFIG_KEY_MIN_POINTS: MIN_POINTS,
    CONFIG_KEY_MIN_TRAVEL: MIN_TRAVEL,
    CONFIG_KEY_FEET_BAND: FEET_BAND,
}

# For tests about joining rather than keeping: any path of two points that moves
# at all is kept, so every join is visible in ``tracks``.
PERMISSIVE = {**SETTINGS, CONFIG_KEY_MIN_POINTS: 2, CONFIG_KEY_MIN_TRAVEL: 1e-9}

ALL_KEYS = tuple(SETTINGS)
NUMBER_KEYS = (
    CONFIG_KEY_MIN_CONFIDENCE,
    CONFIG_KEY_MAX_SPEED,
    CONFIG_KEY_MAX_GAP,
    CONFIG_KEY_MIN_TRAVEL,
    CONFIG_KEY_FEET_BAND,
)
# The keys bounded above by 1: a confidence, and a fraction of a box height.
FRACTION_KEYS = (CONFIG_KEY_MIN_CONFIDENCE, CONFIG_KEY_FEET_BAND)


class StubConfig:
    """A config object with no loader behind it and no defaults."""

    def __init__(self, values: dict[str, object]) -> None:
        self._values = dict(values)

    def get(self, key: str) -> object:
        if key not in self._values:
            raise KeyError(f"{key} is not set")
        return self._values[key]


class StubFinder:
    """A ``BallFinder`` returning the boxes it was given for each image object.

    ``seen`` records the images ``balls`` was asked about and ``both`` those
    ``people_and_balls`` was, so a test can tell which call the stage made.
    """

    def __init__(
        self,
        per_image: dict[Any, Sequence[tuple[Rect, float]]],
        people: dict[Any, Sequence[tuple[Rect, float]]] | None = None,
    ) -> None:
        self._per_image = per_image
        self._people = {} if people is None else people
        self.seen: list[Any] = []
        self.both: list[Any] = []

    def balls(self, image: Any) -> Sequence[tuple[Rect, float]]:
        self.seen.append(image)
        return self._per_image.get(image, [])

    def people_and_balls(self, image: Any) -> tuple[Sequence, Sequence]:
        self.both.append(image)
        return self._people.get(image, []), self._per_image.get(image, [])


def tracker(**overrides: object) -> BallTracker:
    """Build the stage from SETTINGS with some keys replaced."""
    return BallTracker(StubConfig({**SETTINGS, **overrides}))


def permissive() -> BallTracker:
    return BallTracker(StubConfig(PERMISSIVE))


def times(count: int) -> dict[int, float]:
    """Return timestamps for frames 0..count-1."""
    return {index: index * FRAME for index in range(count)}


def ball(frame: int, x: float, y: float = 100.0, confidence: float = 0.9) -> BallCandidate:
    return BallCandidate(frame_index=frame, position=Point(x=x, y=y), confidence=confidence)


def moving(frames: Iterable[int], start: float = 0.0, y: float = 100.0, confidence: float = 0.9):
    """A ball moving one STEP per frame along x, at the frames given."""
    return [ball(f, start + f * STEP, y, confidence) for f in frames]


def xs(result: BallResult) -> list[list[float]]:
    return [[point.position.x for point in track.points] for track in result.tracks]


# -- 1. Construction ----------------------------------------------------------


def test_the_stage_builds_from_every_key() -> None:
    stage = tracker()
    assert stage.min_confidence == MIN_CONFIDENCE


@pytest.mark.parametrize("key", ALL_KEYS)
def test_an_unset_key_fails_at_construction_naming_it(key: str) -> None:
    values = {k: v for k, v in SETTINGS.items() if k != key}
    with pytest.raises(BallError, match=rf"^{re.escape(key)} is not available"):
        BallTracker(StubConfig(values))


@pytest.mark.parametrize("key", ALL_KEYS)
def test_a_boolean_is_refused_where_a_number_is_wanted(key: str) -> None:
    with pytest.raises(BallError, match=rf"^{re.escape(key)} must be a (number|whole number), got True"):
        tracker(**{key: True})


@pytest.mark.parametrize("key", NUMBER_KEYS)
@pytest.mark.parametrize("value", ("0.5", None, [1.0]))
def test_a_value_that_is_not_a_number_is_refused(key: str, value: object) -> None:
    with pytest.raises(BallError, match=rf"^{re.escape(key)} must be a number, got "):
        tracker(**{key: value})


@pytest.mark.parametrize("key", NUMBER_KEYS)
@pytest.mark.parametrize("value", (math.nan, math.inf, -math.inf, 0, 0.0, -1.0))
def test_a_number_that_is_not_finite_and_positive_is_refused(key: str, value: float) -> None:
    with pytest.raises(BallError, match=rf"^{re.escape(key)} must be a positive number"):
        tracker(**{key: value})


@pytest.mark.parametrize("key", FRACTION_KEYS)
def test_a_fraction_above_one_is_refused_naming_the_bound(key: str) -> None:
    with pytest.raises(BallError, match=rf"^{re.escape(key)} .*at most 1, got 1\.5"):
        tracker(**{key: 1.5})


def test_a_confidence_of_exactly_one_is_accepted() -> None:
    assert tracker(**{CONFIG_KEY_MIN_CONFIDENCE: 1.0}).min_confidence == 1.0


def test_a_feet_band_of_exactly_one_box_height_is_accepted() -> None:
    tracker(**{CONFIG_KEY_FEET_BAND: 1.0})


@pytest.mark.parametrize("key", (CONFIG_KEY_MAX_SPEED, CONFIG_KEY_MAX_GAP, CONFIG_KEY_MIN_TRAVEL))
def test_only_the_confidence_and_the_feet_band_have_an_upper_bound(key: str) -> None:
    tracker(**{key: 1e6})


def test_an_integer_is_accepted_for_a_number_key() -> None:
    assert tracker(**{CONFIG_KEY_MAX_SPEED: 80}).min_confidence == MIN_CONFIDENCE


@pytest.mark.parametrize("value", (2.5, 3.0, "3"))
def test_min_track_points_must_be_a_whole_number(value: object) -> None:
    with pytest.raises(
        BallError, match=rf"^{re.escape(CONFIG_KEY_MIN_POINTS)} must be a whole number, got "
    ):
        tracker(**{CONFIG_KEY_MIN_POINTS: value})


@pytest.mark.parametrize("value", (1, 0, -3))
def test_min_track_points_below_two_is_refused_because_one_point_is_not_a_path(value: int) -> None:
    with pytest.raises(
        BallError, match=rf"^{re.escape(CONFIG_KEY_MIN_POINTS)} must be at least 2, got {value}"
    ):
        tracker(**{CONFIG_KEY_MIN_POINTS: value})


def test_min_track_points_of_two_is_accepted() -> None:
    tracker(**{CONFIG_KEY_MIN_POINTS: 2})


def test_a_config_that_raises_something_else_is_reported_as_this_stage_s_error() -> None:
    class Broken:
        def get(self, key: str) -> object:
            raise RuntimeError("loader exploded")

    with pytest.raises(BallError, match=r"is not available: loader exploded"):
        BallTracker(Broken())


# -- 2. Wiring faults raise; footage reports -----------------------------------


def test_no_frames_raises() -> None:
    with pytest.raises(BallError, match=r"no frames were given"):
        tracker().track([], {})


def test_a_candidate_in_a_frame_with_no_timestamp_raises_naming_the_frame() -> None:
    with pytest.raises(BallError, match=r"frame 7, which has no timestamp"):
        tracker().track([ball(7, 0.0)], times(5))


def test_a_candidate_under_the_threshold_in_an_unknown_frame_still_raises() -> None:
    # The wiring check is about the frame, not the confidence.
    with pytest.raises(BallError, match=r"frame 9, which has no timestamp"):
        tracker().track([ball(9, 0.0, confidence=MIN_CONFIDENCE / 2)], times(5))


def test_detect_with_images_and_indices_of_different_lengths_raises() -> None:
    finder = StubFinder({})
    with pytest.raises(BallError, match=r"2 images were given with 3 frame indices"):
        tracker().detect(["a", "b"], times(3), [0, 1, 2], finder)
    assert finder.seen == [], "the finder ran before the wiring was checked"


def test_frames_with_no_candidates_report_rather_than_raise() -> None:
    result = tracker().track([], times(6))
    assert result.tracks == ()
    assert result.positions == {}
    assert result.coverage == 0.0
    assert result.frame_count == 6
    assert any("placed in 0 frames" in note for note in result.notes)


# -- 3. The ordinary case, smallest first --------------------------------------


def test_a_ball_moving_steadily_is_one_path_placing_every_frame() -> None:
    candidates = moving(range(5))
    result = tracker().track(candidates, times(5))
    assert len(result.tracks) == 1
    assert result.tracks[0].points == tuple(candidates)
    assert result.positions == {c.frame_index: c.position for c in candidates}
    assert result.coverage == 1.0


def test_detect_places_the_candidate_at_the_box_centre() -> None:
    box = Rect(x=100.0, y=40.0, width=20.0, height=10.0)
    second = Rect(x=box.x + STEP, y=box.y, width=box.width, height=box.height)
    finder = StubFinder({"img": [(box, 0.9)], "other": [(second, 0.8)]})
    result = permissive().detect(["img", "other"], {5: 0.0, 6: FRAME}, [5, 6], finder)
    first, then = result.tracks[0].points
    assert first == BallCandidate(5, Point(x=box.x + box.width / 2, y=box.y + box.height / 2), 0.9)
    assert then.frame_index == 6


def test_detect_asks_the_finder_about_every_image_in_order() -> None:
    finder = StubFinder({})
    tracker().detect(["a", "b", "c"], times(3), [0, 1, 2], finder)
    assert finder.seen == ["a", "b", "c"]


# -- 4a. Claim: candidates under ball.min_confidence are ignored ---------------


def test_a_candidate_under_the_confidence_threshold_is_ignored() -> None:
    faint = moving(range(5), confidence=MIN_CONFIDENCE / 2)
    result = tracker().track(faint, times(5))
    assert result.tracks == ()
    assert result.positions == {}


def test_a_candidate_exactly_at_the_confidence_threshold_is_used() -> None:
    exact = moving(range(5), confidence=MIN_CONFIDENCE)
    result = tracker().track(exact, times(5))
    assert len(result.tracks) == 1
    assert len(result.tracks[0].points) == 5


def test_an_ignored_candidate_does_not_break_or_join_a_path() -> None:
    strong = moving([0, 1, 2, 3, 4])
    # A faint box right where the ball would be one frame on: if it counted, it
    # would be the cheapest pair and steal frame 2.
    decoy = ball(2, strong[2].position.x + 1.0, confidence=MIN_CONFIDENCE / 2)
    result = tracker().track(strong + [decoy], times(5))
    assert result.tracks[0].points == tuple(strong)


# -- 4b. Claim: the speed limit, inclusive, scaled by the time since last seen --


def test_a_step_exactly_at_the_speed_limit_joins() -> None:
    candidates = [ball(0, 0.0), ball(1, STEP)]
    result = permissive().track(candidates, times(2))
    assert xs(result) == [[0.0, STEP]]


def test_a_step_just_over_the_speed_limit_starts_a_new_path() -> None:
    candidates = [ball(0, 0.0), ball(1, STEP + 0.01)]
    result = permissive().track(candidates, times(2))
    assert result.tracks == ()
    assert result.dropped_tracks == 2


def test_the_allowed_step_grows_with_the_time_since_the_last_point() -> None:
    # Unseen in frame 1, so two frames' worth of travel is allowed in frame 2.
    candidates = [ball(0, 0.0), ball(2, 2 * STEP)]
    result = permissive().track(candidates, times(3))
    assert xs(result) == [[0.0, 2 * STEP]]


def test_the_limit_is_measured_in_seconds_not_frames() -> None:
    # Same pixel step, but frames twice as far apart in time: it now joins.
    candidates = [ball(0, 0.0), ball(1, 2 * STEP)]
    stamps = {0: 0.0, 1: 2 * FRAME}
    result = permissive().track(candidates, stamps)
    assert xs(result) == [[0.0, 2 * STEP]]


def test_the_speed_is_measured_as_a_distance_in_both_axes() -> None:
    # 6-8-10: exactly STEP apart diagonally, though neither axis alone is.
    leg_x, leg_y = 0.6 * STEP, 0.8 * STEP
    candidates = [ball(0, 0.0, 0.0), ball(1, leg_x, leg_y + 0.01)]
    result = permissive().track(candidates, times(2))
    assert result.tracks == (), "a diagonal step over the limit was joined"


# -- 4c. Claim: cheapest first; one candidate per path, one path per candidate --


def test_a_candidate_goes_to_the_nearest_path_not_the_first_one() -> None:
    # Path A starts first (row 0) at 0; path B at 8. In frame 1 one candidate at
    # 6: 2 px from B, 6 from A. Both are within reach.
    candidates = [ball(0, 0.0), ball(0, 8.0), ball(1, 6.0)]
    result = permissive().track(candidates, times(2))
    assert xs(result) == [[8.0, 6.0]]


def test_a_path_takes_the_nearer_of_two_candidates_and_the_other_starts_a_path() -> None:
    candidates = [ball(0, 0.0), ball(1, 9.0), ball(1, 3.0), ball(2, 13.0)]
    result = permissive().track(candidates, times(3))
    assert sorted(xs(result)) == [[0.0, 3.0], [9.0, 13.0]]


def test_a_path_takes_at_most_one_candidate_per_frame() -> None:
    candidates = [ball(0, 0.0), ball(1, 3.0), ball(1, -3.0)]
    result = permissive().track(candidates, times(2))
    for track in result.tracks:
        frames = [p.frame_index for p in track.points]
        assert len(frames) == len(set(frames))
    assert result.dropped_tracks == 1, "the second candidate should start its own path"


def test_a_candidate_joins_at_most_one_path() -> None:
    # Two paths both within reach of one candidate.
    candidates = [ball(0, 0.0), ball(0, 6.0), ball(1, 4.0)]
    result = permissive().track(candidates, times(2))
    used = [p for track in result.tracks for p in track.points if p.frame_index == 1]
    assert len(used) == 1


def test_an_unmatched_candidate_starts_a_path_that_can_then_grow() -> None:
    far = 500.0
    candidates = moving(range(4)) + [ball(2, far), ball(3, far + STEP)]
    result = permissive().track(candidates, times(4))
    assert [far, far + STEP] in xs(result)


# -- 4d. Claim: ball.max_gap_seconds closes a path; gaps are never filled -------


def test_a_path_unseen_for_exactly_the_gap_continues() -> None:
    # Last seen at frame 0, next at frame 2: exactly MAX_GAP later.
    candidates = [ball(0, 0.0), ball(2, 2 * STEP)]
    result = permissive().track(candidates, times(3))
    assert xs(result) == [[0.0, 2 * STEP]]


def test_a_path_unseen_for_longer_than_the_gap_is_closed_and_a_new_one_starts() -> None:
    # Frame 3 is three frames on: over the gap, though within the speed limit.
    candidates = moving([0, 1, 2]) + moving([5, 6, 7])
    result = permissive().track(candidates, times(8))
    assert xs(result) == [[0.0, STEP, 2 * STEP], [5 * STEP, 6 * STEP, 7 * STEP]]


def test_a_closed_path_is_not_reopened_by_a_later_candidate_in_reach() -> None:
    # Frame 3 is out of the gap; the candidate sits exactly where the path would be.
    candidates = [ball(0, 0.0), ball(3, 0.0), ball(4, STEP)]
    result = permissive().track(candidates, times(5))
    assert xs(result) == [[0.0, STEP]]
    assert result.dropped_tracks == 1


def test_a_gap_is_left_empty_not_filled() -> None:
    candidates = moving([0, 1, 3, 4])
    result = tracker().track(candidates, times(5))
    assert [p.frame_index for p in result.tracks[0].points] == [0, 1, 3, 4]
    assert 2 not in result.positions
    assert result.position(2) is None


# -- 4e. Claim: a kept path needs enough points AND enough span ----------------


def test_a_path_with_exactly_the_minimum_points_and_travel_is_kept() -> None:
    # MIN_POINTS points, the first and last exactly MIN_TRAVEL apart.
    step = MIN_TRAVEL / (MIN_POINTS - 1)
    candidates = [ball(f, f * step) for f in range(MIN_POINTS)]
    result = tracker().track(candidates, times(MIN_POINTS))
    assert len(result.tracks) == 1


def test_a_path_one_point_short_is_dropped_however_far_it_goes() -> None:
    candidates = moving(range(MIN_POINTS - 1))
    stage = tracker(**{CONFIG_KEY_MIN_TRAVEL: STEP / 2})
    result = stage.track(candidates, times(MIN_POINTS - 1))
    assert result.tracks == ()
    assert result.dropped_tracks == 1


def test_a_path_spanning_just_under_the_minimum_travel_is_dropped() -> None:
    step = (MIN_TRAVEL - 0.01) / (MIN_POINTS - 1)
    candidates = [ball(f, f * step) for f in range(MIN_POINTS)]
    result = tracker().track(candidates, times(MIN_POINTS))
    assert result.tracks == ()
    assert result.dropped_tracks == 1


def test_a_static_object_found_every_frame_is_dropped_and_counted() -> None:
    static = [ball(f, 300.0, 300.0) for f in range(20)]
    result = tracker().track(static, times(20))
    assert result.tracks == ()
    assert result.positions == {}
    assert result.dropped_tracks == 1


def test_the_span_is_the_widest_pair_of_points_not_first_to_last() -> None:
    # Out and back: it ends where it started, but went MIN_TRAVEL out.
    half = MIN_TRAVEL / 2
    candidates = [ball(0, 0.0), ball(1, half), ball(2, MIN_TRAVEL), ball(3, half), ball(4, 0.0)]
    stage = tracker(**{CONFIG_KEY_MAX_SPEED: MIN_TRAVEL / FRAME})
    result = stage.track(candidates, times(5))
    assert len(result.tracks) == 1


def test_the_span_does_not_need_to_include_the_first_point() -> None:
    # Widest pair: frames 2 and 3, exactly MIN_TRAVEL apart. The first point is
    # at most MIN_TRAVEL - STEP + 1 from any other.
    low = -(MIN_TRAVEL - STEP) - 4.0
    candidates = [ball(0, 0.0), ball(1, 1.0), ball(2, low), ball(3, low + MIN_TRAVEL)]
    assert max(abs(c.position.x) for c in candidates) < MIN_TRAVEL
    stage = tracker(**{CONFIG_KEY_MAX_SPEED: MIN_TRAVEL / FRAME})
    result = stage.track(candidates, times(4))
    assert len(result.tracks) == 1


def test_dropped_counts_every_path_not_kept() -> None:
    kept = moving(range(5))
    static = [ball(f, 300.0, 300.0) for f in range(5)]
    lone = [ball(2, 900.0, 900.0)]
    result = tracker().track(kept + static + lone, times(5))
    assert len(result.tracks) == 1
    assert result.dropped_tracks == 2


# -- 4f. Claim: the longest kept path places the frame, ties by confidence ------


def test_where_two_kept_paths_share_a_frame_the_longer_one_places_it() -> None:
    # Short path first in id order (frame 0, small x), the long one second.
    short = [ball(f, f * STEP, 100.0) for f in range(3)]
    long = [ball(f, 500.0 + f * STEP, 300.0) for f in range(6)]
    result = tracker().track(short + long, times(6))
    assert len(result.tracks) == 2
    for frame in range(6):
        assert result.positions[frame] == long[frame].position


def test_the_longer_path_wins_even_when_the_shorter_is_more_confident() -> None:
    short = [ball(f, f * STEP, 100.0, confidence=0.99) for f in range(3)]
    long = [ball(f, 500.0 + f * STEP, 300.0, confidence=MIN_CONFIDENCE) for f in range(4)]
    result = tracker().track(short + long, times(4))
    for frame in range(3):
        assert result.positions[frame] == long[frame].position


def test_two_paths_of_equal_length_are_decided_by_summed_confidence() -> None:
    # The faint one is first in id order, so "first wins" picks it.
    faint = [ball(f, f * STEP, 100.0, confidence=0.4) for f in range(4)]
    strong = [ball(f, 500.0 + f * STEP, 300.0, confidence=0.6) for f in range(4)]
    result = tracker().track(faint + strong, times(4))
    assert result.tracks[0].points[0] == faint[0]
    for frame in range(4):
        assert result.positions[frame] == strong[frame].position


def test_confidence_is_summed_not_maximised() -> None:
    # Equal length. A holds the single highest confidence; B the larger sum.
    a = [ball(f, f * STEP, 100.0, confidence=c) for f, c in enumerate((0.95, 0.31, 0.31, 0.31))]
    b = [ball(f, 500.0 + f * STEP, 300.0, confidence=0.6) for f in range(4)]
    result = tracker().track(a + b, times(4))
    assert sum(p.confidence for p in a) < sum(p.confidence for p in b)
    assert result.positions[0] == b[0].position


def test_coverage_counts_frames_with_no_candidate_against_it() -> None:
    candidates = moving(range(4))
    result = tracker().track(candidates, times(10))
    assert result.frame_count == 10
    assert result.coverage == pytest.approx(4 / 10)


def test_coverage_counts_a_frame_once_however_many_paths_hold_it() -> None:
    a = [ball(f, f * STEP, 100.0) for f in range(4)]
    b = [ball(f, 500.0 + f * STEP, 300.0) for f in range(4)]
    result = tracker().track(a + b, times(8))
    assert result.coverage == pytest.approx(4 / 8)


def test_a_dropped_path_places_nothing() -> None:
    kept = moving(range(4))
    static = [ball(f, 300.0, 300.0) for f in range(4, 10)]
    result = tracker().track(kept + static, times(10))
    assert sorted(result.positions) == [0, 1, 2, 3]


# -- 4f'. Claim: a better path's span is its own, gaps included ------------------
#
# The module docstring: ties go to the larger summed confidence, "then to the
# path starting first"; a frame between a better path's first and last point
# where it has no point gets no position, even when a lesser path has one there;
# a lesser path still places frames outside every better path's span; coverage
# is the share of frames with a position. Every path below lies 200 px or more
# from every other, far beyond one step at MAX_SPEED, so none joins another.


def placed(result: BallResult) -> dict[int, tuple[float, float]]:
    return {f: (p.x, p.y) for f, p in sorted(result.positions.items())}


def test_of_two_paths_equal_in_length_and_confidence_the_one_starting_first_places_the_shared_frames() -> None:
    # The earlier path lies to the RIGHT of the later one, so a tie decided by
    # x, or by the later start, would pick the other.
    early = [ball(f, 500.0 + f * STEP, 300.0) for f in (0, 1, 2, 3)]
    late = [ball(f, f * STEP, 100.0) for f in (2, 3, 4, 5)]
    result = tracker().track(late + early, times(6))
    assert sum(p.confidence for p in early) == sum(p.confidence for p in late)
    assert placed(result) == {
        0: (500.0, 300.0),
        1: (510.0, 300.0),
        2: (520.0, 300.0),
        3: (530.0, 300.0),
        4: (40.0, 100.0),
        5: (50.0, 100.0),
    }


def test_the_start_frame_breaks_a_tie_whatever_order_the_candidates_arrive_in() -> None:
    early = [ball(f, 500.0 + f * STEP, 300.0) for f in (0, 1, 2, 3)]
    late = [ball(f, f * STEP, 100.0) for f in (2, 3, 4, 5)]
    forwards = tracker().track(early + late, times(6))
    backwards = tracker().track(list(reversed(late + early)), times(6))
    assert placed(forwards) == placed(backwards)
    assert forwards.position(2) == Point(x=520.0, y=300.0)


def test_a_frame_in_a_better_path_s_gap_gets_no_position_though_a_lesser_path_holds_it() -> None:
    # Better: frames 0-2 and 4-5, the gap at 3 within MAX_GAP, so one path of
    # five points spanning 0-5. Lesser: three points at 2-4, 300 px away.
    better = moving([0, 1, 2, 4, 5])
    lesser = [ball(f, 500.0 + f * STEP, 400.0) for f in (2, 3, 4)]
    result = tracker().track(better + lesser, times(6))
    assert len(result.tracks) == 2
    assert result.position(3) is None
    assert placed(result) == {
        0: (0.0, 100.0),
        1: (10.0, 100.0),
        2: (20.0, 100.0),
        4: (40.0, 100.0),
        5: (50.0, 100.0),
    }


def test_a_path_whose_every_point_lies_in_a_better_span_is_still_kept_and_counted() -> None:
    # Placing nothing is not being dropped: the lesser path is reported.
    better = moving([0, 1, 2, 4, 5])
    lesser = [ball(f, 500.0 + f * STEP, 400.0) for f in (2, 3, 4)]
    result = tracker().track(better + lesser, times(6))
    assert result.dropped_tracks == 0
    assert [t.first_frame for t in result.tracks] == [0, 2]
    assert any("2 ball path(s) kept" in note for note in result.notes), result.notes


def test_a_lesser_path_places_the_frames_outside_the_better_path_s_span() -> None:
    # Better: six points, frames 0-5. Lesser: four points, frames 4-7. Frames 4
    # and 5 are the better path's; 6 and 7 lie outside its span, so the lesser
    # path's.
    better = moving(range(6))
    lesser = [ball(f, 500.0 + f * STEP, 400.0) for f in (4, 5, 6, 7)]
    result = tracker().track(better + lesser, times(8))
    assert placed(result) == {
        0: (0.0, 100.0),
        1: (10.0, 100.0),
        2: (20.0, 100.0),
        3: (30.0, 100.0),
        4: (40.0, 100.0),
        5: (50.0, 100.0),
        6: (560.0, 400.0),
        7: (570.0, 400.0),
    }


def test_a_lesser_path_places_frames_before_a_better_path_starts() -> None:
    better = [ball(f, f * STEP, 100.0) for f in range(4, 10)]
    lesser = [ball(f, 500.0 + f * STEP, 400.0) for f in (2, 3, 4, 5)]
    result = tracker().track(better + lesser, times(10))
    assert result.position(2) == Point(x=520.0, y=400.0)
    assert result.position(3) == Point(x=530.0, y=400.0)
    assert result.position(4) == Point(x=40.0, y=100.0)
    assert result.position(5) == Point(x=50.0, y=100.0)


def test_every_better_path_s_span_blocks_not_only_the_best_s() -> None:
    # Best: frames 0-5 (six points). Second: frames 7, 8, 10, 11 (four, a gap at
    # 9). Third: frames 8-10 (three). Frame 9 lies outside the best's span but
    # inside the second's, where the second has no point: nobody places it.
    best = moving(range(6))
    second = [ball(f, 500.0 + f * STEP, 400.0) for f in (7, 8, 10, 11)]
    third = [ball(f, 900.0 + f * STEP, 700.0) for f in (8, 9, 10)]
    result = tracker().track(best + second + third, times(12))
    assert len(result.tracks) == 3
    assert result.position(9) is None
    assert result.position(8) == Point(x=580.0, y=400.0)
    assert result.position(10) == Point(x=600.0, y=400.0)


def test_coverage_counts_only_the_frames_given_a_position() -> None:
    # Frames 0-7. Better (five points): 0-2 and 4-5. Lesser (four points):
    # 3-6, its 3 in the better path's gap, 4-5 under its points, 6 outside its
    # span. Placed: 0, 1, 2, 4, 5, 6 -- six of eight; frame 3 is held by a kept
    # path and still does not count.
    better = moving([0, 1, 2, 4, 5])
    lesser = [ball(f, 500.0 + f * STEP, 400.0) for f in (3, 4, 5, 6)]
    result = tracker().track(better + lesser, times(8))
    assert sorted(result.positions) == [0, 1, 2, 4, 5, 6]
    assert result.coverage == 6 / 8
    assert any("placed in 6 frames (75%)" in note for note in result.notes), result.notes


# rally_0152 of USA - Bulgaria, frames 206-214, from the module docstring: the
# ball falling through (825, 112) at frame 210 and (830, 136) at 212, unseen at
# 211, where a shoe path's point sat at floor level, (562, 467). The ball moves
# 2.5 px across and 12 px down a frame, so its two-frame step over the gap is
# 24.5 px in 0.25 s; the speed limit is raised to let that join and stays far
# under the 430 px between the ball and the shoe.
RALLY_0152_MAX_SPEED = 200.0


def rally_0152_ball(frame: int) -> BallCandidate:
    return ball(frame, 825.0 + 2.5 * (frame - 210), 112.0 + 12.0 * (frame - 210))


def test_a_shoe_in_the_ball_s_unseen_frame_is_not_taken_for_the_ball() -> None:
    falling = [rally_0152_ball(f) for f in (206, 207, 208, 209, 210, 212, 213, 214)]
    shoe = [ball(209, 546.0, 467.0), ball(210, 554.0, 467.0), ball(211, 562.0, 467.0)]
    result = tracker(**{CONFIG_KEY_MAX_SPEED: RALLY_0152_MAX_SPEED}).track(
        falling + shoe, times(220)
    )
    assert [len(t.points) for t in result.tracks] == [8, 3]
    assert result.position(210) == Point(x=825.0, y=112.0)
    assert result.position(212) == Point(x=830.0, y=136.0)
    assert result.position(211) is None
    assert all(p.y < 467.0 for p in result.positions.values())


# -- 4g. Claim: track ids from 1 in order of first frame -----------------------


def test_track_ids_count_from_one_in_order_of_first_frame() -> None:
    # The later path closes first, so it is finished first; the ids must not
    # follow that order.
    early_long = [ball(f, f * STEP, 100.0) for f in range(10)]
    late_short = [ball(f, 500.0 + f * STEP, 300.0) for f in (2, 3, 4)]
    result = tracker().track(late_short + early_long, times(10))
    assert [t.track_id for t in result.tracks] == [1, 2]
    assert [t.first_frame for t in result.tracks] == [0, 2]


def test_first_and_last_frame_are_the_ends_of_the_path() -> None:
    result = tracker().track(moving([3, 4, 6, 7]), times(10))
    track = result.tracks[0]
    assert (track.first_frame, track.last_frame) == (3, 7)


def test_frames_are_walked_in_time_order_whatever_order_the_timestamps_arrive_in() -> None:
    stamps = dict(reversed(list(times(5).items())))
    result = tracker().track(moving(range(5)), stamps)
    assert len(result.tracks) == 1
    assert [p.frame_index for p in result.tracks[0].points] == [0, 1, 2, 3, 4]


# -- 4h. Claim: a candidate at the feet of the body in front is dropped ---------
#
# Geometry is in image pixels, y down. A standing player's box: 80 px tall, so
# the feet band is FEET_BAND * 80 = 20 px above its bottom edge at y=180.

PLAYER = Rect(x=100.0, y=100.0, width=40.0, height=80.0)
PLAYER_BOTTOM = PLAYER.y + PLAYER.height
PLAYER_CENTRE_X = PLAYER.x + PLAYER.width / 2
BAND_TOP = PLAYER_BOTTOM - FEET_BAND * PLAYER.height
# One pixel: the smallest step that is plainly on the other side of an edge.
PIXEL = 1.0


def at(frame: int, x: float, y: float) -> BallCandidate:
    return ball(frame, x, y)


def test_a_candidate_at_a_lone_player_s_shoes_is_dropped() -> None:
    shoe = at(0, PLAYER_CENTRE_X, PLAYER_BOTTOM - PIXEL)
    result = permissive().track([shoe], times(1), {0: [PLAYER]})
    assert result.feet_dropped == 1
    assert result.candidate_count == 0


def test_a_candidate_on_the_box_s_bottom_edge_is_dropped() -> None:
    result = permissive().track([at(0, PLAYER_CENTRE_X, PLAYER_BOTTOM)], times(1), {0: [PLAYER]})
    assert result.feet_dropped == 1


def test_a_candidate_exactly_at_the_top_of_the_feet_band_is_dropped() -> None:
    result = permissive().track([at(0, PLAYER_CENTRE_X, BAND_TOP)], times(1), {0: [PLAYER]})
    assert result.feet_dropped == 1


def test_a_candidate_just_above_the_feet_band_is_kept() -> None:
    result = permissive().track(
        [at(0, PLAYER_CENTRE_X, BAND_TOP - PIXEL)], times(1), {0: [PLAYER]}
    )
    assert result.feet_dropped == 0
    assert result.candidate_count == 1


def test_the_band_scales_with_the_box_height() -> None:
    # The same 15 px above the feet: inside a tall body's band, outside a short one's.
    tall = Rect(x=100.0, y=20.0, width=40.0, height=160.0)
    short = Rect(x=100.0, y=140.0, width=40.0, height=40.0)
    point = at(0, PLAYER_CENTRE_X, PLAYER_BOTTOM - 15.0)
    assert 15.0 <= FEET_BAND * tall.height and 15.0 > FEET_BAND * short.height
    assert permissive().track([point], times(1), {0: [tall]}).feet_dropped == 1
    assert permissive().track([point], times(1), {0: [short]}).feet_dropped == 0


def test_the_ball_at_a_player_s_hands_is_kept() -> None:
    hands = at(0, PLAYER_CENTRE_X, PLAYER.y + PIXEL)
    result = permissive().track([hands], times(1), {0: [PLAYER]})
    assert result.feet_dropped == 0


@pytest.mark.parametrize(
    "x", (PLAYER.x - PIXEL, PLAYER.x + PLAYER.width + PIXEL), ids=("left", "right")
)
def test_a_point_level_with_the_feet_but_outside_the_box_s_width_is_kept(x: float) -> None:
    result = permissive().track([at(0, x, PLAYER_BOTTOM - PIXEL)], times(1), {0: [PLAYER]})
    assert result.feet_dropped == 0


@pytest.mark.parametrize("x", (PLAYER.x, PLAYER.x + PLAYER.width), ids=("left", "right"))
def test_a_point_on_the_box_s_side_edge_at_the_feet_is_dropped(x: float) -> None:
    result = permissive().track([at(0, x, PLAYER_BOTTOM - PIXEL)], times(1), {0: [PLAYER]})
    assert result.feet_dropped == 1


def test_a_point_below_the_box_is_kept() -> None:
    result = permissive().track(
        [at(0, PLAYER_CENTRE_X, PLAYER_BOTTOM + PIXEL)], times(1), {0: [PLAYER]}
    )
    assert result.feet_dropped == 0


# rally_0180's set, as the module docstring describes it: the ball above the
# setter's head lies in the bottom band of a far player standing behind him.
# The far player is smaller and higher in the image, his feet just below the
# ball; the setter's box holds the ball near its top.
SETTER = PLAYER
FAR_PLAYER = Rect(x=90.0, y=40.0, width=50.0, height=64.0)
OVER_THE_SETTER = Point(x=PLAYER_CENTRE_X, y=SETTER.y + 0.5 * PIXEL)


def assert_the_set_example_is_in_the_far_player_s_band_only() -> None:
    """The geometry's own precondition, so the tests below test what they say."""
    far_bottom = FAR_PLAYER.y + FAR_PLAYER.height
    assert far_bottom - OVER_THE_SETTER.y <= FEET_BAND * FAR_PLAYER.height
    assert FAR_PLAYER.x <= OVER_THE_SETTER.x <= FAR_PLAYER.x + FAR_PLAYER.width
    assert PLAYER_BOTTOM - OVER_THE_SETTER.y > FEET_BAND * SETTER.height


@pytest.mark.parametrize("order", ("setter_first", "far_first"))
def test_the_ball_over_the_setter_s_head_at_a_far_player_s_feet_is_kept(order: str) -> None:
    assert_the_set_example_is_in_the_far_player_s_band_only()
    boxes = [SETTER, FAR_PLAYER] if order == "setter_first" else [FAR_PLAYER, SETTER]
    candidate = at(0, OVER_THE_SETTER.x, OVER_THE_SETTER.y)
    result = permissive().track([candidate], times(1), {0: boxes})
    assert result.feet_dropped == 0
    assert result.candidate_count == 1


def test_the_far_player_alone_would_drop_the_same_point() -> None:
    # The point is a shoe of the far player's when nobody stands in front of it,
    # so the setter's box is what keeps it above.
    candidate = at(0, OVER_THE_SETTER.x, OVER_THE_SETTER.y)
    result = permissive().track([candidate], times(1), {0: [FAR_PLAYER]})
    assert result.feet_dropped == 1


def test_the_band_that_decides_is_the_front_body_s_even_when_listed_second() -> None:
    # A shorter box ending a pixel higher also holds the point, but far above
    # its own band; the player's box reaches lower, and in his band it is a shoe.
    other = Rect(x=PLAYER.x, y=PLAYER_BOTTOM - PIXEL - 40.0, width=PLAYER.width, height=40.0)
    shoe = at(0, PLAYER_CENTRE_X, PLAYER_BOTTOM - 15.0)
    other_bottom = other.y + other.height
    assert other.y <= shoe.position.y <= other_bottom < PLAYER_BOTTOM
    assert other_bottom - shoe.position.y > FEET_BAND * other.height
    result = permissive().track([shoe], times(1), {0: [other, PLAYER]})
    assert result.feet_dropped == 1


# Two players standing on one image row: the nearer looks taller. A point 15 px
# above their shared bottom is inside the tall one's band (20 px) and outside the
# short one's (10 px), so which is in front decides it.
TALL = Rect(x=100.0, y=100.0, width=40.0, height=80.0)
SHORT = Rect(x=110.0, y=140.0, width=20.0, height=40.0)
BETWEEN_BANDS = Point(x=PLAYER_CENTRE_X, y=PLAYER_BOTTOM - 15.0)


def assert_between_the_two_bands(tall: Rect, short: Rect) -> None:
    """The geometry's own precondition: the point is held by both, in the tall band only."""
    for box in (tall, short):
        assert box.x <= BETWEEN_BANDS.x <= box.x + box.width
        assert box.y <= BETWEEN_BANDS.y <= box.y + box.height
    assert tall.y + tall.height - BETWEEN_BANDS.y <= FEET_BAND * tall.height
    assert short.y + short.height - BETWEEN_BANDS.y > FEET_BAND * short.height


@pytest.mark.parametrize("order", ("tall_first", "short_first"))
def test_of_two_boxes_reaching_equally_low_the_taller_is_in_front(order: str) -> None:
    assert TALL.y + TALL.height == SHORT.y + SHORT.height
    assert_between_the_two_bands(TALL, SHORT)
    boxes = [TALL, SHORT] if order == "tall_first" else [SHORT, TALL]
    candidate = at(0, BETWEEN_BANDS.x, BETWEEN_BANDS.y)
    result = permissive().track([candidate], times(1), {0: boxes})
    assert result.feet_dropped == 1


@pytest.mark.parametrize("order", ("tall_first", "short_first"))
def test_a_shorter_box_reaching_lower_is_in_front_of_a_taller_one(order: str) -> None:
    # Height only breaks a tie: a pixel lower is nearer the camera whatever the size.
    short = Rect(x=SHORT.x, y=SHORT.y + PIXEL, width=SHORT.width, height=SHORT.height)
    assert short.y + short.height > TALL.y + TALL.height
    assert_between_the_two_bands(TALL, short)
    boxes = [TALL, short] if order == "tall_first" else [short, TALL]
    candidate = at(0, BETWEEN_BANDS.x, BETWEEN_BANDS.y)
    result = permissive().track([candidate], times(1), {0: boxes})
    assert result.feet_dropped == 0


def test_no_people_given_drops_nothing_and_says_nothing_of_feet() -> None:
    shoe = at(0, PLAYER_CENTRE_X, PLAYER_BOTTOM - PIXEL)
    result = permissive().track([shoe], times(1))
    assert result.feet_dropped == 0
    assert result.candidate_count == 1
    assert not any("box heights of the bottom" in note for note in result.notes), result.notes


def test_a_frame_with_no_people_listed_drops_nothing_in_it() -> None:
    shoe = at(1, PLAYER_CENTRE_X, PLAYER_BOTTOM - PIXEL)
    result = permissive().track([shoe], times(2), {0: [PLAYER]})
    assert result.feet_dropped == 0


def test_a_person_drops_only_candidates_in_his_own_frame() -> None:
    shoes = [at(0, PLAYER_CENTRE_X, PLAYER_BOTTOM - PIXEL), at(1, PLAYER_CENTRE_X, PLAYER_BOTTOM - PIXEL)]
    result = permissive().track(shoes, times(2), {0: [PLAYER], 1: []})
    assert result.feet_dropped == 1
    assert result.candidate_count == 1


def test_a_faint_candidate_at_the_feet_counts_as_faint_not_as_a_shoe() -> None:
    faint = ball(0, PLAYER_CENTRE_X, PLAYER_BOTTOM - PIXEL, confidence=MIN_CONFIDENCE / 2)
    result = permissive().track([faint], times(1), {0: [PLAYER]})
    assert result.feet_dropped == 0


def test_a_shoe_beside_the_ball_s_path_no_longer_steals_it() -> None:
    # Frame 2 holds the ball one STEP on and a shoe half a STEP on. Without the
    # people the shoe is the cheaper pair and the path breaks at it.
    path = moving(range(5))
    shoe_x = path[1].position.x + STEP / 2
    foot = Rect(x=shoe_x - 2.0, y=path[2].position.y - 79.0, width=4.0, height=80.0)
    shoe = at(2, shoe_x, path[2].position.y)
    assert foot.y + foot.height - shoe.position.y <= FEET_BAND * foot.height
    assert not (foot.x <= path[2].position.x <= foot.x + foot.width)
    blind = tracker().track(path + [shoe], times(5))
    assert blind.tracks[0].points == (path[0], path[1], shoe), "the shoe no longer steals the path"
    seeing = tracker().track(path + [shoe], times(5), {2: [foot]})
    assert len(seeing.tracks) == 1
    assert seeing.tracks[0].points == tuple(path)
    assert seeing.feet_dropped == 1


def test_the_note_names_the_shoes_dropped_and_the_band() -> None:
    shoes = [at(f, PLAYER_CENTRE_X, PLAYER_BOTTOM - PIXEL) for f in range(3)]
    result = permissive().track(shoes, times(3), {f: [PLAYER] for f in range(3)})
    assert (
        f"3 candidate(s) dropped within {FEET_BAND:g} box heights of the bottom of the body "
        f"in front: a shoe, not the ball"
    ) in result.notes


def test_the_note_says_none_were_dropped_when_people_were_given() -> None:
    result = permissive().track(moving(range(3)), times(3), {})
    assert any(note.startswith("0 candidate(s) dropped within") for note in result.notes)


def test_shoes_are_not_counted_as_candidates_in_the_note() -> None:
    candidates = moving(range(4)) + [at(0, PLAYER_CENTRE_X + 500.0, PLAYER_BOTTOM)]
    shifted = Rect(x=PLAYER.x + 500.0, y=PLAYER.y, width=PLAYER.width, height=PLAYER.height)
    result = permissive().track(candidates, times(4), {0: [shifted]})
    assert result.candidate_count == 4
    assert any("from 4 candidates" in note for note in result.notes), result.notes


# -- 4i. detect: person boxes from the same model call, at person_confidence ---


SHOE_BOX = Rect(x=PLAYER_CENTRE_X - 2.0, y=PLAYER_BOTTOM - 4.0, width=4.0, height=4.0)


def test_detect_without_a_person_confidence_asks_only_for_balls_and_drops_nothing() -> None:
    finder = StubFinder({"a": [(SHOE_BOX, 0.9)]}, people={"a": [(PLAYER, 0.99)]})
    result = permissive().detect(["a"], times(1), [0], finder)
    assert finder.seen == ["a"] and finder.both == []
    assert result.feet_dropped == 0
    assert result.candidate_count == 1


def test_detect_with_a_person_confidence_asks_for_both_in_one_call_per_image() -> None:
    finder = StubFinder({}, people={})
    permissive().detect(["a", "b"], times(2), [0, 1], finder, person_confidence=0.5)
    assert finder.both == ["a", "b"] and finder.seen == []


def test_detect_drops_a_shoe_by_a_person_exactly_at_the_person_confidence() -> None:
    finder = StubFinder({"a": [(SHOE_BOX, 0.9)]}, people={"a": [(PLAYER, 0.5)]})
    result = permissive().detect(["a"], times(1), [0], finder, person_confidence=0.5)
    assert result.feet_dropped == 1


def test_detect_ignores_a_person_under_the_person_confidence() -> None:
    finder = StubFinder({"a": [(SHOE_BOX, 0.9)]}, people={"a": [(PLAYER, 0.49)]})
    result = permissive().detect(["a"], times(1), [0], finder, person_confidence=0.5)
    assert result.feet_dropped == 0
    assert result.candidate_count == 1


@pytest.mark.parametrize(
    "people_in, dropped", (("a", 0), ("b", 1)), ids=("other_image", "same_image")
)
def test_detect_keys_each_image_s_people_to_its_own_frame_index(
    people_in: str, dropped: int
) -> None:
    # Frame indices that are not 0..n-1, and the shoe only in image "b": the
    # player drops it only when he was found in that same image.
    finder = StubFinder({"b": [(SHOE_BOX, 0.9)]}, people={people_in: [(PLAYER, 0.9)]})
    result = permissive().detect(
        ["a", "b"], {7: 0.0, 8: FRAME}, [7, 8], finder, person_confidence=0.5
    )
    assert result.feet_dropped == dropped


# -- 4j. Claim: a shoe run in the lower of two overlapping paths is cut --------
#
# The ball is a path along BALL_ROW at x = f * STEP; the shoe a path along
# SHOE_ROW 500 px to the right, so the two never come within a step of each
# other and never join. A shoe's box is a player 80 px tall (a feet band of
# FEET_BAND * 80 = 20 px) whose bottom edge sits one pixel above the shoe: the
# box does not hold the point, so the drop at the feet of the body in front
# never sees it, and only the cut can remove it.

BALL_ROW = 100.0
SHOE_ROW = 400.0
SHOE_OFFSET_X = 500.0
CUT_PLAYER_HEIGHT = 80.0
CUT_BAND = FEET_BAND * CUT_PLAYER_HEIGHT
CUT_NOTE_TAIL = (
    "point(s) cut from paths below another path at the same time, every point of "
    "their run at someone's feet: a shoe, not the ball"
)


def ball_path(frames: Iterable[int], y: float = BALL_ROW) -> list[BallCandidate]:
    return [ball(f, f * STEP, y) for f in frames]


def shoe_path(
    frames: Iterable[int], y: float = SHOE_ROW, offset: float = SHOE_OFFSET_X
) -> list[BallCandidate]:
    return [ball(f, offset + f * STEP, y) for f in frames]


def box_above(
    point: BallCandidate,
    below_bottom: float = PIXEL,
    left: float = 20.0,
    right: float = 20.0,
    height: float = CUT_PLAYER_HEIGHT,
) -> Rect:
    """A player's box whose bottom edge lies ``below_bottom`` px above the point.

    Negative puts the bottom below the point, so the box holds it. ``left`` and
    ``right`` are how far the box reaches either side of the point.
    """
    bottom = point.position.y - below_bottom
    return Rect(x=point.position.x - left, y=bottom - height, width=left + right, height=height)


def feet_under(points: Iterable[BallCandidate], **shape: float) -> dict[int, list[Rect]]:
    """A shoe box above each point, every frame's boxes together."""
    people: dict[int, list[Rect]] = {}
    for p in points:
        people.setdefault(p.frame_index, []).append(box_above(p, **shape))
    return people


def merged(*people: dict[int, list[Rect]]) -> dict[int, list[Rect]]:
    out: dict[int, list[Rect]] = {}
    for frames in people:
        for frame, boxes in frames.items():
            out.setdefault(frame, []).extend(boxes)
    return out


def frames_of(result: BallResult) -> list[list[int]]:
    return [[p.frame_index for p in track.points] for track in result.tracks]


def assert_not_dropped_at_the_feet(result: BallResult) -> None:
    """The precondition of every cut test: the shoe got into a path at all."""
    assert result.feet_dropped == 0


def test_a_shoe_path_below_the_ball_at_the_same_frames_is_cut_and_dropped() -> None:
    ball_points = ball_path(range(6))
    shoe = shoe_path(range(6))
    result = tracker().track(ball_points + shoe, times(6), feet_under(shoe))
    assert_not_dropped_at_the_feet(result)
    assert frames_of(result) == [[0, 1, 2, 3, 4, 5]]
    assert result.tracks[0].points == tuple(ball_points)
    assert [t.track_id for t in result.tracks] == [1]
    assert result.shoe_cut == 6
    assert placed(result) == {f: (f * STEP, BALL_ROW) for f in range(6)}


def test_without_person_boxes_nothing_is_cut_and_nothing_said_of_cutting() -> None:
    shoe = shoe_path(range(6))
    result = tracker().track(ball_path(range(6)) + shoe, times(6))
    assert frames_of(result) == [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]]
    assert result.shoe_cut == 0
    assert not any(CUT_NOTE_TAIL in note for note in result.notes), result.notes


def test_people_given_but_none_in_the_shoe_s_frames_cut_nothing() -> None:
    shoe = shoe_path(range(6))
    result = tracker().track(ball_path(range(6)) + shoe, times(6), {})
    assert len(result.tracks) == 2
    assert result.shoe_cut == 0
    assert f"0 {CUT_NOTE_TAIL}" in result.notes


def test_a_box_in_another_frame_does_not_put_a_point_at_feet() -> None:
    # Every shoe box is listed one frame late, so frame 0's shoe has no box at
    # all and the run is not wholly at feet.
    shoe = shoe_path(range(6))
    late = {p.frame_index + 1: [box_above(p)] for p in shoe}
    result = tracker().track(ball_path(range(6)) + shoe, times(7), late)
    assert len(result.tracks) == 2
    assert result.shoe_cut == 0


# Which path is lower: the median row of its points in the overlap.

# A step 700 px long per frame: lets one path jump 600 px of rows in the tests
# below while every pair of paths stays further apart than that.
JUMP_SPEED = 700.0 / FRAME


def test_the_lower_path_is_judged_by_its_rows_in_the_overlap_not_over_the_whole_path() -> None:
    # The first path runs along row 700 for frames 0-5 and row 100 for 6-9;
    # the shoe joins at frames 6-9 along row 400. Over the whole path the first
    # is lower (median 700); in the overlap it is higher (100), so the shoe is cut.
    first = [ball(f, f * STEP, 700.0 if f < 6 else 100.0) for f in range(10)]
    shoe = [ball(f, 1000.0 + f * STEP, SHOE_ROW) for f in range(6, 10)]
    assert sorted(p.position.y for p in first)[len(first) // 2] > SHOE_ROW
    result = tracker(**{CONFIG_KEY_MAX_SPEED: JUMP_SPEED}).track(
        first + shoe, times(10), feet_under(shoe)
    )
    assert_not_dropped_at_the_feet(result)
    assert frames_of(result) == [list(range(10))]
    assert result.shoe_cut == 4


def test_an_even_overlap_is_judged_by_the_upper_of_its_two_middle_rows() -> None:
    # Over four frames the jumping path holds rows 100, 100, 500, 500 and the
    # other path row 400. The upper median, 500, makes the jumping path the
    # lower one; the lower median (100) and the mean (300) would not. Every
    # point of the jumping path is at a shoe box, none of the other's, so only
    # the jumping path's lowness can cut anything.
    jumping = [ball(f, f * STEP, y) for f, y in zip(range(4), (100.0, 100.0, 500.0, 500.0))]
    steady = [ball(f, 1000.0 + f * STEP, SHOE_ROW) for f in range(4)]
    rows = sorted(p.position.y for p in jumping)
    assert rows[1] < SHOE_ROW < rows[2] and sum(rows) / 4 < SHOE_ROW
    result = tracker(**{CONFIG_KEY_MAX_SPEED: JUMP_SPEED}).track(
        jumping + steady, times(4), feet_under(jumping)
    )
    assert_not_dropped_at_the_feet(result)
    assert [t.points for t in result.tracks] == [tuple(steady)]
    assert result.shoe_cut == 4


def test_of_two_shoe_paths_on_one_row_the_later_in_order_loses_and_the_first_is_kept() -> None:
    # Equal medians: the code takes the second of the pair, in the order paths
    # are numbered (first frame, then further left), as the lower. Only one of
    # the two is ever cut.
    left = shoe_path(range(6), offset=0.0)
    right = shoe_path(range(6), offset=SHOE_OFFSET_X)
    result = tracker().track(right + left, times(6), feet_under(left + right))
    assert_not_dropped_at_the_feet(result)
    assert [t.points for t in result.tracks] == [tuple(left)]
    assert result.shoe_cut == 6


def test_the_upper_path_is_never_cut_however_its_points_sit() -> None:
    # The ball's own points are at feet too; it is the higher, so it stays.
    ball_points = ball_path(range(6))
    shoe = shoe_path(range(6))
    result = tracker().track(ball_points + shoe, times(6), feet_under(ball_points + shoe))
    assert [t.points for t in result.tracks] == [tuple(ball_points)]


def test_a_path_with_no_point_inside_the_overlap_is_not_judged_against_it() -> None:
    # The upper path is unseen for frames 4-7 (a gap of five frames, allowed
    # here); the shoe lies wholly in that gap. The spans overlap but the upper
    # path has no row there to be higher with, so nothing is cut.
    upper = ball_path([0, 1, 2, 3, 8, 9, 10, 11])
    shoe = shoe_path([5, 6, 7])
    result = tracker(**{CONFIG_KEY_MAX_GAP: 5 * FRAME}).track(
        upper + shoe, times(12), feet_under(shoe)
    )
    assert frames_of(result) == [[0, 1, 2, 3, 8, 9, 10, 11], [5, 6, 7]]
    assert result.shoe_cut == 0


def test_paths_that_do_not_overlap_in_time_are_not_compared() -> None:
    shoe = shoe_path(range(4))
    later = ball_path(range(6, 10))
    result = tracker().track(shoe + later, times(10), feet_under(shoe))
    assert frames_of(result) == [[0, 1, 2, 3], [6, 7, 8, 9]]
    assert result.shoe_cut == 0


def test_every_shoe_path_under_the_ball_is_cut() -> None:
    ball_points = ball_path(range(6))
    near = shoe_path(range(6))
    nearer = shoe_path(range(6), y=700.0, offset=1000.0)
    result = tracker().track(
        nearer + ball_points + near, times(6), feet_under(near + nearer)
    )
    assert [t.points for t in result.tracks] == [tuple(ball_points)]
    assert result.shoe_cut == 12


# Runs: only those reaching into the overlap are cut, and only whole.
# A one-frame hole is two frames since the last point, MAX_GAP exactly, so the
# shoe path continues across it as one path of two runs.


def test_a_run_ending_before_the_overlap_is_kept_and_the_one_inside_it_cut() -> None:
    shoe = shoe_path([0, 1, 2, 4, 5, 6, 7])
    result = tracker().track(ball_path(range(4, 10)) + shoe, times(10), feet_under(shoe))
    assert frames_of(result) == [[0, 1, 2], [4, 5, 6, 7, 8, 9]]
    assert result.shoe_cut == 4


def test_a_run_ending_on_the_overlap_s_first_frame_is_cut_whole() -> None:
    # The ball starts at frame 3, the shoe's first run is 0-3: it reaches into
    # the overlap by one frame and loses all four. Its second run has no box.
    shoe = shoe_path([0, 1, 2, 3, 5, 6, 7])
    first_run = [p for p in shoe if p.frame_index <= 3]
    result = tracker().track(ball_path(range(3, 10)) + shoe, times(10), feet_under(first_run))
    assert frames_of(result) == [[3, 4, 5, 6, 7, 8, 9], [5, 6, 7]]
    assert result.shoe_cut == 4


def test_a_run_starting_on_the_overlap_s_last_frame_is_cut_whole() -> None:
    # The ball ends at frame 6, the shoe's second run is 6-8: one frame inside.
    # Its first run, 0-4, has no box and stays.
    shoe = shoe_path([0, 1, 2, 3, 4, 6, 7, 8])
    second_run = [p for p in shoe if p.frame_index >= 6]
    result = tracker().track(ball_path(range(7)) + shoe, times(9), feet_under(second_run))
    assert frames_of(result) == [[0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4]]
    assert result.shoe_cut == 3


def test_a_run_starting_after_the_overlap_is_kept() -> None:
    shoe = shoe_path([0, 1, 2, 3, 4, 6, 7, 8])
    result = tracker().track(ball_path(range(5)) + shoe, times(9), feet_under(shoe))
    assert frames_of(result) == [[0, 1, 2, 3, 4], [6, 7, 8]]
    assert result.shoe_cut == 5


def test_a_run_with_one_point_away_from_every_foot_is_kept_whole() -> None:
    shoe = shoe_path(range(6))
    boxes = feet_under(p for p in shoe if p.frame_index != 3)
    result = tracker().track(ball_path(range(6)) + shoe, times(6), boxes)
    assert [t.points for t in result.tracks] == [tuple(ball_path(range(6))), tuple(shoe)]
    assert result.shoe_cut == 0


def test_a_cut_path_is_not_held_to_the_keep_rule_again() -> None:
    # Before the cut the shoe path has six points; after it, frames 0 and 1:
    # two points, 10 px apart, under both MIN_POINTS and MIN_TRAVEL. It stays.
    shoe = shoe_path([0, 1, 3, 4, 5, 6])
    assert 2 < MIN_POINTS and STEP < MIN_TRAVEL
    result = tracker().track(ball_path(range(3, 9)) + shoe, times(9), feet_under(shoe))
    assert frames_of(result) == [[0, 1], [3, 4, 5, 6, 7, 8]]
    assert result.position(0) == Point(x=SHOE_OFFSET_X, y=SHOE_ROW)
    assert result.position(1) == Point(x=SHOE_OFFSET_X + STEP, y=SHOE_ROW)


# After the cut: the order paths are numbered and ranked in, the pieces a cut
# leaves, and what the cut does and does not count as dropped.


def test_after_a_cut_the_path_starting_first_wins_a_tie_and_ids_follow_first_frames() -> None:
    # The shoe path starts at frame 0 and loses its run 0-2 under the ball,
    # leaving frames 4-7. The other path, frames 3-6, matches it in length and
    # confidence and starts first, so it places frames 4-6; ids run in order
    # of first frame: 0, 3, 4.
    upper = ball_path(range(3))
    shoe = shoe_path([0, 1, 2, 4, 5, 6, 7])
    other = [ball(f, 1500.0 + f * STEP, 700.0) for f in range(3, 7)]
    result = tracker().track(
        upper + shoe + other, times(10), feet_under(p for p in shoe if p.frame_index <= 2)
    )
    assert result.shoe_cut == 3
    assert frames_of(result) == [[0, 1, 2], [3, 4, 5, 6], [4, 5, 6, 7]]
    assert [t.track_id for t in result.tracks] == [1, 2, 3]
    assert all(result.position(p.frame_index) == p.position for p in other)
    assert result.position(7) == Point(x=SHOE_OFFSET_X + 7 * STEP, y=SHOE_ROW)


def test_a_cut_in_the_middle_splits_the_path_and_the_ball_above_is_placed() -> None:
    # The shoe path holds frames 0-2, 4-7 and 9-11; its run 4-7 lies at feet
    # under the ball. Its pieces either side are two paths, not one spanning
    # 0-11, so nothing of the shoe's covers frames 4-7 and the ball places them.
    shoe = shoe_path([0, 1, 2, 4, 5, 6, 7, 9, 10, 11])
    above = ball_path(range(4, 8))
    result = tracker().track(
        shoe + above, times(12), feet_under(p for p in shoe if 4 <= p.frame_index <= 7)
    )
    assert result.shoe_cut == 4
    assert frames_of(result) == [[0, 1, 2], [4, 5, 6, 7], [9, 10, 11]]
    assert placed(result) == {
        **{f: (SHOE_OFFSET_X + f * STEP, SHOE_ROW) for f in (0, 1, 2, 9, 10, 11)},
        **{f: (f * STEP, BALL_ROW) for f in range(4, 8)},
    }


def test_a_piece_left_by_a_split_is_not_held_to_the_keep_rule() -> None:
    # Frames 0-1 are two points 10 px apart, under MIN_POINTS and MIN_TRAVEL,
    # and still a path of their own once the run 3-6 between is cut.
    shoe = shoe_path([0, 1, 3, 4, 5, 6, 8, 9, 10, 11])
    assert 2 < MIN_POINTS and STEP < MIN_TRAVEL
    result = tracker().track(
        shoe + ball_path(range(3, 7)),
        times(12),
        feet_under(p for p in shoe if 3 <= p.frame_index <= 6),
    )
    assert frames_of(result) == [[0, 1], [3, 4, 5, 6], [8, 9, 10, 11]]
    assert result.dropped_tracks == 0


def test_after_a_cut_every_pair_is_compared_again() -> None:
    # Three paths from frame 0. The shoe path holds rows 100 for frames 0-4 and
    # 500 for 6-9, every point at feet; a steady path holds row 300 for 0-9;
    # the ball holds row 50 for 0-4. Against the steady path the shoe path's
    # upper median is 100, the higher, and the steady path has nothing at
    # feet, so that pair cuts nothing. Against the ball the shoe path is lower
    # and loses frames 0-4. What is left, rows 500 over 6-9, is now the lower
    # against the steady path, and only comparing that pair again cuts it.
    shoe = [ball(f, f * STEP, 100.0) for f in range(5)] + [
        ball(f, f * STEP, 500.0) for f in range(6, 10)
    ]
    steady = [ball(f, 500.0 + f * STEP, 300.0) for f in range(10)]
    upper = [ball(f, 1000.0 + f * STEP, 50.0) for f in range(5)]
    rows = sorted(p.position.y for p in shoe)
    assert rows[len(rows) // 2] < 300.0
    result = tracker(**{CONFIG_KEY_MAX_SPEED: JUMP_SPEED}).track(
        shoe + steady + upper, times(10), feet_under(shoe)
    )
    assert_not_dropped_at_the_feet(result)
    assert [t.points for t in result.tracks] == [tuple(steady), tuple(upper)]
    assert result.shoe_cut == 9


def test_a_path_the_cut_empties_counts_in_shoe_cut_not_in_dropped() -> None:
    shoe = shoe_path(range(6))
    result = tracker().track(ball_path(range(6)) + shoe, times(6), feet_under(shoe))
    assert result.shoe_cut == 6
    assert result.dropped_tracks == 0
    assert any(note.startswith("0 path(s) dropped") for note in result.notes), result.notes
    assert f"6 {CUT_NOTE_TAIL}" in result.notes


def test_dropped_counts_the_keep_rule_s_drops_alongside_a_cut() -> None:
    # A static object, ten frames on one spot, is the keep rule's one drop.
    shoe = shoe_path(range(6))
    static = [ball(f, 900.0, 900.0) for f in range(10)]
    result = tracker().track(
        ball_path(range(6)) + shoe + static, times(10), feet_under(shoe)
    )
    assert (result.dropped_tracks, result.shoe_cut) == (1, 6)
    assert any(note.startswith("1 path(s) dropped") for note in result.notes), result.notes


# The feet band of the cut: within ``ball.feet_band_box_heights`` of a box's
# bottom, above it or below it, and within the box's width. A deep box in front
# holds every shoe here far above its own band, so a shoe inside the shoe box is
# not dropped at the feet first: the body in front is not the shoe's owner.


def front_of(point: BallCandidate) -> Rect:
    """A box reaching 100 px below the point, twice its own 25%-of-200 band."""
    return box_above(point, below_bottom=-100.0, height=200.0)


@pytest.mark.parametrize(
    "below_bottom, cut",
    (
        (CUT_BAND, True),
        (CUT_BAND + PIXEL, False),
        (0.0, True),
        (-CUT_BAND, True),
        (-(CUT_BAND + PIXEL), False),
    ),
    ids=("band_below", "past_band_below", "on_bottom", "band_above", "past_band_above"),
)
def test_the_cut_s_feet_band_reaches_both_sides_of_a_box_s_bottom(
    below_bottom: float, cut: bool
) -> None:
    shoe = shoe_path(range(6))
    people = merged(
        feet_under(shoe, below_bottom=below_bottom),
        {p.frame_index: [front_of(p)] for p in shoe},
    )
    assert 100.0 > FEET_BAND * 200.0
    result = tracker().track(ball_path(range(6)) + shoe, times(6), people)
    assert_not_dropped_at_the_feet(result)
    assert len(result.tracks) == (1 if cut else 2)
    assert result.shoe_cut == (6 if cut else 0)


def test_the_band_follows_the_box_s_own_height() -> None:
    # The same 15 px below the bottom: inside an 80 px player's 20 px band,
    # outside a 40 px player's 10 px one.
    shoe = shoe_path(range(6))
    assert FEET_BAND * 40.0 < 15.0 <= FEET_BAND * CUT_PLAYER_HEIGHT
    short = tracker().track(
        ball_path(range(6)) + shoe, times(6), feet_under(shoe, below_bottom=15.0, height=40.0)
    )
    tall = tracker().track(
        ball_path(range(6)) + shoe, times(6), feet_under(shoe, below_bottom=15.0)
    )
    assert (short.shoe_cut, tall.shoe_cut) == (0, 6)


@pytest.mark.parametrize(
    "left, right, cut",
    (
        (0.0, 40.0, True),
        (-PIXEL, 40.0 + PIXEL, False),
        (40.0, 0.0, True),
        (40.0 + PIXEL, -PIXEL, False),
    ),
    ids=("on_left_edge", "left_of_box", "on_right_edge", "right_of_box"),
)
def test_the_cut_s_feet_band_spans_the_box_s_width_edges_included(
    left: float, right: float, cut: bool
) -> None:
    shoe = shoe_path(range(6))
    result = tracker().track(
        ball_path(range(6)) + shoe, times(6), feet_under(shoe, left=left, right=right)
    )
    assert result.shoe_cut == (6 if cut else 0)


def test_the_cut_counts_any_box_not_only_the_body_in_front() -> None:
    # The shoe sits inside a deep box far from its band and inside a short
    # box's band: the drop at the feet goes by the deep one and keeps it, the
    # cut by any box and removes it.
    shoe = shoe_path(range(6))
    people = merged(
        feet_under(shoe, below_bottom=-PIXEL), {p.frame_index: [front_of(p)] for p in shoe}
    )
    result = tracker().track(ball_path(range(6)) + shoe, times(6), people)
    assert_not_dropped_at_the_feet(result)
    assert result.shoe_cut == 6


# The reporting.


def test_the_note_names_the_points_cut() -> None:
    shoe = shoe_path([0, 1, 2, 4, 5, 6, 7])
    result = tracker().track(ball_path(range(4, 10)) + shoe, times(10), feet_under(shoe))
    assert f"4 {CUT_NOTE_TAIL}" in result.notes
    assert result.shoe_cut == 4


def test_shoe_cut_counts_points_not_paths_or_runs() -> None:
    # Two shoe paths cut whole, six points each: twelve.
    ball_points = ball_path(range(6))
    shoes = shoe_path(range(6)) + shoe_path(range(6), y=700.0, offset=1000.0)
    result = tracker().track(ball_points + shoes, times(6), feet_under(shoes))
    assert result.shoe_cut == 12
    assert f"12 {CUT_NOTE_TAIL}" in result.notes


def test_detect_cuts_by_the_people_of_the_same_model_call() -> None:
    # Boxes 4 px square around each point, so the candidate is the point.
    ball_points = ball_path(range(6))
    shoe = shoe_path(range(6))

    def square(p: BallCandidate) -> Rect:
        return Rect(x=p.position.x - 2.0, y=p.position.y - 2.0, width=4.0, height=4.0)

    found = {f: [(square(p), 0.9) for p in ball_points + shoe if p.frame_index == f] for f in range(6)}
    people = {p.frame_index: [(box_above(p), 0.9)] for p in shoe}
    finder = StubFinder(found, people=people)
    seeing = tracker().detect(list(range(6)), times(6), list(range(6)), finder, person_confidence=0.5)
    blind = tracker().detect(list(range(6)), times(6), list(range(6)), StubFinder(found, people))
    assert (seeing.shoe_cut, len(seeing.tracks)) == (6, 1)
    assert (blind.shoe_cut, len(blind.tracks)) == (0, 2)


# rally_0072 of USA - Bulgaria, from the module docstring: the ball falls onto
# the jumping setter (frames 100-105), goes unseen a frame, and the ball's path
# then takes his shoe one pixel below his box (frames 107-110) while another
# path carries the ball rising above him. The setter's box is 120 px tall, a
# 30 px band; the falling ball sits 50 px or more above his bottom, outside it.
RALLY_0072_SETTER = Rect(x=600.0, y=280.0, width=60.0, height=120.0)
RALLY_0072_SHOE = Point(x=630.0, y=RALLY_0072_SETTER.y + RALLY_0072_SETTER.height + PIXEL)
# The shoe is 51 px from the ball's last point over two frames, 204 px/s; the
# rising ball 100 px from it, 400 px/s. Between the two, so the path takes the shoe.
RALLY_0072_MAX_SPEED = 240.0


def rally_0072() -> tuple[list[BallCandidate], list[BallCandidate], list[BallCandidate]]:
    falling = [ball(f, 630.0, 300.0 + STEP * (f - 100)) for f in range(100, 106)]
    shoe = [ball(f, RALLY_0072_SHOE.x, RALLY_0072_SHOE.y) for f in range(107, 111)]
    rising = [ball(f, 630.0, 250.0 - STEP * (f - 107)) for f in range(107, 111)]
    return falling, shoe, rising


def test_rally_0072_the_shoe_under_the_jumping_setter_is_cut_and_the_ball_above_placed() -> None:
    falling, shoe, rising = rally_0072()
    stage = tracker(**{CONFIG_KEY_MAX_SPEED: RALLY_0072_MAX_SPEED})
    people = {f: [RALLY_0072_SETTER] for f in range(100, 111)}

    blind = stage.track(falling + shoe + rising, times(120))
    assert [t.points for t in blind.tracks] == [tuple(falling + shoe), tuple(rising)]
    assert blind.position(108) == RALLY_0072_SHOE, "the shoe no longer takes the path"

    seeing = stage.track(falling + shoe + rising, times(120), people)
    assert_not_dropped_at_the_feet(seeing)
    assert [t.points for t in seeing.tracks] == [tuple(falling), tuple(rising)]
    assert seeing.shoe_cut == 4
    assert all(seeing.position(p.frame_index) == p.position for p in falling + rising)
    assert seeing.position(106) is None
    assert f"4 {CUT_NOTE_TAIL}" in seeing.notes


# rally_0028 of USA - Brazil, from the module docstring: two boxes on the ball
# at the set, two paths side by side for thirty frames, 14 px apart in rows
# (more than a step, so they never join), both at the setter's hands near the
# top of his box. Nothing is at anyone's feet, so nothing is cut.
RALLY_0028_SETTER = Rect(x=-50.0, y=180.0, width=400.0, height=200.0)


def test_rally_0028_two_paths_of_one_ball_side_by_side_are_both_kept() -> None:
    upper = [ball(f, f * STEP, 200.0) for f in range(30)]
    lower = [ball(f, f * STEP, 214.0) for f in range(30)]
    assert math.hypot(STEP, 14.0) > MAX_SPEED * FRAME
    bottom = RALLY_0028_SETTER.y + RALLY_0028_SETTER.height
    assert bottom - 214.0 > FEET_BAND * RALLY_0028_SETTER.height
    result = tracker().track(
        upper + lower, times(30), {f: [RALLY_0028_SETTER] for f in range(30)}
    )
    assert [t.points for t in result.tracks] == [tuple(upper), tuple(lower)]
    assert result.shoe_cut == 0
    assert f"0 {CUT_NOTE_TAIL}" in result.notes
    assert placed(result) == {f: (f * STEP, 200.0) for f in range(30)}


# -- 5. What it says it does not do ------------------------------------------


def test_paths_are_not_joined_across_a_gap_even_when_they_line_up() -> None:
    # A ball moving steadily with three frames missing: one straight line, two paths.
    candidates = moving([0, 1, 2, 3]) + moving([7, 8, 9, 10])
    result = tracker().track(candidates, times(11))
    assert len(result.tracks) == 2
    assert all(result.position(f) is None for f in (4, 5, 6))


# -- 6. The reporting ----------------------------------------------------------


def test_the_notes_report_paths_frames_and_placed_frames() -> None:
    candidates = moving(range(4)) + [ball(f, 300.0, 300.0) for f in range(10)]
    result = tracker().track(candidates, times(10))
    assert any(
        "1 ball path(s) kept over 10 frames" in note and "placed in 4 frames (40%)" in note
        for note in result.notes
    ), result.notes


def test_the_notes_name_the_dropped_count_and_both_rules() -> None:
    candidates = [ball(f, 300.0, 300.0) for f in range(10)]
    result = tracker().track(candidates, times(10))
    assert any(
        note.startswith("1 path(s) dropped")
        and f"fewer than {MIN_POINTS} points" in note
        and f"under {MIN_TRAVEL:g} px" in note
        for note in result.notes
    ), result.notes


def test_the_note_counts_only_candidates_over_the_threshold() -> None:
    candidates = moving(range(4)) + [ball(0, 900.0, confidence=MIN_CONFIDENCE / 2)]
    result = tracker().track(candidates, times(4))
    assert any("from 4 candidates" in note for note in result.notes), result.notes


def test_the_candidate_count_and_the_note_agree() -> None:
    candidates = moving(range(4)) + [ball(0, 900.0, confidence=MIN_CONFIDENCE / 2)]
    result = tracker().track(candidates, times(4))
    assert any(f"from {result.candidate_count} candidates" in n for n in result.notes)


def test_the_summary_reports_each_kept_track() -> None:
    candidates = moving([2, 3, 4, 6])
    summary = describe_ball(tracker().track(candidates, times(10)))
    assert set(summary) == {
        "frameCount",
        "candidates",
        "coverage",
        "droppedTracks",
        "feetDropped",
        "tracks",
        "notes",
    }
    assert summary["frameCount"] == 10
    assert summary["feetDropped"] == 0
    assert summary["tracks"] == [{"trackId": 1, "firstFrame": 2, "lastFrame": 6, "points": 4}]
    assert summary["coverage"] == pytest.approx(4 / 10)
    assert summary["droppedTracks"] == 0
    json.dumps(summary)


# -- 7. apply_ball -----------------------------------------------------------


def dataset(frame_count: int, ball_everywhere: bool = False) -> Dataset:
    old = Point(x=-1.0, y=-1.0) if ball_everywhere else None
    return Dataset(
        clip=ClipMetadata(
            id="synthetic",
            source_file="synthetic.mp4",
            duration=frame_count * FRAME,
            frame_rate=1 / FRAME,
            resolution=Size(width=1280, height=720),
        ),
        frames=[Frame(index=i, timestamp=i * FRAME, ball_position=old) for i in range(frame_count)],
    )


def test_apply_ball_sets_every_placed_frame() -> None:
    candidates = moving([1, 2, 3, 4])
    result = tracker().track(candidates, times(6))
    written = apply_ball(dataset(6), result)
    for c in candidates:
        assert written.frames[c.frame_index].ball_position == c.position


def test_apply_ball_clears_a_position_the_result_does_not_place() -> None:
    result = tracker().track(moving([1, 2, 3, 4]), times(6))
    written = apply_ball(dataset(6, ball_everywhere=True), result)
    assert written.frames[0].ball_position is None
    assert written.frames[5].ball_position is None


def test_apply_ball_leaves_the_input_dataset_unchanged() -> None:
    original = dataset(6, ball_everywhere=True)
    before = list(original.frames)
    apply_ball(original, tracker().track(moving([1, 2, 3, 4]), times(6)))
    assert original.frames == before


def test_apply_ball_keeps_frame_indices_and_timestamps() -> None:
    original = dataset(6)
    written = apply_ball(original, tracker().track(moving([1, 2, 3]), times(6)))
    assert [(f.index, f.timestamp) for f in written.frames] == [
        (f.index, f.timestamp) for f in original.frames
    ]


# -- 8. A realistic rally ------------------------------------------------------

# 30 fps, as the reference clip (CONTEXT.md section 1). The settings are the
# shipped starting values, restated here as test inputs; test_config.py pins
# the shipped file itself.
REAL_FPS = 30.0
REAL_SETTINGS = {
    CONFIG_KEY_MIN_CONFIDENCE: 0.05,
    CONFIG_KEY_MAX_SPEED: 1800.0,
    CONFIG_KEY_MAX_GAP: 0.17,
    CONFIG_KEY_MIN_POINTS: 6,
    CONFIG_KEY_MIN_TRAVEL: 60.0,
    CONFIG_KEY_FEET_BAND: 0.1,
}


def realistic_rally(seed: int = 3):
    """An arc with two dropouts, a static object every frame, faint floor hits.

    The arc moves 15 px per frame across and peaks at y=80, inside the 5-35 px
    per frame the config comment records for real arcs. The floor hits are
    rejection-sampled so none is in reach of an earlier one within the gap, and
    all sit well below the arc, so by construction they cannot chain.
    """
    rng = random.Random(seed)
    frame_count = 90
    stamps = {i: i / REAL_FPS for i in range(frame_count)}
    reach = REAL_SETTINGS[CONFIG_KEY_MAX_SPEED] * REAL_SETTINGS[CONFIG_KEY_MAX_GAP]

    arc_frames = [f for f in range(20, 70) if f not in (33, 51, 52)]
    arc = []
    for f in arc_frames:
        t = (f - 20) / 49
        x = 100.0 + 15.0 * (f - 20)
        y = 80.0 + 220.0 * (2 * t - 1) ** 2
        arc.append(BallCandidate(f, Point(x, y), rng.uniform(0.1, 0.6)))

    static = [BallCandidate(f, Point(1150.0, 600.0), 0.35) for f in range(frame_count)]

    noise: list[BallCandidate] = []
    for f in range(frame_count):
        if rng.random() < 0.6:
            continue
        recent = [n for n in noise if stamps[f] - stamps[n.frame_index] <= 0.17 + 1e-9]
        for _ in range(200):
            p = Point(rng.uniform(100.0, 800.0), rng.uniform(650.0, 710.0))
            if all(math.hypot(p.x - n.position.x, p.y - n.position.y) > reach for n in recent):
                noise.append(BallCandidate(f, p, rng.uniform(0.05, 0.1)))
                break
    return stamps, arc, static, noise


def test_a_realistic_rally_yields_one_path_following_the_arc() -> None:
    stamps, arc, static, noise = realistic_rally()
    assert noise, "the generator made no noise, so this test checks nothing"
    stage = BallTracker(StubConfig(REAL_SETTINGS))
    result = stage.track(arc + static + noise, stamps)
    assert len(result.tracks) == 1
    assert result.tracks[0].points == tuple(arc)
    assert result.positions == {c.frame_index: c.position for c in arc}
    assert result.coverage == pytest.approx(len(arc) / len(stamps))
    assert result.dropped_tracks == len(noise) + 1


def test_the_realistic_arc_survives_the_order_candidates_arrive_in() -> None:
    stamps, arc, static, noise = realistic_rally()
    shuffled = arc + static + noise
    random.Random(11).shuffle(shuffled)
    result = BallTracker(StubConfig(REAL_SETTINGS)).track(shuffled, stamps)
    assert len(result.tracks) == 1
    assert result.tracks[0].points == tuple(arc)


# -- 9. The CLI, --ball --------------------------------------------------------


def write_config(path: Path, values: dict[str, object]) -> Path:
    """Write a config file declaring exactly these dotted keys."""
    sections: dict[str, list[str]] = {}
    for key, value in values.items():
        section, name = key.split(".", 1)
        sections.setdefault(section, []).append(f"  {name}: {json.dumps(value)}")
    path.write_text("".join(f"{s}:\n" + "\n".join(lines) + "\n" for s, lines in sections.items()))
    return path


# FR-2's keys, which the CLI reads for ``detector.confidence``: the people it
# drops shoes by are the ones FR-2 would keep. Values are FR-2's own test
# settings' shape; only the confidence matters here.
PERSON_CONFIDENCE = 0.5
DETECTOR_SETTINGS = {
    CONFIG_KEY_CONFIDENCE: PERSON_CONFIDENCE,
    CONFIG_KEY_MIN_BOX_HEIGHT: 150.0,
    CONFIG_KEY_COURT_MARGIN: 2.0,
    CONFIG_KEY_FAR_MARGIN: 8.0,
    CONFIG_KEY_OCCLUDER_TOLERANCE: 5.0,
    CONFIG_KEY_OCCLUDER_FRACTION: 0.5,
}
CLI_SETTINGS = {**SETTINGS, **DETECTOR_SETTINGS}


@pytest.fixture(name="config_file")
def config_file_fixture(tmp_path: Path) -> Path:
    return write_config(tmp_path / "config.yaml", CLI_SETTINGS)


class FakeYolo:
    """Stands in for the YOLO seam's detector class inside the CLI.

    ``per_image`` holds each image's balls and ``people`` its people; ``calls``
    records which method was asked about which image.
    """

    built: list[dict[str, Any]] = []
    per_image: dict[str, Sequence[tuple[Rect, float]]] = {}
    people: dict[str, Sequence[tuple[Rect, float]]] = {}
    calls: list[tuple[str, Any]] = []

    def __init__(self, **options: Any) -> None:
        FakeYolo.built.append(options)

    def balls(self, image: Any) -> Sequence[tuple[Rect, float]]:
        FakeYolo.calls.append(("balls", image))
        return FakeYolo.per_image.get(image, [])

    def people_and_balls(self, image: Any) -> tuple[Sequence, Sequence]:
        FakeYolo.calls.append(("people_and_balls", image))
        return FakeYolo.people.get(image, []), FakeYolo.per_image.get(image, [])


@pytest.fixture(name="fake_seams")
def fake_seams_fixture(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Replace the frame reader and the YOLO seam in ``sys.modules``.

    Neither real module is imported, so this needs neither OpenCV nor
    ultralytics. ``load_frames`` returns each path's file name as its "image".
    """
    images = types.ModuleType("src.detect.images")

    class FrameError(Exception):
        pass

    def load_frames(paths: Sequence[Path]) -> list[Any]:
        if state.frame_error is not None:
            raise FrameError(state.frame_error)
        return [Path(p).name for p in paths]

    images.FrameError = FrameError  # type: ignore[attr-defined]
    images.load_frames = load_frames  # type: ignore[attr-defined]
    yolo = types.ModuleType("src.detect.yolo")
    yolo.YoloDetector = FakeYolo  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "src.detect.images", images)
    monkeypatch.setitem(sys.modules, "src.detect.yolo", yolo)
    monkeypatch.setattr(FakeYolo, "built", [])
    monkeypatch.setattr(FakeYolo, "per_image", {})
    monkeypatch.setattr(FakeYolo, "people", {})
    monkeypatch.setattr(FakeYolo, "calls", [])
    state = types.SimpleNamespace(frame_error=None, yolo=FakeYolo)
    return state


def box_at(x: float, y: float) -> Rect:
    return Rect(x=x - 5.0, y=y - 5.0, width=10.0, height=10.0)


def frame_paths(tmp_path: Path, count: int) -> list[str]:
    return [str(tmp_path / f"frame_{i:03d}.png") for i in range(count)]


def source_dataset(tmp_path: Path, frame_count: int = 12) -> Path:
    return write_dataset(dataset(frame_count), tmp_path / "in.json")


def test_the_cli_finds_the_ball_reports_and_writes_it_back(
    tmp_path: Path, config_file: Path, fake_seams, capsys
) -> None:
    paths = frame_paths(tmp_path, 6)
    first = 4
    for offset, path in enumerate(paths):
        fake_seams.yolo.per_image[Path(path).name] = [(box_at(offset * STEP, 100.0), 0.9)]
    written = tmp_path / "out.json"
    code = main(
        paths
        + ["--dataset", str(source_dataset(tmp_path)), "--config", str(config_file)]
        + ["--ball", "--first-index", str(first), "--write", str(written)]
    )
    assert code == EXIT_FOUND
    summary = json.loads(capsys.readouterr().out)
    assert summary["frameCount"] == len(paths)
    assert summary["tracks"] == [
        {"trackId": 1, "firstFrame": first, "lastFrame": first + 5, "points": 6}
    ]
    assert summary["coverage"] == 1.0
    back = read_dataset(written)
    for frame in back.frames:
        if first <= frame.index < first + len(paths):
            assert frame.ball_position == Point(x=(frame.index - first) * STEP, y=100.0)
        else:
            assert frame.ball_position is None


def test_the_cli_builds_the_detector_at_the_stage_s_minimum_confidence(
    tmp_path: Path, config_file: Path, fake_seams
) -> None:
    main(
        frame_paths(tmp_path, 3)
        + ["--dataset", str(source_dataset(tmp_path)), "--config", str(config_file), "--ball"]
        + ["--weights", "custom.pt"]
    )
    assert fake_seams.yolo.built == [{"confidence": MIN_CONFIDENCE, "weights": "custom.pt"}]


def test_the_cli_leaves_the_weights_to_the_seam_when_none_are_given(
    tmp_path: Path, config_file: Path, fake_seams
) -> None:
    main(
        frame_paths(tmp_path, 3)
        + ["--dataset", str(source_dataset(tmp_path)), "--config", str(config_file), "--ball"]
    )
    assert fake_seams.yolo.built == [{"confidence": MIN_CONFIDENCE}]


def test_the_cli_exits_two_when_the_ball_is_placed_nowhere(
    tmp_path: Path, config_file: Path, fake_seams, capsys
) -> None:
    code = main(
        frame_paths(tmp_path, 5)
        + ["--dataset", str(source_dataset(tmp_path)), "--config", str(config_file), "--ball"]
    )
    assert code == EXIT_EMPTY
    assert json.loads(capsys.readouterr().out)["coverage"] == 0.0


def test_the_cli_needs_no_calibration_for_the_ball(
    tmp_path: Path, config_file: Path, fake_seams
) -> None:
    source = source_dataset(tmp_path)
    assert read_dataset(source).calibration is None
    code = main(
        frame_paths(tmp_path, 3) + ["--dataset", str(source), "--config", str(config_file), "--ball"]
    )
    assert code == EXIT_EMPTY


def test_the_cli_fails_on_a_bad_config_naming_the_key(
    tmp_path: Path, fake_seams, capsys
) -> None:
    config = write_config(tmp_path / "bad.yaml", {**CLI_SETTINGS, CONFIG_KEY_MIN_POINTS: 1})
    code = main(
        frame_paths(tmp_path, 3)
        + ["--dataset", str(source_dataset(tmp_path)), "--config", str(config), "--ball"]
    )
    assert code == EXIT_FAILED
    assert f"{CONFIG_KEY_MIN_POINTS} must be at least 2" in capsys.readouterr().err
    assert fake_seams.yolo.built == []


def test_the_cli_fails_when_the_frames_are_not_frames_of_the_clip(
    tmp_path: Path, config_file: Path, fake_seams, capsys
) -> None:
    code = main(
        frame_paths(tmp_path, 3)
        + ["--dataset", str(source_dataset(tmp_path, 12)), "--config", str(config_file)]
        + ["--ball", "--first-index", "10"]
    )
    assert code == EXIT_FAILED
    err = capsys.readouterr().err
    assert "frames [12] are not frames of the dataset's clip" in err
    assert "--first-index" in err
    assert fake_seams.yolo.built == []


def test_the_cli_fails_when_the_frames_cannot_be_read(
    tmp_path: Path, config_file: Path, fake_seams, capsys
) -> None:
    fake_seams.frame_error = "frame_000.png could not be read"
    code = main(
        frame_paths(tmp_path, 3)
        + ["--dataset", str(source_dataset(tmp_path)), "--config", str(config_file), "--ball"]
    )
    assert code == EXIT_FAILED
    assert "frame_000.png could not be read" in capsys.readouterr().err


def test_the_cli_fails_on_a_missing_dataset(tmp_path: Path, config_file: Path, capsys) -> None:
    code = main(
        frame_paths(tmp_path, 3)
        + ["--dataset", str(tmp_path / "absent.json"), "--config", str(config_file), "--ball"]
    )
    assert code == EXIT_FAILED
    assert "error:" in capsys.readouterr().err


def test_the_cli_names_a_missing_library_rather_than_crashing(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    # The real frame reader, with cv2 made unimportable: the import fails as it
    # would on a machine without OpenCV, whether or not this one has it.
    monkeypatch.delitem(sys.modules, "src.detect.images", raising=False)
    monkeypatch.setitem(sys.modules, "cv2", None)
    code = main(
        frame_paths(tmp_path, 3)
        + ["--dataset", str(source_dataset(tmp_path)), "--config", str(config_file), "--ball"]
    )
    assert code == EXIT_FAILED
    assert "finding the ball needs cv2, which is not installed" in capsys.readouterr().err


def test_the_cli_without_write_leaves_the_dataset_untouched(
    tmp_path: Path, config_file: Path, fake_seams
) -> None:
    source = source_dataset(tmp_path)
    before = source.read_bytes()
    paths = frame_paths(tmp_path, 4)
    for offset, path in enumerate(paths):
        fake_seams.yolo.per_image[Path(path).name] = [(box_at(offset * STEP, 100.0), 0.9)]
    assert main(paths + ["--dataset", str(source), "--config", str(config_file), "--ball"]) == EXIT_FOUND
    assert source.read_bytes() == before


def cli_frames_with_a_shoe(tmp_path: Path, person_score: float) -> list[str]:
    """Six frames of a moving ball; frame 2 also holds a shoe of a player scored ``person_score``."""
    paths = frame_paths(tmp_path, 6)
    for offset, path in enumerate(paths):
        FakeYolo.per_image[Path(path).name] = [(box_at(offset * STEP, 100.0), 0.9)]
    shoe_frame = Path(paths[2]).name
    FakeYolo.per_image[shoe_frame] = list(FakeYolo.per_image[shoe_frame]) + [(SHOE_BOX, 0.9)]
    FakeYolo.people[shoe_frame] = [(PLAYER, person_score)]
    return paths


def test_the_cli_drops_a_shoe_by_a_player_found_at_fr2_s_confidence(
    tmp_path: Path, config_file: Path, fake_seams, capsys
) -> None:
    paths = cli_frames_with_a_shoe(tmp_path, PERSON_CONFIDENCE)
    code = main(paths + ["--dataset", str(source_dataset(tmp_path)), "--config", str(config_file), "--ball"])
    assert code == EXIT_FOUND
    summary = json.loads(capsys.readouterr().out)
    assert summary["candidates"] == len(paths)
    assert summary["feetDropped"] == 1
    assert any(note.startswith("1 candidate(s) dropped within") for note in summary["notes"])
    assert {name for name, _ in fake_seams.yolo.calls} == {"people_and_balls"}


def test_the_cli_does_not_drop_by_a_player_under_fr2_s_confidence(
    tmp_path: Path, config_file: Path, fake_seams, capsys
) -> None:
    paths = cli_frames_with_a_shoe(tmp_path, PERSON_CONFIDENCE - 0.01)
    main(paths + ["--dataset", str(source_dataset(tmp_path)), "--config", str(config_file), "--ball"])
    summary = json.loads(capsys.readouterr().out)
    assert summary["candidates"] == len(paths) + 1
    assert summary["feetDropped"] == 0
    assert any(note.startswith("0 candidate(s) dropped within") for note in summary["notes"])


def test_the_cli_fails_on_a_bad_detector_confidence_before_building_the_model(
    tmp_path: Path, fake_seams, capsys
) -> None:
    config = write_config(tmp_path / "bad.yaml", {**CLI_SETTINGS, CONFIG_KEY_CONFIDENCE: 1.5})
    code = main(
        frame_paths(tmp_path, 3)
        + ["--dataset", str(source_dataset(tmp_path)), "--config", str(config), "--ball"]
    )
    assert code == EXIT_FAILED
    assert f"{CONFIG_KEY_CONFIDENCE} must be between" in capsys.readouterr().err
    assert fake_seams.yolo.built == []


def test_the_cli_fails_on_a_bad_feet_band_naming_it(tmp_path: Path, fake_seams, capsys) -> None:
    config = write_config(tmp_path / "bad.yaml", {**CLI_SETTINGS, CONFIG_KEY_FEET_BAND: 2.0})
    code = main(
        frame_paths(tmp_path, 3)
        + ["--dataset", str(source_dataset(tmp_path)), "--config", str(config), "--ball"]
    )
    assert code == EXIT_FAILED
    assert f"{CONFIG_KEY_FEET_BAND} must be a positive number and at most 1" in capsys.readouterr().err
    assert fake_seams.yolo.built == []


# -- 10. The YOLO seam's balls() ----------------------------------------------


class FakeTensor:
    def __init__(self, values: Sequence[float]) -> None:
        self._values = list(values)

    def tolist(self) -> list[float]:
        return list(self._values)


class FakeBox:
    def __init__(self, cls: int, conf: float, xyxy: Sequence[float]) -> None:
        self.cls = cls
        self.conf = conf
        self.xyxy = [FakeTensor(xyxy)]


class FakeModel:
    """Stands in for an ultralytics model: one result with named classes."""

    NAMES = {0: "person", 32: "sports ball", 37: "surfboard"}

    def __init__(self, boxes: Sequence[FakeBox]) -> None:
        self._boxes = list(boxes)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, image: Any, **options: Any) -> list[Any]:
        self.calls.append(options)
        return [types.SimpleNamespace(names=self.NAMES, boxes=self._boxes)]


@pytest.fixture(name="yolo_seam")
def yolo_seam_fixture() -> Any:
    """The YOLO seam module, imported here and not at the top of the file.

    The seam imports ultralytics only when a model is loaded, and these tests
    inject a model, so no library is needed.
    """
    import importlib

    return importlib.import_module("src.detect.yolo")


def test_balls_keeps_only_the_sports_ball_class(yolo_seam) -> None:
    detector = yolo_seam.YoloDetector(confidence=0.05)
    detector._model = FakeModel(
        [
            FakeBox(0, 0.9, (10.0, 20.0, 60.0, 220.0)),
            FakeBox(32, 0.07, (100.0, 50.0, 112.0, 64.0)),
            FakeBox(37, 0.8, (0.0, 0.0, 5.0, 5.0)),
        ]
    )
    found = detector.balls("image")
    assert found == [(Rect(x=100.0, y=50.0, width=12.0, height=14.0), 0.07)]


def test_balls_asks_the_model_at_the_detector_s_confidence(yolo_seam) -> None:
    detector = yolo_seam.YoloDetector(confidence=0.05)
    model = FakeModel([])
    detector._model = model
    detector.balls("image")
    assert model.calls == [{"verbose": False, "conf": 0.05}]


def test_people_still_keeps_only_people(yolo_seam) -> None:
    detector = yolo_seam.YoloDetector()
    detector._model = FakeModel(
        [FakeBox(0, 0.9, (10.0, 20.0, 60.0, 220.0)), FakeBox(32, 0.7, (1.0, 1.0, 3.0, 3.0))]
    )
    assert detector.people("image") == [(Rect(x=10.0, y=20.0, width=50.0, height=200.0), 0.9)]


# -- 11. The YOLO seam's people_and_balls() -----------------------------------
#
# One model call answers both FR-2 and FR-3. The claim tested is that the pair
# it returns is exactly what people() and balls() return separately from the
# same result, with one call to the model rather than two.

PERSON_BOX = FakeBox(0, 0.9, (10.0, 20.0, 60.0, 220.0))
BALL_BOX = FakeBox(32, 0.07, (100.0, 50.0, 112.0, 64.0))
OTHER_BOX = FakeBox(37, 0.8, (0.0, 0.0, 5.0, 5.0))


def test_people_and_balls_splits_people_from_balls_and_drops_every_other_class(
    yolo_seam,
) -> None:
    detector = yolo_seam.YoloDetector(confidence=0.05)
    detector._model = FakeModel([PERSON_BOX, BALL_BOX, OTHER_BOX])
    people, balls = detector.people_and_balls("image")
    assert people == [(Rect(x=10.0, y=20.0, width=50.0, height=200.0), 0.9)]
    assert balls == [(Rect(x=100.0, y=50.0, width=12.0, height=14.0), 0.07)]


def test_people_and_balls_agrees_with_people_and_balls_called_separately(yolo_seam) -> None:
    boxes = [
        OTHER_BOX,
        BALL_BOX,
        PERSON_BOX,
        FakeBox(0, 0.3, (200.0, 30.0, 240.0, 190.0)),
        FakeBox(32, 0.5, (300.0, 40.0, 309.0, 49.0)),
    ]
    detector = yolo_seam.YoloDetector(confidence=0.05)
    detector._model = FakeModel(boxes)
    assert detector.people_and_balls("image") == (
        list(detector.people("image")),
        list(detector.balls("image")),
    )


def test_people_and_balls_keeps_the_model_s_order_within_each_class(yolo_seam) -> None:
    second_person = FakeBox(0, 0.3, (200.0, 30.0, 240.0, 190.0))
    second_ball = FakeBox(32, 0.5, (300.0, 40.0, 309.0, 49.0))
    detector = yolo_seam.YoloDetector(confidence=0.05)
    detector._model = FakeModel([second_ball, second_person, BALL_BOX, PERSON_BOX])
    people, balls = detector.people_and_balls("image")
    assert [confidence for _, confidence in people] == [0.3, 0.9]
    assert [confidence for _, confidence in balls] == [0.5, 0.07]


def test_people_and_balls_calls_the_model_once_at_the_detector_s_confidence(
    yolo_seam,
) -> None:
    detector = yolo_seam.YoloDetector(confidence=0.05)
    model = FakeModel([PERSON_BOX, BALL_BOX])
    detector._model = model
    detector.people_and_balls("image")
    assert model.calls == [{"verbose": False, "conf": 0.05}]


def test_people_and_balls_passes_an_image_size_only_when_one_is_given(yolo_seam) -> None:
    detector = yolo_seam.YoloDetector(confidence=0.05, image_size=960)
    model = FakeModel([])
    detector._model = model
    detector.people_and_balls("image")
    assert model.calls == [{"verbose": False, "conf": 0.05, "imgsz": 960}]


def test_people_and_balls_returns_two_empty_lists_for_an_empty_image(yolo_seam) -> None:
    detector = yolo_seam.YoloDetector(confidence=0.05)
    detector._model = FakeModel([OTHER_BOX])
    assert detector.people_and_balls("image") == ([], [])

