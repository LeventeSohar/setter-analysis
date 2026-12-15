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

SETTINGS = {
    CONFIG_KEY_MIN_CONFIDENCE: MIN_CONFIDENCE,
    CONFIG_KEY_MAX_SPEED: MAX_SPEED,
    CONFIG_KEY_MAX_GAP: MAX_GAP,
    CONFIG_KEY_MIN_POINTS: MIN_POINTS,
    CONFIG_KEY_MIN_TRAVEL: MIN_TRAVEL,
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
)


class StubConfig:
    """A config object with no loader behind it and no defaults."""

    def __init__(self, values: dict[str, object]) -> None:
        self._values = dict(values)

    def get(self, key: str) -> object:
        if key not in self._values:
            raise KeyError(f"{key} is not set")
        return self._values[key]


class StubFinder:
    """A ``BallFinder`` returning the boxes it was given for each image object."""

    def __init__(self, per_image: dict[Any, Sequence[tuple[Rect, float]]]) -> None:
        self._per_image = per_image
        self.seen: list[Any] = []

    def balls(self, image: Any) -> Sequence[tuple[Rect, float]]:
        self.seen.append(image)
        return self._per_image.get(image, [])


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


def test_a_confidence_above_one_is_refused_naming_the_bound() -> None:
    with pytest.raises(
        BallError, match=rf"^{re.escape(CONFIG_KEY_MIN_CONFIDENCE)} .*at most 1, got 1\.5"
    ):
        tracker(**{CONFIG_KEY_MIN_CONFIDENCE: 1.5})


def test_a_confidence_of_exactly_one_is_accepted() -> None:
    assert tracker(**{CONFIG_KEY_MIN_CONFIDENCE: 1.0}).min_confidence == 1.0


@pytest.mark.parametrize("key", (CONFIG_KEY_MAX_SPEED, CONFIG_KEY_MAX_GAP, CONFIG_KEY_MIN_TRAVEL))
def test_only_the_confidence_has_an_upper_bound(key: str) -> None:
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
        "tracks",
        "notes",
    }
    assert summary["frameCount"] == 10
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


@pytest.fixture(name="config_file")
def config_file_fixture(tmp_path: Path) -> Path:
    return write_config(tmp_path / "config.yaml", SETTINGS)


class FakeYolo:
    """Stands in for the YOLO seam's detector class inside the CLI."""

    built: list[dict[str, Any]] = []
    per_image: dict[str, Sequence[tuple[Rect, float]]] = {}

    def __init__(self, **options: Any) -> None:
        FakeYolo.built.append(options)

    def balls(self, image: Any) -> Sequence[tuple[Rect, float]]:
        return FakeYolo.per_image.get(image, [])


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
    config = write_config(tmp_path / "bad.yaml", {**SETTINGS, CONFIG_KEY_MIN_POINTS: 1})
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

