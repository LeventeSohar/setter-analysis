"""
Tests for FR-5, player tracking.

The stage joins per-frame detections into identities. Every test here builds its
detections by hand through the stage's ``DetectionLike`` Protocol: no video, no
model, no detector stage and no config file (NFR-R8).

Geometry is stated in the stage's own unit. ``GATE`` is how far a player may move
in one frame, in box heights, derived from the stub config rather than restated,
and every step below is a fraction or multiple of it. A box is ``HEIGHT`` pixels
tall unless a test is about box height, so a step of ``k * GATE`` box heights is
``k * GATE * HEIGHT`` pixels.

Each detection carries a court position that is a *marker*, not a projection:
the tracker must hand it through untouched, so a test can tell which detection
ended up in which track by reading the markers back.

Every detection also carries a torso colour. Unless a test is about colour it is
``NEAR_JERSEY``, so the colour gate never fires and the motion tests read exactly
as they did before colour existed. The colour tests state their offsets as
multiples of ``MAX_COLOUR``, derived from the stub config.

``appearance.py`` is a cv2 seam, so it is never imported at the top of this
file: its tests reach it through the ``appearance`` fixture, and the ones that
need OpenCV request it through the ``opencv`` fixture.
"""

from __future__ import annotations

import itertools
import math
import json
import random
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional, Sequence

import pytest

from src.dataset.schema import Point, Rect
from src.track.assignment import solve_assignment
from src.track.cli import (
    EXIT_EMPTY,
    EXIT_FAILED,
    EXIT_TRACKED,
    DetectionsFileError,
    FileDetection,
    describe,
    main,
    read_detections,
)
from src.track.tracker import (
    CONFIG_KEY_MAX_COLOUR,
    CONFIG_KEY_MAX_MISSING,
    CONFIG_KEY_MAX_SPEED,
    CONFIG_KEY_MIN_CONFIRM,
    PlayerTracker,
    Track,
    TrackedObservation,
    TrackError,
    TrackingResult,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

SETTINGS = {
    CONFIG_KEY_MAX_SPEED: 8.0,
    CONFIG_KEY_MIN_CONFIRM: 3,
    CONFIG_KEY_MAX_MISSING: 0.5,
    CONFIG_KEY_MAX_COLOUR: 20.0,
}

ALL_KEYS = tuple(SETTINGS)

# rally_0001 is 30 fps (CONTEXT.md section 1, measured by `python -m src.clip`).
DT = 1.0 / 30.0

# A near-court player's box; YOLO measured 185 to 297 px on rally_0001.
HEIGHT = 200.0

# The furthest a player may move in one frame, in box heights.
GATE = SETTINGS[CONFIG_KEY_MAX_SPEED] * DT

# A 0.9 m jump moves a player's box 0.474 box heights and his projected feet
# 5.0 to 7.1 m (CONTEXT.md section 6, FR-5, measured from the recovered camera).
JUMP_BOX_HEIGHTS = 0.474
JUMP_FEET_METRES = 5.0

# The torso colours (CIELAB a*, b*) of the two teams on rally_0001, measured as
# team medians: near (38, 11), far (-5, 37), fifty units apart
# (config/default.yaml, track.max_colour_distance).
NEAR_JERSEY = (38.0, 11.0)
FAR_JERSEY = (-5.0, 37.0)

# How far a colour may lie from a track's reference, from the stub config.
MAX_COLOUR = SETTINGS[CONFIG_KEY_MAX_COLOUR]


class StubConfig:
    """A config object with no loader behind it and no defaults."""

    def __init__(self, values: dict[str, object]) -> None:
        self._values = dict(values)

    def get(self, key: str) -> object:
        if key not in self._values:
            raise KeyError(f"{key} is not set")
        return self._values[key]


@dataclass(frozen=True)
class Seen:
    """A detection, satisfying the stage's ``DetectionLike`` Protocol."""

    frame_index: int
    box: Rect
    court_position: Point
    appearance: tuple = NEAR_JERSEY


def seen(
    frame: int,
    cx: float,
    cy: float,
    height: float = HEIGHT,
    marker: Optional[Point] = None,
    colour: Sequence[float] = NEAR_JERSEY,
) -> Seen:
    """Return a detection whose box is centred on ``(cx, cy)`` pixels."""
    width = height * 0.4
    box = Rect(x=cx - width / 2.0, y=cy - height / 2.0, width=width, height=height)
    court = marker if marker is not None else Point(x=cx / 100.0, y=cy / 100.0)
    return Seen(frame_index=frame, box=box, court_position=court, appearance=tuple(colour))


def shifted(colour: Sequence[float], da: float = 0.0, db: float = 0.0) -> tuple[float, float]:
    """Return a colour moved by ``(da, db)`` in the (a*, b*) plane."""
    return (colour[0] + da, colour[1] + db)


def times(count: int, dt: float = DT) -> dict[int, float]:
    """Return evenly spaced timestamps for frames ``0 .. count - 1``."""
    return {index: index * dt for index in range(count)}


def make(**overrides: object) -> PlayerTracker:
    """Build the stage from ``SETTINGS`` with some keys replaced."""
    return PlayerTracker(StubConfig({**SETTINGS, **overrides}))


def markers(track: Track) -> list[Point]:
    """Return a track's court positions, which the tests use as labels."""
    return list(track.court_positions())


@pytest.fixture(name="stage")
def stage_fixture() -> PlayerTracker:
    return make()


# --- Construction validates every threshold ----------------------------------


@pytest.mark.parametrize("key", ALL_KEYS)
def test_an_unset_threshold_fails_at_construction(key: str) -> None:
    values = {name: value for name, value in SETTINGS.items() if name != key}
    with pytest.raises(TrackError, match="not available") as error:
        PlayerTracker(StubConfig(values))
    assert key in str(error.value)


RATE_KEYS = (CONFIG_KEY_MAX_SPEED, CONFIG_KEY_MAX_MISSING, CONFIG_KEY_MAX_COLOUR)


@pytest.mark.parametrize("key", RATE_KEYS)
@pytest.mark.parametrize("value", ("fast", None, True, [8.0]))
def test_a_rate_that_is_not_a_number_is_refused(key: str, value: object) -> None:
    with pytest.raises(TrackError, match="must be a number") as error:
        make(**{key: value})
    assert key in str(error.value)


@pytest.mark.parametrize("key", RATE_KEYS)
@pytest.mark.parametrize("value", (0, 0.0, -1.0, float("inf"), float("nan")))
def test_a_rate_that_is_not_positive_and_finite_is_refused(key: str, value: float) -> None:
    with pytest.raises(TrackError, match="must be a positive number") as error:
        make(**{key: value})
    assert key in str(error.value)


@pytest.mark.parametrize("value", (3.0, "3", True, None))
def test_a_confirm_count_that_is_not_a_whole_number_is_refused(value: object) -> None:
    with pytest.raises(TrackError, match="must be a whole number") as error:
        make(**{CONFIG_KEY_MIN_CONFIRM: value})
    assert CONFIG_KEY_MIN_CONFIRM in str(error.value)


@pytest.mark.parametrize("value", (0, -2))
def test_a_confirm_count_below_one_is_refused(value: int) -> None:
    with pytest.raises(TrackError, match="must be at least 1") as error:
        make(**{CONFIG_KEY_MIN_CONFIRM: value})
    assert CONFIG_KEY_MIN_CONFIRM in str(error.value)


def test_the_thresholds_read_are_the_thresholds_used(stage: PlayerTracker) -> None:
    assert stage.max_speed == SETTINGS[CONFIG_KEY_MAX_SPEED]
    assert stage.max_missing_seconds == SETTINGS[CONFIG_KEY_MAX_MISSING]
    assert stage.min_confirm_observations == SETTINGS[CONFIG_KEY_MIN_CONFIRM]
    assert stage.max_colour_distance == SETTINGS[CONFIG_KEY_MAX_COLOUR]


def test_a_whole_number_speed_is_accepted_as_a_float() -> None:
    assert make(**{CONFIG_KEY_MAX_SPEED: 8}).max_speed == 8.0
    assert isinstance(make(**{CONFIG_KEY_MAX_SPEED: 8}).max_speed, float)


# --- Wiring faults raise -----------------------------------------------------


def test_no_timestamps_raises(stage: PlayerTracker) -> None:
    with pytest.raises(TrackError, match="no frame timestamps were given"):
        stage.track([], {})


@pytest.mark.parametrize("later", (0.0, -DT))
def test_timestamps_that_do_not_increase_raise(stage: PlayerTracker, later: float) -> None:
    with pytest.raises(TrackError, match="timestamps must increase with the frame index") as error:
        stage.track([], {0: 0.0, 1: later})
    assert "frame 1" in str(error.value)


def test_timestamps_are_ordered_by_frame_index_not_by_insertion(stage: PlayerTracker) -> None:
    # Given in reverse insertion order, but increasing with the index: legal.
    stamps = {2: 2 * DT, 1: DT, 0: 0.0}
    result = stage.track([seen(frame, 500.0, 400.0) for frame in range(3)], stamps)
    assert len(result.tracks) == 1
    assert [o.frame_index for o in result.tracks[0].observations] == [0, 1, 2]


@pytest.mark.parametrize("bad", (float("nan"), float("inf"), "0.1", None, True))
def test_a_timestamp_that_is_not_a_finite_number_raises(stage: PlayerTracker, bad: object) -> None:
    with pytest.raises(TrackError, match="not a finite number") as error:
        stage.track([], {0: 0.0, 1: bad})
    assert "frame 1" in str(error.value)


def test_a_detection_in_a_frame_with_no_timestamp_raises(stage: PlayerTracker) -> None:
    with pytest.raises(TrackError, match="frame 7, which has no timestamp"):
        stage.track([seen(7, 500.0, 400.0)], times(3))


@pytest.mark.parametrize("height", (0.0, -10.0, float("nan")))
def test_a_box_with_no_height_raises(stage: PlayerTracker, height: float) -> None:
    detection = Seen(
        frame_index=0,
        box=Rect(x=0.0, y=0.0, width=10.0, height=height),
        court_position=Point(x=0.0, y=0.0),
    )
    with pytest.raises(TrackError, match="distances are measured in box heights"):
        stage.track([detection], times(2))


def test_a_detection_with_no_colour_raises(stage: PlayerTracker) -> None:
    with pytest.raises(TrackError, match="frame 1 has no colour; every detection needs one"):
        stage.track([seen(0, 500.0, 400.0), seen(1, 500.0, 400.0, colour=())], times(2))


@pytest.mark.parametrize("bad", (float("nan"), float("inf"), "38", None, True))
def test_a_colour_component_that_is_not_a_finite_number_raises(
    stage: PlayerTracker, bad: object
) -> None:
    detection = Seen(
        frame_index=0,
        box=Rect(x=0.0, y=0.0, width=10.0, height=HEIGHT),
        court_position=Point(x=0.0, y=0.0),
        appearance=(38.0, bad),
    )
    with pytest.raises(TrackError, match="every component must be a finite number") as error:
        stage.track([detection], times(1))
    assert "frame 0" in str(error.value)


def test_colours_of_different_lengths_raise(stage: PlayerTracker) -> None:
    detections = [seen(0, 500.0, 400.0), seen(1, 500.0, 400.0, colour=(50.0, 38.0, 11.0))]
    with pytest.raises(
        TrackError, match="frame 1 has a colour of 3 components where the first had 2"
    ):
        stage.track(detections, times(2))


def test_a_colour_is_validated_even_in_a_frame_nobody_else_is_in(stage: PlayerTracker) -> None:
    # The wiring check covers every detection, not only the ones that get compared.
    detections = [seen(0, 500.0, 400.0), seen(5, 900.0, 400.0, colour=(1.0,))]
    with pytest.raises(TrackError, match="where the first had 2"):
        stage.track(detections, times(6))


# --- Footage reports, never raises -------------------------------------------


def test_footage_with_nobody_in_it_reports(stage: PlayerTracker) -> None:
    result = stage.track([], times(5))
    assert result.tracks == ()
    assert result.frame_count == 5
    assert result.empty_frames == 5
    assert result.confidence == 0.0
    assert result.notes == ("no detections across 5 frames, so there is nobody to track",)


def test_detections_that_never_confirm_report_rather_than_raise(stage: PlayerTracker) -> None:
    result = stage.track([seen(0, 500.0, 400.0)], times(3))
    assert result.tracks == ()
    assert result.discarded_tracks == 1
    assert result.discarded_observations == 1
    assert result.confidence == 0.0
    assert any(
        f"no track reached {SETTINGS[CONFIG_KEY_MIN_CONFIRM]} observations" in note
        and f"{SETTINGS[CONFIG_KEY_MAX_SPEED]:g} box-heights-per-second" in note
        for note in result.notes
    )


def test_unconfirmed_tracks_score_no_confidence_even_with_clean_matches() -> None:
    # Three clean matches, but five are needed: the margins are perfect and
    # nothing was confirmed, so there is nothing to be confident about.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 5})
    result = stage.track([seen(frame, 500.0, 400.0) for frame in range(3)], times(3))
    assert result.tracks == ()
    assert result.confidence == 0.0


# --- The ordinary case -------------------------------------------------------


def test_one_still_player_is_one_track(stage: PlayerTracker) -> None:
    result = stage.track([seen(frame, 500.0, 400.0) for frame in range(5)], times(5))
    assert len(result.tracks) == 1
    track = result.tracks[0]
    assert track.track_id == 1
    assert len(track.observations) == 5
    assert (track.first_frame, track.last_frame) == (0, 4)


def test_a_track_confirms_at_exactly_the_minimum(stage: PlayerTracker) -> None:
    needed = SETTINGS[CONFIG_KEY_MIN_CONFIRM]
    enough = stage.track([seen(f, 500.0, 400.0) for f in range(needed)], times(needed))
    short = stage.track([seen(f, 500.0, 400.0) for f in range(needed - 1)], times(needed))
    assert len(enough.tracks) == 1
    assert short.tracks == ()


def test_a_single_detection_is_a_track_when_one_observation_confirms() -> None:
    result = make(**{CONFIG_KEY_MIN_CONFIRM: 1}).track([seen(0, 500.0, 400.0)], times(1))
    assert len(result.tracks) == 1
    assert result.discarded_tracks == 0


def test_two_separated_players_keep_separate_identities(stage: PlayerTracker) -> None:
    left, right = Point(x=1.0, y=3.0), Point(x=8.0, y=3.0)
    detections = [
        detection
        for frame in range(6)
        for detection in (
            seen(frame, 300.0, 400.0, marker=left),
            seen(frame, 900.0, 400.0, marker=right),
        )
    ]
    result = stage.track(detections, times(6))
    assert len(result.tracks) == 2
    assert {tuple(markers(track)) for track in result.tracks} == {(left,) * 6, (right,) * 6}


def test_track_ids_are_sequential_in_order_of_confirmation(stage: PlayerTracker) -> None:
    first, second = Point(x=1.0, y=1.0), Point(x=8.0, y=1.0)
    detections = [seen(frame, 300.0, 400.0, marker=first) for frame in range(6)] + [
        seen(frame, 900.0, 400.0, marker=second) for frame in range(2, 6)
    ]
    result = stage.track(detections, times(6))
    assert [track.track_id for track in result.tracks] == [1, 2]
    assert markers(result.track(1))[0] == first
    assert markers(result.track(2))[0] == second


def test_an_observation_keeps_what_the_detection_said(stage: PlayerTracker) -> None:
    marker = Point(x=4.25, y=7.5)
    detections = [seen(frame, 500.0, 400.0, marker=marker) for frame in range(3)]
    stamps = times(3)
    result = stage.track(detections, stamps)
    for observation, detection in zip(result.tracks[0].observations, detections):
        assert observation.box == detection.box
        assert observation.court_position == marker
        assert observation.frame_index == detection.frame_index
        assert observation.timestamp == stamps[detection.frame_index]


# --- The gate: box heights per second ---------------------------------------


@pytest.mark.parametrize("fraction, joined", ((0.9, True), (1.1, False)))
def test_a_step_beyond_the_gate_starts_a_new_track(fraction: float, joined: bool) -> None:
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    step = fraction * GATE * HEIGHT
    result = stage.track([seen(0, 500.0, 400.0), seen(1, 500.0 + step, 400.0)], times(2))
    assert len(result.tracks) == (1 if joined else 2)


def test_a_step_exactly_at_the_gate_is_still_legal() -> None:
    # Binary-exact: 8 box heights/s for 0.25 s is exactly 2 box heights.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    stamps = {0: 0.0, 1: 0.25}
    step = SETTINGS[CONFIG_KEY_MAX_SPEED] * 0.25 * HEIGHT
    result = stage.track([seen(0, 500.0, 400.0), seen(1, 500.0 + step, 400.0)], stamps)
    assert len(result.tracks) == 1


def test_the_gate_is_in_box_heights_so_a_far_player_may_move_fewer_pixels() -> None:
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    pixels = 0.75 * GATE * HEIGHT  # within the gate for a near box, twice it for half the size
    near = stage.track([seen(0, 500.0, 400.0), seen(1, 500.0 + pixels, 400.0)], times(2))
    far = stage.track(
        [seen(0, 500.0, 300.0, height=HEIGHT / 2.0), seen(1, 500.0 + pixels, 300.0, height=HEIGHT / 2.0)],
        times(2),
    )
    assert len(near.tracks) == 1
    assert len(far.tracks) == 2


@pytest.mark.parametrize("before, after", ((HEIGHT / 2.0, 1.5 * HEIGHT), (1.5 * HEIGHT, HEIGHT / 2.0)))
def test_the_unit_is_the_mean_of_both_boxes(before: float, after: float) -> None:
    # The mean of the two heights is HEIGHT. A step of 0.75 gates in that unit is
    # legal, but 1.5 gates measured in the smaller box alone, whichever it is.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    step = 0.75 * GATE * HEIGHT
    result = stage.track(
        [seen(0, 500.0, 400.0, height=before), seen(1, 500.0 + step, 400.0, height=after)],
        times(2),
    )
    assert len(result.tracks) == 1


def test_the_gate_grows_with_time_unseen() -> None:
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    step = 1.5 * GATE * HEIGHT
    next_frame = stage.track([seen(0, 500.0, 400.0), seen(1, 500.0 + step, 400.0)], times(3))
    after_a_gap = stage.track([seen(0, 500.0, 400.0), seen(2, 500.0 + step, 400.0)], times(3))
    assert len(next_frame.tracks) == 2
    assert len(after_a_gap.tracks) == 1


def test_time_comes_from_the_timestamps_not_the_frame_index() -> None:
    # Adjacent frames, but twice the usual interval apart: variable frame rate.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    step = 1.5 * GATE * HEIGHT
    result = stage.track(
        [seen(0, 500.0, 400.0), seen(1, 500.0 + step, 400.0)], {0: 0.0, 1: 2 * DT}
    )
    assert len(result.tracks) == 1


# --- What the docstrings claim -----------------------------------------------


def test_a_jump_does_not_break_a_track_and_keeps_its_court_positions(stage: PlayerTracker) -> None:
    # Rise and fall over six frames each. The feet project metres up the court
    # while airborne; the box moves a fraction of a gate per frame.
    rise = [JUMP_BOX_HEIGHTS * k / 6.0 for k in range(7)]
    profile = [0.0, 0.0] + rise + rise[-2::-1] + [0.0, 0.0]
    detections = [
        seen(
            frame,
            500.0,
            400.0 - lift * HEIGHT,
            marker=Point(x=4.5, y=3.0 + JUMP_FEET_METRES * lift / JUMP_BOX_HEIGHTS),
        )
        for frame, lift in enumerate(profile)
    ]
    result = stage.track(detections, times(len(profile)))
    assert len(result.tracks) == 1
    assert markers(result.tracks[0]) == [d.court_position for d in detections]


def test_two_players_crossing_are_not_swapped(stage: PlayerTracker) -> None:
    # A runs up the image, B down, and between frames 2 and 3 they trade places
    # exactly: matched on where each was last seen, the swap is the cheaper
    # answer. Matched on where each one's motion predicts, it is not.
    step = 0.5 * GATE * HEIGHT
    top = 400.0
    a_marker, b_marker = Point(x=2.0, y=0.0), Point(x=7.0, y=0.0)
    detections = []
    for frame in range(6):
        detections.append(seen(frame, 600.0, top - frame * step, marker=a_marker))
        detections.append(seen(frame, 600.0 + 0.2 * step, top - 5 * step + frame * step, marker=b_marker))
    result = stage.track(detections, times(6))
    assert len(result.tracks) == 2
    assert {tuple(markers(track)) for track in result.tracks} == {(a_marker,) * 6, (b_marker,) * 6}


def test_a_velocity_read_off_a_clipped_box_is_clamped_to_the_gate() -> None:
    # The box shrinks from 1.5 to 0.5 heights: its centre moves 0.9 gates in the
    # mean unit, but 1.8 gates in the small box's unit, which is what the
    # prediction is measured in. Clamped, the prediction is one gate ahead and
    # the player who stayed put is the nearer detection; unclamped, it overshoots
    # and the stranger off to the side becomes nearer.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    small = HEIGHT / 2.0
    unit = GATE * small  # one gate, in pixels, for the small box
    cx, cy = 500.0, 400.0
    stayed, stranger = Point(x=1.0, y=1.0), Point(x=9.0, y=9.0)
    detections = [
        seen(0, cx, cy + 0.9 * GATE * HEIGHT, height=1.5 * HEIGHT, marker=Point(x=0.0, y=0.0)),
        seen(1, cx, cy, height=small, marker=Point(x=0.0, y=0.0)),
        seen(2, cx, cy, height=small, marker=stayed),
        seen(2, cx + 0.86 * unit, cy - 0.4 * unit, height=small, marker=stranger),
    ]
    result = stage.track(detections, times(3))
    assert markers(result.track(1))[-1] == stayed


def test_a_track_is_not_starved_so_another_can_take_its_cheapest_detection() -> None:
    # A could take D1 (0.7 gates) or D2 (0.8); B can reach only D1 (0.9) and
    # D2 is 2.4 gates away. The cheapest single pair is A-D1, so a greedy
    # matcher takes it and leaves B nothing legal; the optimal assignment pays
    # 0.1 more on A to keep B. Every legal pair together must also cost less
    # than one forbidden pair.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    unit = GATE * HEIGHT
    a0, b0, d1, d2 = (Point(x=float(n), y=0.0) for n in range(4))
    detections = [
        seen(0, 500.0, 400.0, marker=a0),
        seen(0, 500.0 + 1.6 * unit, 400.0, marker=b0),
        seen(1, 500.0 + 0.7 * unit, 400.0, marker=d1),
        seen(1, 500.0 - 0.8 * unit, 400.0, marker=d2),
    ]
    result = stage.track(detections, times(2))
    assert {tuple(markers(track)) for track in result.tracks} == {(a0, d2), (b0, d1)}


def test_a_track_unseen_too_long_is_closed_and_a_return_is_a_new_identity(
    stage: PlayerTracker,
) -> None:
    # Gone for a second at the same spot. FR-5 does not re-identify across a
    # death: that needs appearance, which is FR-8's.
    gap = int(round(2 * SETTINGS[CONFIG_KEY_MAX_MISSING] / DT))
    frames = list(range(3)) + [2 + gap + k for k in range(1, 4)]
    result = stage.track([seen(f, 500.0, 400.0) for f in frames], times(frames[-1] + 1))
    assert [track.track_id for track in result.tracks] == [1, 2]
    assert result.closed_stale == 1
    assert any(
        "were closed" in note and "a reappearance after that is a new identity" in note
        for note in result.notes
    )


def test_a_stale_track_is_closed_before_it_can_adopt_a_stranger(stage: PlayerTracker) -> None:
    # After a second unseen the gate is several box heights wide. A stranger two
    # box heights away must not inherit the identity.
    gap = int(round(2 * SETTINGS[CONFIG_KEY_MAX_MISSING] / DT))
    early = [seen(f, 500.0, 400.0, marker=Point(x=1.0, y=1.0)) for f in range(3)]
    late = [
        seen(2 + gap + k, 500.0 + 2 * HEIGHT, 400.0, marker=Point(x=5.0, y=5.0))
        for k in range(1, 4)
    ]
    result = stage.track(early + late, times(2 + gap + 4))
    assert len(result.tracks) == 2
    assert set(markers(result.track(1))) == {Point(x=1.0, y=1.0)}


def test_a_track_unseen_for_exactly_the_limit_is_still_open() -> None:
    # Binary-exact times: the last sighting at 0.5 s, the next at 1.0 s.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    stamps = {0: 0.0, 1: 0.25, 2: 0.5, 3: 0.5 + SETTINGS[CONFIG_KEY_MAX_MISSING]}
    detections = [seen(f, 500.0, 400.0) for f in (0, 1, 2, 3)]
    result = stage.track(detections, stamps)
    assert len(result.tracks) == 1
    assert result.closed_stale == 0


def test_a_gap_is_never_filled(stage: PlayerTracker) -> None:
    frames = [0, 1, 2, 4, 5]
    result = stage.track([seen(f, 500.0, 400.0) for f in frames], times(6))
    assert len(result.tracks) == 1
    assert [o.frame_index for o in result.tracks[0].observations] == frames
    assert result.tracks_in_frame(3) == ()
    assert result.empty_frames == 1


def test_the_frames_come_from_the_timestamps_not_the_detections(stage: PlayerTracker) -> None:
    result = stage.track([seen(f, 500.0, 400.0) for f in range(3, 6)], times(10))
    assert result.frame_count == 10
    assert result.empty_frames == 7


def test_the_tracker_does_not_assign_teams_or_sides() -> None:
    # Teams are FR-8's. A track is an identity and its observations, nothing more.
    assert {field.name for field in fields(Track)} == {"track_id", "observations"}
    # The colour is carried so the match can be checked, not turned into a side.
    assert {field.name for field in fields(TrackedObservation)} == {
        "frame_index", "timestamp", "box", "court_position", "appearance",
    }
    result = make().track(
        [seen(f, 300.0, 400.0) for f in range(3)]
        + [seen(f, 900.0, 400.0, colour=FAR_JERSEY) for f in range(3)],
        times(3),
    )
    assert not any(
        hasattr(track, name) for track in result.tracks for name in ("team", "side")
    )


# --- Margins and confidence --------------------------------------------------


def test_a_lone_player_matches_with_a_full_margin(stage: PlayerTracker) -> None:
    result = stage.track([seen(f, 500.0, 400.0) for f in range(5)], times(5))
    assert result.worst_margin == 1.0
    assert result.median_margin == 1.0
    assert result.confidence == 1.0


# A binary-exact frame interval, so every frame's gate is identical and the
# margins the stranger causes tie exactly; the worst is then the first of them.
EXACT_DT = 1.0 / 32.0


def _one_close_pass(stage: PlayerTracker) -> TrackingResult:
    """A still player, and a stranger seen once, in frame 3, 0.4 gates away.

    The stranger stays a live (unconfirmed) track until it goes stale, so it is
    a rival in every frame until then, and the player is alone after it.
    """
    gate = SETTINGS[CONFIG_KEY_MAX_SPEED] * EXACT_DT
    detections = [seen(f, 500.0, 400.0, marker=Point(x=1.0, y=1.0)) for f in range(61)]
    detections.append(seen(3, 500.0 + 0.4 * gate * HEIGHT, 400.0, marker=Point(x=2.0, y=2.0)))
    return stage.track(detections, times(61, dt=EXACT_DT))


def test_the_margin_is_the_gap_to_the_nearest_rival_as_a_fraction_of_the_gate(
    stage: PlayerTracker,
) -> None:
    result = _one_close_pass(stage)
    assert result.worst_margin == pytest.approx(0.4, abs=1e-9)
    assert result.worst_margin_frame == 3


def test_confidence_is_the_worst_margin_not_the_average(stage: PlayerTracker) -> None:
    result = _one_close_pass(stage)
    assert result.median_margin == 1.0
    assert result.worst_margin < result.median_margin
    assert result.confidence == result.worst_margin


def test_the_close_pass_is_reported_with_its_frame(stage: PlayerTracker) -> None:
    result = _one_close_pass(stage)
    assert any(
        "worst match margin 0.40 in frame 3, median 1.00" in note for note in result.notes
    )
    assert any("1 tracks never reached 3 observations" in note for note in result.notes)
    assert result.track(1) is not None
    assert result.tracks[0].observations[0].court_position == Point(x=1.0, y=1.0)


# --- Counts and notes --------------------------------------------------------


def test_every_detection_is_accounted_for(stage: PlayerTracker) -> None:
    result = _one_close_pass(stage)
    kept = sum(len(track.observations) for track in result.tracks)
    assert kept + result.discarded_observations == result.detection_count
    assert result.detection_count == 62
    assert result.discarded_tracks == 1
    assert result.closed_stale == 1


def test_discarded_observations_count_observations_not_tracks(stage: PlayerTracker) -> None:
    # A still player throughout, and a stranger seen in two frames far away:
    # one track short of the three it needs, holding two observations.
    player = [seen(f, 300.0, 400.0) for f in range(6)]
    stranger = [seen(f, 1000.0, 400.0) for f in (2, 3)]
    result = stage.track(player + stranger, times(6))
    assert len(result.tracks) == 1
    assert result.discarded_tracks == 1
    assert result.discarded_observations == 2


def test_the_notes_summarise_tracks_and_empty_frames(stage: PlayerTracker) -> None:
    result = stage.track([seen(f, 500.0, 400.0) for f in range(4)], times(6))
    assert "1 tracks from 4 detections across 6 frames" in result.notes
    assert "2 frames held no detection at all" in result.notes


# --- The result's accessors ---------------------------------------------------


def _track(*points: tuple[int, float, float]) -> Track:
    return Track(
        track_id=1,
        observations=tuple(
            TrackedObservation(
                frame_index=frame,
                timestamp=frame * DT,
                box=Rect(x=0.0, y=0.0, width=1.0, height=1.0),
                court_position=Point(x=x, y=y),
                appearance=NEAR_JERSEY,
            )
            for frame, x, y in points
        ),
    )


def test_the_reference_position_is_a_per_axis_median() -> None:
    # The answer is no single observation: x comes from one, y from another.
    track = _track((0, 0.0, 10.0), (1, 1.0, 0.0), (2, 2.0, 5.0))
    assert track.reference_position() == Point(x=1.0, y=5.0)


def test_the_reference_position_absorbs_one_bad_frame() -> None:
    track = _track((0, 4.0, 3.0), (1, 4.1, 3.1), (2, 4.0, 9.0))
    assert track.reference_position() == Point(x=4.0, y=3.1)


def test_the_reference_window_includes_its_start_and_excludes_its_end() -> None:
    track = _track((0, 0.0, 0.0), (1, 1.0, 1.0), (2, 2.0, 2.0), (3, 3.0, 3.0))
    assert track.reference_position(1, 2) == Point(x=1.0, y=1.0)
    assert track.reference_position(start_frame=2) == Point(x=2.5, y=2.5)
    assert track.reference_position(end_frame=2) == Point(x=0.5, y=0.5)
    assert track.reference_position(10, 20) is None


def test_the_centre_is_the_box_centre_not_the_foot_point() -> None:
    observation = TrackedObservation(
        frame_index=0, timestamp=0.0,
        box=Rect(x=100.0, y=200.0, width=40.0, height=100.0),
        court_position=Point(x=0.0, y=0.0),
        appearance=NEAR_JERSEY,
    )
    assert observation.centre == Point(x=120.0, y=250.0)


def test_a_result_finds_tracks_by_id_and_by_frame() -> None:
    track = _track((0, 0.0, 0.0), (2, 1.0, 1.0))
    result = TrackingResult(tracks=(track,))
    assert result.track(1) is track
    assert result.track(2) is None
    assert result.tracks_in_frame(2) == (track,)
    assert result.tracks_in_frame(1) == ()
    assert (track.first_frame, track.last_frame) == (0, 2)
    assert track.court_positions() == (Point(x=0.0, y=0.0), Point(x=1.0, y=1.0))


def test_an_empty_result_reports_nothing() -> None:
    result = TrackingResult()
    assert result.tracks == ()
    assert result.confidence == 0.0
    assert result.worst_margin_frame is None


# --- The assignment solver ---------------------------------------------------


def test_the_solver_is_optimal_where_greedy_is_not() -> None:
    # Greedy takes 1 then is forced into 100; the optimum is 2 + 2.
    assert solve_assignment([[1.0, 2.0], [2.0, 100.0]]) == [(0, 1), (1, 0)]


def _brute_force(costs: list[list[float]]) -> float:
    rows, columns = len(costs), len(costs[0])
    if rows <= columns:
        return min(
            sum(costs[r][c] for r, c in enumerate(chosen))
            for chosen in itertools.permutations(range(columns), rows)
        )
    return min(
        sum(costs[r][c] for c, r in enumerate(chosen))
        for chosen in itertools.permutations(range(rows), columns)
    )


@pytest.mark.parametrize("shape", ((1, 1), (3, 3), (4, 4), (2, 5), (5, 2), (5, 5), (3, 6)))
def test_the_solver_matches_brute_force(shape: tuple[int, int]) -> None:
    generator = random.Random(sum(shape) * 7919 + shape[0])
    for _ in range(25):
        costs = [[generator.uniform(-5.0, 10.0) for _ in range(shape[1])] for _ in range(shape[0])]
        pairs = solve_assignment(costs)
        assert len(pairs) == min(shape)
        assert len({r for r, _ in pairs}) == len(pairs)
        assert len({c for _, c in pairs}) == len(pairs)
        assert pairs == sorted(pairs)
        assert sum(costs[r][c] for r, c in pairs) == pytest.approx(_brute_force(costs))


def test_with_more_rows_than_columns_every_column_is_assigned() -> None:
    pairs = solve_assignment([[5.0], [1.0], [3.0]])
    assert pairs == [(1, 0)]


@pytest.mark.parametrize("costs", ([], [[], []]))
def test_an_empty_grid_has_no_pairs(costs: list[list[float]]) -> None:
    assert solve_assignment(costs) == []


def test_a_ragged_grid_raises() -> None:
    with pytest.raises(ValueError, match="ragged: row 0 has 2 columns and row 1 has 1"):
        solve_assignment([[1.0, 2.0], [3.0]])


@pytest.mark.parametrize("value", (float("inf"), float("-inf"), float("nan")))
def test_an_infinite_cost_raises(value: float) -> None:
    with pytest.raises(ValueError, match="never an infinite one"):
        solve_assignment([[1.0, value]])


@pytest.mark.parametrize("value", ("1", None, True))
def test_a_cost_that_is_not_a_number_raises(value: object) -> None:
    with pytest.raises(ValueError, match="not a number"):
        solve_assignment([[1.0, value]])


# --- The CLI -------------------------------------------------------------------


def write_detections(path: Path, detections: list[Seen], stamps: dict[int, float]) -> Path:
    data = {
        "frames": [{"index": i, "timestamp": t} for i, t in stamps.items()],
        "detections": [
            {
                "frameIndex": d.frame_index,
                "box": {"x": d.box.x, "y": d.box.y, "width": d.box.width, "height": d.box.height},
                "courtPosition": {"x": d.court_position.x, "y": d.court_position.y},
                "appearance": list(d.appearance),
            }
            for d in detections
        ],
    }
    path.write_text(json.dumps(data))
    return path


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


def test_the_cli_tracks_and_prints_a_summary(tmp_path: Path, config_file: Path, capsys) -> None:
    path = write_detections(
        tmp_path / "d.json", [seen(f, 500.0, 400.0, marker=Point(x=4.444, y=2.0)) for f in range(4)], times(4)
    )
    assert main([str(path), "--config", str(config_file)]) == EXIT_TRACKED
    summary = json.loads(capsys.readouterr().out)
    assert summary["frameCount"] == 4
    assert summary["detectionCount"] == 4
    assert summary["tracks"] == [
        {
            "trackId": 1,
            "firstFrame": 0,
            "lastFrame": 3,
            "observations": 4,
            "referencePosition": {"x": 4.44, "y": 2.0},
        }
    ]
    assert summary["confidence"] == 1.0
    assert summary["notes"]


def test_the_cli_exits_two_when_nobody_is_tracked(tmp_path: Path, config_file: Path, capsys) -> None:
    path = write_detections(tmp_path / "d.json", [seen(0, 500.0, 400.0)], times(3))
    assert main([str(path), "--config", str(config_file)]) == EXIT_EMPTY
    assert json.loads(capsys.readouterr().out)["tracks"] == []


def test_the_cli_reads_the_shipped_config_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_detections(tmp_path / "d.json", [seen(f, 500.0, 400.0) for f in range(5)], times(5))
    monkeypatch.chdir(REPO_ROOT)
    assert main([str(path)]) == EXIT_TRACKED


def test_the_cli_fails_on_a_missing_file(tmp_path: Path, config_file: Path, capsys) -> None:
    assert main([str(tmp_path / "absent.json"), "--config", str(config_file)]) == EXIT_FAILED
    assert "could not be read" in capsys.readouterr().err


def test_the_cli_fails_on_a_file_that_is_not_json(tmp_path: Path, config_file: Path, capsys) -> None:
    path = tmp_path / "d.json"
    path.write_text("{not json")
    assert main([str(path), "--config", str(config_file)]) == EXIT_FAILED
    assert "is not JSON" in capsys.readouterr().err


def test_the_cli_fails_on_a_file_without_detections(tmp_path: Path, config_file: Path, capsys) -> None:
    path = tmp_path / "d.json"
    path.write_text(json.dumps({"frames": []}))
    assert main([str(path), "--config", str(config_file)]) == EXIT_FAILED
    assert "is not a detections file" in capsys.readouterr().err


def test_the_cli_fails_when_the_config_lacks_a_key(tmp_path: Path, capsys) -> None:
    partial = {k: v for k, v in SETTINGS.items() if k != CONFIG_KEY_MAX_MISSING}
    config = write_config(tmp_path / "partial.yaml", partial)
    path = write_detections(tmp_path / "d.json", [seen(0, 500.0, 400.0)], times(1))
    assert main([str(path), "--config", str(config)]) == EXIT_FAILED
    assert CONFIG_KEY_MAX_MISSING in capsys.readouterr().err


def test_the_cli_fails_on_a_wiring_fault(tmp_path: Path, config_file: Path, capsys) -> None:
    path = write_detections(tmp_path / "d.json", [seen(9, 500.0, 400.0)], times(2))
    assert main([str(path), "--config", str(config_file)]) == EXIT_FAILED
    assert "frame 9, which has no timestamp" in capsys.readouterr().err


def test_a_detections_file_reads_back_what_was_written(tmp_path: Path) -> None:
    written = [seen(0, 500.0, 400.0, marker=Point(x=1.5, y=2.5)), seen(1, 510.0, 400.0)]
    stamps = {0: 0.0, 1: 0.04}
    detections, read_stamps = read_detections(write_detections(tmp_path / "d.json", written, stamps))
    assert read_stamps == stamps
    assert detections == [
        FileDetection(
            frame_index=d.frame_index,
            box=d.box,
            court_position=d.court_position,
            appearance=d.appearance,
        )
        for d in written
    ]


def test_reading_a_malformed_detection_raises_this_module_s_error(tmp_path: Path) -> None:
    path = tmp_path / "d.json"
    path.write_text(json.dumps({"frames": [{"index": 0, "timestamp": 0.0}], "detections": [{"frameIndex": 0}]}))
    with pytest.raises(DetectionsFileError, match="missing or malformed 'box'"):
        read_detections(path)


def test_describe_reports_every_count(stage: PlayerTracker) -> None:
    result = _one_close_pass(stage)
    summary = describe(result)
    assert summary["discardedTracks"] == result.discarded_tracks
    assert summary["discardedObservations"] == result.discarded_observations
    assert summary["closedStale"] == result.closed_stale
    assert summary["emptyFrames"] == result.empty_frames
    assert summary["worstMargin"] == result.worst_margin
    assert summary["worstMarginFrame"] == 3
    assert summary["medianMargin"] == result.median_margin
    assert summary["notes"] == list(result.notes)
    assert summary["colourRefusals"] == result.colour_refusals


def test_the_cli_carries_the_colour_through_to_the_stage(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    # A still player, and at his spot in frame 3 a reading in the other jersey.
    # The file is the only place the CLI can get colour from, so a refusal in
    # the summary means the colour arrived.
    written = [seen(f, 500.0, 400.0) for f in range(3)] + [
        seen(3, 500.0, 400.0, colour=FAR_JERSEY)
    ]
    path = write_detections(tmp_path / "d.json", written, times(4))
    assert main([str(path), "--config", str(config_file)]) == EXIT_TRACKED
    assert json.loads(capsys.readouterr().out)["colourRefusals"] == 1


def test_a_detections_file_without_a_colour_is_not_a_detections_file(tmp_path: Path) -> None:
    path = write_detections(tmp_path / "d.json", [seen(0, 500.0, 400.0)], times(1))
    data = json.loads(path.read_text())
    del data["detections"][0]["appearance"]
    path.write_text(json.dumps(data))
    with pytest.raises(DetectionsFileError, match="missing or malformed 'appearance'"):
        read_detections(path)


def test_a_colour_read_from_a_file_is_a_tuple_of_floats(tmp_path: Path) -> None:
    path = write_detections(tmp_path / "d.json", [seen(0, 500.0, 400.0, colour=(38, 11))], times(1))
    detections, _ = read_detections(path)
    assert detections[0].appearance == (38.0, 11.0)
    assert all(isinstance(value, float) for value in detections[0].appearance)


# --- Colour refuses a match; it never prices one -----------------------------


def test_a_stranger_in_the_other_jersey_at_the_player_s_spot_does_not_take_his_identity(
    stage: PlayerTracker,
) -> None:
    # The net case: the player is lost in frame 4 and someone in the other
    # team's jersey is detected exactly where he stood. Motion alone matches
    # them; colour refuses it.
    # The player's track stays open (it is unseen for less than the limit), so
    # it refuses the stranger once in every frame the stranger is there.
    player, stranger = Point(x=1.0, y=1.0), Point(x=9.0, y=9.0)
    stranger_frames = range(4, 7)
    detections = [seen(f, 500.0, 400.0, marker=player) for f in range(4)] + [
        seen(f, 500.0, 400.0, marker=stranger, colour=FAR_JERSEY) for f in stranger_frames
    ]
    result = stage.track(detections, times(7))
    assert set(markers(result.track(1))) == {player}
    assert set(markers(result.track(2))) == {stranger}
    assert result.colour_refusals == len(stranger_frames)


@pytest.mark.parametrize("fraction, joined", ((0.9, True), (1.1, False)))
def test_a_colour_beyond_the_limit_starts_a_new_track(fraction: float, joined: bool) -> None:
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    colour = shifted(NEAR_JERSEY, db=fraction * MAX_COLOUR)
    result = stage.track(
        [seen(0, 500.0, 400.0), seen(1, 500.0, 400.0, colour=colour)], times(2)
    )
    assert len(result.tracks) == (1 if joined else 2)
    assert result.colour_refusals == (0 if joined else 1)


def test_a_colour_exactly_at_the_limit_is_still_legal() -> None:
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    colour = shifted(NEAR_JERSEY, db=MAX_COLOUR)
    result = stage.track(
        [seen(0, 500.0, 400.0), seen(1, 500.0, 400.0, colour=colour)], times(2)
    )
    assert len(result.tracks) == 1


def test_colour_is_compared_by_straight_line_distance() -> None:
    # A 3-4-5 step: 0.6 and 0.8 of the limit on each axis, exactly the limit
    # in a straight line. Summed per axis it would be 1.4 limits and refused;
    # a slightly longer diagonal is refused though neither axis reaches it.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    on_the_limit = shifted(NEAR_JERSEY, 0.6 * MAX_COLOUR, 0.8 * MAX_COLOUR)
    past_it = shifted(NEAR_JERSEY, 0.62 * MAX_COLOUR, 0.82 * MAX_COLOUR)
    accepted = stage.track(
        [seen(0, 500.0, 400.0), seen(1, 500.0, 400.0, colour=on_the_limit)], times(2)
    )
    refused = stage.track(
        [seen(0, 500.0, 400.0), seen(1, 500.0, 400.0, colour=past_it)], times(2)
    )
    assert len(accepted.tracks) == 1
    assert len(refused.tracks) == 2


def test_colour_works_in_any_number_of_components() -> None:
    # The Protocol promises a sequence compared by straight-line distance, not
    # specifically (a*, b*).
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    base = (50.0, 38.0, 11.0)
    far = (50.0, 38.0, 11.0 + 1.1 * MAX_COLOUR)
    result = stage.track(
        [seen(0, 500.0, 400.0, colour=base), seen(1, 500.0, 400.0, colour=far)], times(2)
    )
    assert len(result.tracks) == 2


def test_colour_gates_a_match_but_never_prices_it() -> None:
    # Two legal detections. The nearer by motion is the further by colour,
    # though still inside the limit. The cost is motion alone, so it wins.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    unit = GATE * HEIGHT
    by_motion, by_colour = Point(x=1.0, y=0.0), Point(x=2.0, y=0.0)
    detections = [
        seen(0, 500.0, 400.0),
        seen(1, 500.0 + 0.3 * unit, 400.0, marker=by_motion,
             colour=shifted(NEAR_JERSEY, db=0.9 * MAX_COLOUR)),
        seen(1, 500.0 - 0.6 * unit, 400.0, marker=by_colour, colour=NEAR_JERSEY),
    ]
    result = stage.track(detections, times(2))
    assert markers(result.track(1))[-1] == by_motion


def test_a_misread_colour_leaves_a_gap_rather_than_a_swap(stage: PlayerTracker) -> None:
    # One reading through an overlapping body comes out in the other jersey.
    # It is refused, so the track has a gap there, and it resumes after.
    player = Point(x=1.0, y=1.0)
    misread = Point(x=9.0, y=9.0)
    detections = [seen(f, 500.0, 400.0, marker=player) for f in (0, 1, 2, 4, 5)] + [
        seen(3, 500.0, 400.0, marker=misread, colour=FAR_JERSEY)
    ]
    result = stage.track(detections, times(6))
    assert len(result.tracks) == 1
    assert [o.frame_index for o in result.track(1).observations] == [0, 1, 2, 4, 5]
    assert result.discarded_observations == 1


def test_the_reference_colour_is_the_whole_track_not_the_last_reading() -> None:
    # Each reading drifts 0.6 limits from the one before, toward the other
    # team. Against the last reading every step is legal and the track walks
    # across. Against the median of the whole track the reference lags: 0.3
    # limits after two readings, so the third (0.9 away) is legal, then 0.6
    # after three, so the fourth (1.2 away) is refused.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    steps = [shifted(NEAR_JERSEY, db=k * 0.6 * MAX_COLOUR) for k in range(4)]
    detections = [seen(f, 500.0, 400.0, colour=colour) for f, colour in enumerate(steps)]
    result = stage.track(detections, times(4))
    assert [o.frame_index for o in result.track(1).observations] == [0, 1, 2]
    assert result.colour_refusals == 1


def test_the_reference_colour_is_a_median_so_one_odd_reading_does_not_move_it() -> None:
    # Three readings at the jersey and one accepted at 0.95 limits away. The
    # median stays at the jersey, so a reading 1.1 limits out is refused; the
    # mean has moved a quarter of the way and would accept it.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    colours = [NEAR_JERSEY] * 3 + [
        shifted(NEAR_JERSEY, db=0.95 * MAX_COLOUR),
        shifted(NEAR_JERSEY, db=1.1 * MAX_COLOUR),
    ]
    detections = [seen(f, 500.0, 400.0, colour=colour) for f, colour in enumerate(colours)]
    result = stage.track(detections, times(len(colours)))
    assert [o.frame_index for o in result.track(1).observations] == [0, 1, 2, 3]
    assert result.colour_refusals == 1


def test_the_reference_colour_is_a_median_per_axis() -> None:
    # Readings that drift on a* and b* in turn. The median of each axis is the
    # jersey itself, so a candidate 0.89 limits away on the diagonal is legal.
    # The mean of the readings sits 0.125 limits off on each axis, and from
    # there the same candidate is 1.07 limits away and would be refused.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    d = 0.5 * MAX_COLOUR
    colours = [
        NEAR_JERSEY,
        shifted(NEAR_JERSEY, da=d),
        shifted(NEAR_JERSEY, db=d),
        NEAR_JERSEY,
        shifted(NEAR_JERSEY, da=-0.63 * MAX_COLOUR, db=-0.63 * MAX_COLOUR),
    ]
    detections = [seen(f, 500.0, 400.0, colour=colour) for f, colour in enumerate(colours)]
    result = stage.track(detections, times(len(colours)))
    assert len(result.track(1).observations) == 5


def test_the_observation_keeps_the_colour_it_was_checked_against(stage: PlayerTracker) -> None:
    colours = [(38, 11), (39.5, 12.0), (37.0, 10.5)]
    detections = [seen(f, 500.0, 400.0, colour=c) for f, c in enumerate(colours)]
    result = stage.track(detections, times(3))
    assert [o.appearance for o in result.track(1).observations] == [
        (38.0, 11.0), (39.5, 12.0), (37.0, 10.5)
    ]
    assert all(
        isinstance(value, float)
        for o in result.track(1).observations
        for value in o.appearance
    )


def test_a_pair_out_of_motion_reach_is_not_counted_as_a_colour_refusal(
    stage: PlayerTracker,
) -> None:
    # Two players in different jerseys at opposite ends of the frame. Every
    # pairing between them is out of reach already, so colour refused nothing.
    detections = [
        detection
        for frame in range(5)
        for detection in (
            seen(frame, 200.0, 400.0),
            seen(frame, 1100.0, 400.0, colour=FAR_JERSEY),
        )
    ]
    result = stage.track(detections, times(5))
    assert len(result.tracks) == 2
    assert result.colour_refusals == 0
    assert not any("refused" in note for note in result.notes)


def _overlapping_jerseys(stage: PlayerTracker, far_colour: Sequence[float]) -> TrackingResult:
    """Two still players a tenth of a gate apart in the image, five frames."""
    unit = GATE * HEIGHT
    detections = [
        detection
        for frame in range(5)
        for detection in (
            seen(frame, 500.0, 400.0, marker=Point(x=1.0, y=1.0)),
            seen(frame, 500.0 + 0.1 * unit, 400.0, marker=Point(x=2.0, y=8.0), colour=far_colour),
        )
    ]
    return stage.track(detections, times(5))


def test_a_pair_refused_on_colour_is_no_rival_for_the_margin(stage: PlayerTracker) -> None:
    # In the same jersey the two are a tenth of a gate apart and the margin
    # says so. In different jerseys colour has already told them apart.
    same = _overlapping_jerseys(stage, NEAR_JERSEY)
    different = _overlapping_jerseys(stage, FAR_JERSEY)
    assert same.worst_margin < 0.5
    assert different.worst_margin == 1.0
    assert different.confidence == 1.0
    assert {tuple(markers(t)) for t in different.tracks} == {
        (Point(x=1.0, y=1.0),) * 5, (Point(x=2.0, y=8.0),) * 5,
    }


def test_every_refused_pair_is_counted_in_both_directions(stage: PlayerTracker) -> None:
    # From frame 1 each of the two tracks has the other's detection in reach
    # and refuses it: two refusals a frame for four frames.
    result = _overlapping_jerseys(stage, FAR_JERSEY)
    assert result.colour_refusals == 2 * 4


def test_the_refusals_are_reported_with_the_limit(stage: PlayerTracker) -> None:
    result = _overlapping_jerseys(stage, FAR_JERSEY)
    assert any(
        note.startswith(f"{result.colour_refusals} pairs within motion reach were refused")
        and f"more than {MAX_COLOUR:g} from the track's reference" in note
        for note in result.notes
    )
    assert describe(result)["colourRefusals"] == result.colour_refusals


def test_the_colour_gate_is_read_from_config() -> None:
    # The same scenario joins under a limit wide enough for both jerseys.
    wide = math.dist(NEAR_JERSEY, FAR_JERSEY) + 1.0
    result = _overlapping_jerseys(make(**{CONFIG_KEY_MAX_COLOUR: wide}), FAR_JERSEY)
    assert result.colour_refusals == 0


# --- The torso colour seam (appearance.py) ------------------------------------


@pytest.fixture(name="appearance")
def appearance_fixture():
    """Import the seam lazily: it must never be imported at the top of a test file."""
    import src.track.appearance as module

    return module


@pytest.fixture(name="opencv")
def opencv_fixture():
    """Request OpenCV and numpy here, never at module level."""
    cv2 = pytest.importorskip("cv2")
    numpy = pytest.importorskip("numpy")
    return cv2, numpy


def torso_settings(appearance) -> dict[str, object]:
    """The shipped torso crop: rows 0.2 to 0.5 of the box, the middle half of it."""
    return {
        appearance.CONFIG_KEY_TORSO_TOP: 0.2,
        appearance.CONFIG_KEY_TORSO_BOTTOM: 0.5,
        appearance.CONFIG_KEY_TORSO_WIDTH: 0.5,
    }


def torso(appearance, **overrides: object):
    return appearance.TorsoColour(StubConfig({**torso_settings(appearance), **overrides}))


def test_the_torso_colour_needs_no_opencv_to_be_built(appearance) -> None:
    # cv2 and numpy are imported inside measure, so construction works anywhere.
    colour = torso(appearance)
    assert colour.top_fraction == 0.2
    assert colour.bottom_fraction == 0.5
    assert colour.width_fraction == 0.5


@pytest.mark.parametrize("which", ("top", "bottom", "width"))
def test_an_unset_torso_fraction_fails_at_construction(appearance, which: str) -> None:
    key = getattr(appearance, f"CONFIG_KEY_TORSO_{which.upper()}")
    values = {k: v for k, v in torso_settings(appearance).items() if k != key}
    with pytest.raises(TrackError, match="not available") as error:
        appearance.TorsoColour(StubConfig(values))
    assert key in str(error.value)


@pytest.mark.parametrize("which", ("top", "bottom", "width"))
@pytest.mark.parametrize("value", ("0.3", None, True, [0.3]))
def test_a_torso_fraction_that_is_not_a_number_is_refused(
    appearance, which: str, value: object
) -> None:
    key = getattr(appearance, f"CONFIG_KEY_TORSO_{which.upper()}")
    with pytest.raises(TrackError, match="must be a number") as error:
        torso(appearance, **{key: value})
    assert key in str(error.value)


@pytest.mark.parametrize("which", ("top", "bottom", "width"))
@pytest.mark.parametrize("value", (0, 0.0, -0.1, 1.01, float("inf"), float("nan")))
def test_a_torso_fraction_outside_zero_to_one_is_refused(
    appearance, which: str, value: float
) -> None:
    key = getattr(appearance, f"CONFIG_KEY_TORSO_{which.upper()}")
    with pytest.raises(TrackError, match="must be above 0 and at most 1") as error:
        torso(appearance, **{key: value})
    assert key in str(error.value)


def test_a_torso_fraction_of_exactly_one_is_accepted(appearance) -> None:
    colour = torso(appearance, **{appearance.CONFIG_KEY_TORSO_WIDTH: 1, appearance.CONFIG_KEY_TORSO_BOTTOM: 1})
    assert colour.width_fraction == 1.0
    assert isinstance(colour.width_fraction, float)


@pytest.mark.parametrize("top, bottom", ((0.5, 0.5), (0.6, 0.4)))
def test_a_torso_whose_top_is_not_above_its_bottom_is_refused(
    appearance, top: float, bottom: float
) -> None:
    with pytest.raises(TrackError, match="the torso's top must lie above its bottom") as error:
        torso(
            appearance,
            **{appearance.CONFIG_KEY_TORSO_TOP: top, appearance.CONFIG_KEY_TORSO_BOTTOM: bottom},
        )
    assert appearance.CONFIG_KEY_TORSO_TOP in str(error.value)


def test_the_seam_raises_the_stage_s_own_error(appearance) -> None:
    # The CLI and the runner catch TrackError; a second error type would escape.
    assert appearance.TrackError is TrackError


def test_the_crop_is_a_band_of_rows_across_the_middle_of_the_box(appearance) -> None:
    # A 40 x 100 box at (100, 200): rows 20% to 50% down, the middle half wide.
    colour = torso(appearance)
    box = Rect(x=100.0, y=200.0, width=40.0, height=100.0)
    assert colour.crop(box) == (110, 220, 130, 250)


def test_a_fractional_crop_takes_every_pixel_it_touches_at_the_far_edges(appearance) -> None:
    # Half-open bounds: the right and bottom edges round up, the left and top
    # down, so a fractional box never loses a partly covered pixel.
    colour = torso(appearance)
    box = Rect(x=100.5, y=200.5, width=40.0, height=100.0)
    assert colour.crop(box) == (110, 220, 131, 251)


def test_a_full_width_crop_spans_the_whole_box(appearance) -> None:
    colour = torso(appearance, **{appearance.CONFIG_KEY_TORSO_WIDTH: 1.0})
    left, _, right, _ = colour.crop(Rect(x=100.0, y=200.0, width=40.0, height=100.0))
    assert (left, right) == (100, 140)


def _image(numpy, bgr: tuple[int, int, int], size: tuple[int, int] = (200, 300)):
    """Return a height x width BGR image filled with one colour."""
    image = numpy.zeros((size[0], size[1], 3), dtype=numpy.uint8)
    image[:, :] = bgr
    return image


BOX = Rect(x=100.0, y=40.0, width=40.0, height=100.0)


@pytest.mark.parametrize("level", (40, 128, 220))
def test_a_neutral_grey_of_any_lightness_reads_zero(appearance, opencv, level: int) -> None:
    # Lightness is left out on purpose: a shadow changes it, the jersey does not.
    _, numpy = opencv
    a, b = torso(appearance).measure(_image(numpy, (level, level, level)), BOX)
    assert (a, b) == (0.0, 0.0)


def test_red_reads_positive_a_and_yellow_reads_positive_b(appearance, opencv) -> None:
    _, numpy = opencv
    colour = torso(appearance)
    red = colour.measure(_image(numpy, (40, 40, 200)), BOX)  # BGR
    yellow = colour.measure(_image(numpy, (40, 200, 220)), BOX)
    assert red[0] > abs(red[1])
    assert yellow[1] > abs(yellow[0])
    assert math.dist(red, yellow) > MAX_COLOUR


def test_only_the_torso_crop_is_read(appearance, opencv) -> None:
    # Paint everything outside the crop blue: arms, legs, head and background.
    _, numpy = opencv
    colour = torso(appearance)
    plain = colour.measure(_image(numpy, (40, 40, 200)), BOX)
    image = _image(numpy, (220, 60, 20))
    left, top, right, bottom = colour.crop(BOX)
    image[top:bottom, left:right] = (40, 40, 200)
    assert colour.measure(image, BOX) == plain


def test_a_minority_of_other_pixels_does_not_move_the_reading(appearance, opencv) -> None:
    # A ball or a neighbour's arm across 40% of the crop: the median ignores
    # it, the mean would be dragged toward it.
    _, numpy = opencv
    colour = torso(appearance)
    plain = colour.measure(_image(numpy, (40, 40, 200)), BOX)
    image = _image(numpy, (40, 40, 200))
    left, top, right, bottom = colour.crop(BOX)
    image[top:bottom, left:left + int(0.4 * (right - left))] = (220, 60, 20)
    assert colour.measure(image, BOX) == plain


def test_a_crop_partly_outside_the_image_reads_the_part_inside(appearance, opencv) -> None:
    _, numpy = opencv
    colour = torso(appearance)
    image = _image(numpy, (40, 40, 200))
    edge = Rect(x=-20.0, y=-30.0, width=40.0, height=100.0)
    assert colour.measure(image, edge) == colour.measure(image, BOX)


def test_a_box_wholly_outside_the_image_is_a_wiring_fault(appearance, opencv) -> None:
    _, numpy = opencv
    image = _image(numpy, (40, 40, 200), size=(200, 300))
    outside = Rect(x=500.0, y=40.0, width=40.0, height=100.0)
    with pytest.raises(TrackError, match="holds no pixel of a 300x200 image; the detection is paired with the wrong frame"):
        torso(appearance).measure(image, outside)


def test_the_measured_colour_drives_the_tracker(appearance, opencv) -> None:
    # End to end within the component: a red and a yellow torso, measured by
    # the seam, are refused as the same player.
    _, numpy = opencv
    colour = torso(appearance)
    red = colour.measure(_image(numpy, (40, 40, 200)), BOX)
    yellow = colour.measure(_image(numpy, (40, 200, 220)), BOX)
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    result = stage.track(
        [seen(0, 500.0, 400.0, colour=red), seen(1, 500.0, 400.0, colour=yellow)], times(2)
    )
    assert len(result.tracks) == 2
    assert result.colour_refusals == 1
