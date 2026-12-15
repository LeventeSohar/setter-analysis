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

from src.courtmodel.model import CourtModel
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
    read_continuations,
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
        "frame_index", "timestamp", "box", "court_position", "appearance", "continuation",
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


def _record(d: Seen) -> dict[str, object]:
    """Return one detection or continuation in the file's camelCase shape."""
    return {
        "frameIndex": d.frame_index,
        "box": {"x": d.box.x, "y": d.box.y, "width": d.box.width, "height": d.box.height},
        "courtPosition": {"x": d.court_position.x, "y": d.court_position.y},
        "appearance": list(d.appearance),
    }


def write_detections(
    path: Path,
    detections: list[Seen],
    stamps: dict[int, float],
    continuations: Optional[list[Seen]] = None,
) -> Path:
    """Write a detections file; the ``continuations`` key only when some are given."""
    data: dict[str, object] = {
        "frames": [{"index": i, "timestamp": t} for i, t in stamps.items()],
        "detections": [_record(d) for d in detections],
    }
    if continuations is not None:
        data["continuations"] = [_record(c) for c in continuations]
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


# --- Confirmed tracks are matched before tentative ones ----------------------
#
# A tentative track is one that has not yet reached
# ``track.min_confirm_observations``. Confirmed tracks are offered a frame's
# detections first and tentative ones take what is left, so a track opened on a
# single refused reading cannot win the player back from the track following
# him. Within each tier the assignment is still optimal.

# A colour reading beyond the limit from the near jersey (refused by the track
# following the player) that is within the limit of a later reading which the
# track still accepts: the arm-raised frame at a server's take-off, in miniature.
REFUSED_READING = shifted(NEAR_JERSEY, db=1.2 * MAX_COLOUR)
RECOVERED_READING = shifted(NEAR_JERSEY, db=0.6 * MAX_COLOUR)


def _refused_take_off(stage: PlayerTracker) -> tuple[TrackingResult, list[Seen], Seen]:
    """A player rising half a gate a frame for three frames, then stopping.

    Frame 3's reading is refused on colour and opens a tentative track where he
    stopped; frame 4 finds him there again in a colour his own track accepts.
    Returns the result, his three confirming detections and frame 4's detection.
    """
    needed = SETTINGS[CONFIG_KEY_MIN_CONFIRM]
    step = 0.5 * GATE * HEIGHT
    rising = [
        seen(f, 500.0, 400.0 - f * step, marker=Point(x=1.0, y=float(f))) for f in range(needed)
    ]
    peak = 400.0 - (needed - 1) * step
    refused = seen(needed, 500.0, peak, marker=Point(x=9.0, y=9.0), colour=REFUSED_READING)
    back = seen(needed + 1, 500.0, peak, marker=Point(x=1.0, y=99.0), colour=RECOVERED_READING)

    # The premise, from outside the stage: the reading in frame 3 is refused by
    # his track and accepted by the track it opens, and frame 4's reading is
    # legal for both.
    assert math.dist(NEAR_JERSEY, REFUSED_READING) > MAX_COLOUR
    assert math.dist(NEAR_JERSEY, RECOVERED_READING) <= MAX_COLOUR
    assert math.dist(REFUSED_READING, RECOVERED_READING) <= MAX_COLOUR
    # His track predicts him two more steps up (constant velocity over the two
    # frames since he was last matched); the new track, seen once, is predicted
    # in place. So the new track is the cheaper pair by a whole gate.
    his_cost = 2 * step / HEIGHT
    new_cost = 0.0
    assert new_cost < his_cost <= 2 * GATE

    detections = rising + [refused, back]
    return stage.track(detections, times(needed + 2)), rising, back


def test_a_track_opened_on_a_refused_reading_does_not_win_the_player_back(
    stage: PlayerTracker,
) -> None:
    result, rising, back = _refused_take_off(stage)
    assert len(result.tracks) == 1
    his = result.track(1)
    assert markers(his) == [d.court_position for d in rising] + [back.court_position]
    assert [o.frame_index for o in his.observations] == [d.frame_index for d in rising] + [
        back.frame_index
    ]


def test_the_track_opened_on_a_refused_reading_is_left_with_that_reading_alone(
    stage: PlayerTracker,
) -> None:
    result, _, _ = _refused_take_off(stage)
    assert result.discarded_tracks == 1
    assert result.discarded_observations == 1
    assert result.colour_refusals == 1


@pytest.mark.parametrize(
    "offset, colour",
    ((1.6, NEAR_JERSEY), (0.5, FAR_JERSEY)),
    ids=("out-of-motion-reach", "refused-on-colour"),
)
def test_a_tentative_track_takes_a_detection_no_confirmed_track_can_legally_reach(
    stage: PlayerTracker, offset: float, colour: Sequence[float]
) -> None:
    # A is confirmed and still. A newcomer B appears at frame 3, opening a
    # tentative track. In frame 4 A is not detected, so A is free to take
    # anything, but B's box is out of A's reach or refused on A's colour; the
    # tentative track takes it, and B confirms at frame 5 as track 2.
    unit = GATE * HEIGHT
    a, b = Point(x=1.0, y=1.0), Point(x=8.0, y=8.0)
    a_frames, b_frames = (0, 1, 2, 3, 5), (3, 4, 5)
    detections = [seen(f, 500.0, 400.0, marker=a) for f in a_frames] + [
        seen(f, 500.0 + offset * unit, 400.0, marker=b, colour=colour) for f in b_frames
    ]
    result = stage.track(detections, times(6))
    assert [track.track_id for track in result.tracks] == [1, 2]
    assert [o.frame_index for o in result.track(1).observations] == list(a_frames)
    assert set(markers(result.track(1))) == {a}
    assert [o.frame_index for o in result.track(2).observations] == list(b_frames)
    assert set(markers(result.track(2))) == {b}
    assert result.discarded_tracks == 0


def _starving_geometry(before: int) -> tuple[list[Seen], tuple[Point, ...], int]:
    """``test_a_track_is_not_starved...``'s geometry, after ``before`` still frames.

    A could take D1 (0.7 gates from its spot) or D2 (0.8); B reaches only D1
    (0.9), D2 being 2.4 gates away. Greedy takes A-D1 and starves B. Returns the
    detections, the markers ``(a, b, d1, d2)`` and the frame count.
    """
    unit = GATE * HEIGHT
    a0, b0, d1, d2 = (Point(x=float(n), y=0.0) for n in range(4))
    detections = [
        detection
        for f in range(before)
        for detection in (
            seen(f, 500.0, 400.0, marker=a0),
            seen(f, 500.0 + 1.6 * unit, 400.0, marker=b0),
        )
    ] + [
        seen(before, 500.0 + 0.7 * unit, 400.0, marker=d1),
        seen(before, 500.0 - 0.8 * unit, 400.0, marker=d2),
    ]
    return detections, (a0, b0, d1, d2), before + 1


def test_confirmed_tracks_are_still_assigned_among_themselves_optimally(
    stage: PlayerTracker,
) -> None:
    # Both tracks are confirmed by the time the choice comes.
    needed = SETTINGS[CONFIG_KEY_MIN_CONFIRM]
    detections, (a0, b0, d1, d2), frames = _starving_geometry(needed)
    result = stage.track(detections, times(frames))
    assert {tuple(markers(track)) for track in result.tracks} == {
        (a0,) * needed + (d2,),
        (b0,) * needed + (d1,),
    }


def test_tentative_tracks_are_still_assigned_among_themselves_optimally() -> None:
    # Both tracks are one detection old when the choice comes, and two make a
    # track, so the choice itself confirms them.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 2})
    detections, (a0, b0, d1, d2), frames = _starving_geometry(1)
    result = stage.track(detections, times(frames))
    assert {tuple(markers(track)) for track in result.tracks} == {(a0, d2), (b0, d1)}
    assert result.discarded_tracks == 0


def test_tracks_confirming_in_the_same_frame_take_ids_in_the_order_they_were_opened(
    stage: PlayerTracker,
) -> None:
    # Three players opened in frame 0, listed out of left-to-right order, all
    # confirm in the same frame. Ids follow the order they were opened in, which
    # is the order their detections were given.
    needed = SETTINGS[CONFIG_KEY_MIN_CONFIRM]
    spots = (900.0, 300.0, 600.0)
    labels = tuple(Point(x=float(k), y=5.0) for k in range(len(spots)))
    detections = [
        seen(f, cx, 400.0, marker=label)
        for f in range(needed)
        for cx, label in zip(spots, labels)
    ]
    result = stage.track(detections, times(needed))
    assert [track.track_id for track in result.tracks] == [1, 2, 3]
    assert [markers(result.track(k + 1))[0] for k in range(len(spots))] == list(labels)


def test_a_tentative_track_confirming_beside_a_confirmed_one_takes_the_next_id(
    stage: PlayerTracker,
) -> None:
    # One player is confirmed and holds id 1 while two newcomers, opened
    # together later, confirm together: they take 2 and 3 in the order they
    # were opened, and the confirmed track keeps 1.
    needed = SETTINGS[CONFIG_KEY_MIN_CONFIRM]
    first = Point(x=0.0, y=0.0)
    later = (Point(x=7.0, y=0.0), Point(x=3.0, y=0.0))
    frames = needed + 2
    detections = [seen(f, 100.0, 400.0, marker=first) for f in range(frames)] + [
        seen(f, cx, 400.0, marker=label)
        for f in range(2, frames)
        for cx, label in zip((900.0, 500.0), later)
    ]
    result = stage.track(detections, times(frames))
    assert [track.track_id for track in result.tracks] == [1, 2, 3]
    assert set(markers(result.track(1))) == {first}
    assert set(markers(result.track(2))) == {later[0]}
    assert set(markers(result.track(3))) == {later[1]}


# --- Continuations extend a track; they never start one ----------------------
#
# A continuation is FR-2's box cut off by an occluding edge. It reaches the stage
# through the same ``DetectionLike`` Protocol as a detection, so ``cut`` builds
# one exactly as ``seen`` builds a detection; only the argument it is passed in
# makes it a continuation.
#
# Only a track whose last DETECTION stood behind the far baseline is offered one,
# so every track that should take a continuation below is detected at
# ``behind_far(label)``: a court position past the far baseline, with ``label``
# as its x so the markers still tell detections apart. The geometry comes from
# ``CourtModel``, never restated.

COURT = CourtModel()


def behind_far(label: float) -> Point:
    """Return a court position two metres behind the far baseline."""
    return Point(x=label, y=COURT.length + 2.0)


def cut(
    frame: int,
    cx: float,
    cy: float,
    height: float = HEIGHT,
    marker: Optional[Point] = None,
    colour: Sequence[float] = NEAR_JERSEY,
) -> Seen:
    """Return a continuation whose box is centred on ``(cx, cy)`` pixels."""
    return seen(frame, cx, cy, height=height, marker=marker, colour=colour)


def server(frame: int, cx: float = 500.0, cy: float = 400.0, **kwargs: object) -> Seen:
    """Return a detection standing behind the far baseline."""
    kwargs.setdefault("marker", behind_far(4.5))
    return seen(frame, cx, cy, **kwargs)


def flags(track: Track) -> list[bool]:
    """Return which of a track's observations were continuations, in order."""
    return [observation.continuation for observation in track.observations]


# A binary-exact frame interval, so ``track.max_missing_seconds`` is a whole
# number of frames and the frame a track closes in is exact.
LIMIT_FRAMES = int(SETTINGS[CONFIG_KEY_MAX_MISSING] / EXACT_DT)


def test_a_continuation_extends_a_track_its_frame_s_detections_left_unmatched(
    stage: PlayerTracker,
) -> None:
    # Two players; from frame 3 the one behind the far baseline is found only
    # cut off. The other is detected throughout, so these frames hold
    # detections and are not empty.
    a, b = Point(x=1.0, y=1.0), behind_far(8.0)
    detections = [seen(f, 300.0, 400.0, marker=a) for f in range(6)] + [
        seen(f, 900.0, 400.0, marker=b) for f in range(3)
    ]
    continuations = [cut(f, 900.0, 400.0, marker=b) for f in range(3, 6)]
    result = stage.track(detections, times(6), continuations)
    assert {tuple(markers(track)) for track in result.tracks} == {(a,) * 6, (b,) * 6}
    second = next(track for track in result.tracks if markers(track)[0] == b)
    assert flags(second) == [False] * 3 + [True] * 3
    assert result.continuations_used == len(continuations)
    assert result.empty_frames == 0


def test_continuations_are_shared_out_by_the_optimal_assignment_not_greedily() -> None:
    # The starvation geometry, with frame 1 holding only continuations. A could
    # take C1 (0.7 gates) or C2 (0.8); B reaches only C1 (0.9). Greedy gives A
    # C1 and B nothing; the optimal assignment extends both.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    unit = GATE * HEIGHT
    a0, b0 = behind_far(0.0), behind_far(1.0)
    c1, c2 = Point(x=2.0, y=0.0), Point(x=3.0, y=0.0)
    detections = [
        seen(0, 500.0, 400.0, marker=a0),
        seen(0, 500.0 + 1.6 * unit, 400.0, marker=b0),
    ]
    continuations = [
        cut(1, 500.0 + 0.7 * unit, 400.0, marker=c1),
        cut(1, 500.0 - 0.8 * unit, 400.0, marker=c2),
    ]
    result = stage.track(detections, times(2), continuations)
    assert {tuple(markers(track)) for track in result.tracks} == {(a0, c2), (b0, c1)}
    assert result.continuations_used == 2


def test_continuations_with_no_live_track_yield_nothing() -> None:
    # Seated spectators cut off by the board: every frame holds them, nobody was
    # ever detected, so no track leads to them. Even when one observation would
    # confirm a track, none starts.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    continuations = [
        cut(f, x, 300.0, marker=behind_far(x / 100.0)) for f in range(4) for x in (300.0, 700.0)
    ]
    result = stage.track([], times(4), continuations)
    assert result.tracks == ()
    assert result.discarded_tracks == 0
    assert result.discarded_observations == 0
    assert result.continuations_used == 0


def test_a_continuation_far_from_every_track_is_dropped_and_starts_nothing() -> None:
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    player = behind_far(1.0)
    detections = [seen(f, 300.0, 400.0, marker=player) for f in (0, 2)]
    far_away = cut(1, 300.0 + 10 * GATE * HEIGHT, 400.0, marker=Point(x=9.0, y=9.0))
    result = stage.track(detections, times(3), [far_away])
    assert len(result.tracks) == 1
    assert markers(result.tracks[0]) == [player, player]
    assert result.continuations_used == 0
    assert result.discarded_tracks == 0


def test_a_continuation_left_over_is_dropped_not_made_a_track() -> None:
    # One unmatched track, two continuations both in reach: one is taken.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    unit = GATE * HEIGHT
    nearer, further = Point(x=2.0, y=0.0), Point(x=3.0, y=0.0)
    result = stage.track(
        [server(0)],
        times(2),
        [cut(1, 500.0 + 0.2 * unit, 400.0, marker=nearer),
         cut(1, 500.0 - 0.6 * unit, 400.0, marker=further)],
    )
    assert len(result.tracks) == 1
    assert markers(result.tracks[0])[-1] == nearer
    assert result.continuations_used == 1
    assert result.discarded_tracks == 0


def test_a_continuation_is_not_offered_to_a_track_a_detection_matched_in_that_frame(
    stage: PlayerTracker,
) -> None:
    # In frame 3 the server is both detected and found cut off, at the same
    # spot. The detection takes the frame; the track holds one observation there.
    player, edge = behind_far(1.0), Point(x=1.0, y=9.0)
    detections = [seen(f, 500.0, 400.0, marker=player) for f in range(5)]
    result = stage.track(detections, times(5), [cut(3, 500.0, 400.0, marker=edge)])
    assert len(result.tracks) == 1
    assert [o.frame_index for o in result.tracks[0].observations] == [0, 1, 2, 3, 4]
    assert set(markers(result.tracks[0])) == {player}
    assert result.continuations_used == 0


def test_a_continuation_is_not_offered_to_a_track_opened_in_that_frame() -> None:
    # A detection opens a track in frame 0 and a continuation lies exactly on
    # it. A new track is never offered one.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    player = behind_far(1.0)
    result = stage.track(
        [seen(0, 500.0, 400.0, marker=player)],
        times(1),
        [cut(0, 500.0, 400.0, marker=Point(x=1.0, y=9.0))],
    )
    assert len(result.tracks) == 1
    assert markers(result.tracks[0]) == [player]
    assert result.continuations_used == 0


def test_detections_are_matched_before_continuations_are_offered(stage: PlayerTracker) -> None:
    # In frame 3 a continuation sits exactly where the track predicts and the
    # detection 0.3 gates off. The detection still takes the track.
    unit = GATE * HEIGHT
    player, edge = behind_far(1.0), Point(x=1.0, y=9.0)
    detections = [seen(f, 500.0, 400.0, marker=player) for f in range(3)] + [
        seen(3, 500.0 + 0.3 * unit, 400.0, marker=player)
    ]
    result = stage.track(detections, times(4), [cut(3, 500.0, 400.0, marker=edge)])
    assert len(result.tracks) == 1
    assert markers(result.tracks[0]) == [player] * 4
    assert flags(result.tracks[0]) == [False] * 4


def test_continuation_observations_are_flagged_and_detections_are_not(
    stage: PlayerTracker,
) -> None:
    edge = Point(x=4.0, y=COURT.length + 0.5)
    detections = [server(f) for f in (0, 1, 2, 4)]
    continuation = cut(3, 500.0, 400.0, height=0.8 * HEIGHT, marker=edge,
                       colour=shifted(NEAR_JERSEY, db=0.5 * MAX_COLOUR))
    result = stage.track(detections, times(5), [continuation])
    track = result.tracks[0]
    assert flags(track) == [False, False, False, True, False]
    # The continuation's own values are kept: its court position is the edge.
    taken = track.observations[3]
    assert taken.box == continuation.box
    assert taken.court_position == edge
    assert taken.appearance == continuation.appearance


def test_an_observation_built_without_the_flag_is_not_a_continuation() -> None:
    observation = TrackedObservation(
        frame_index=0, timestamp=0.0,
        box=Rect(x=0.0, y=0.0, width=1.0, height=1.0),
        court_position=Point(x=0.0, y=0.0),
        appearance=NEAR_JERSEY,
    )
    assert observation.continuation is False


def test_one_detection_and_continuations_do_not_confirm_a_track(stage: PlayerTracker) -> None:
    # Enough continuations in reach to reach the confirmation count, but a
    # tentative track is offered none, so it keeps its one detection and is
    # discarded with it.
    needed = SETTINGS[CONFIG_KEY_MIN_CONFIRM]
    continuations = [cut(f, 500.0, 400.0) for f in range(1, needed + 2)]
    result = stage.track([server(0)], times(needed + 2), continuations)
    assert result.tracks == ()
    assert result.discarded_tracks == 1
    assert result.discarded_observations == 1
    assert result.continuations_used == 0


def test_a_track_is_confirmed_by_its_detections_only(stage: PlayerTracker) -> None:
    # Detection, two continuations in reach, detection: the track is still
    # tentative in frames 1 and 2, so it takes neither, and with two
    # detections against the three needed it is discarded. A third detection
    # confirms it, still without the continuations it was never offered.
    needed = SETTINGS[CONFIG_KEY_MIN_CONFIRM]
    continuations = [cut(f, 500.0, 400.0) for f in (1, 2)]
    short = stage.track([server(f) for f in (0, 3)], times(4), continuations)
    assert short.continuations_used == 0
    assert short.tracks == ()
    assert short.discarded_tracks == 1
    enough = stage.track([server(f) for f in (0, 3, 4)], times(5), continuations)
    assert len(enough.tracks) == 1
    assert flags(enough.tracks[0]) == [False] * needed


def _shifted_continuations(stage: PlayerTracker, last: Sequence[float]) -> TrackingResult:
    """Three detections in the jersey, six continuations 0.9 limits off it,
    then a detection in colour ``last``. Each continuation is inside the gate;
    if they entered the reference its median would move 0.9 limits."""
    drifted = shifted(NEAR_JERSEY, db=0.9 * MAX_COLOUR)
    detections = [server(f) for f in range(3)] + [server(9, colour=last)]
    continuations = [cut(f, 500.0, 400.0, colour=drifted) for f in range(3, 9)]
    return stage.track(detections, times(10), continuations)


def test_a_continuation_s_colour_does_not_walk_the_reference(stage: PlayerTracker) -> None:
    # 1.1 limits from the detections' median, 0.2 from where the continuations
    # would have taken the reference: refused.
    result = _shifted_continuations(stage, shifted(NEAR_JERSEY, db=1.1 * MAX_COLOUR))
    assert result.continuations_used == 6
    assert [o.frame_index for o in result.track(1).observations] == list(range(9))
    assert result.colour_refusals == 1


def test_a_detection_near_the_detections_colour_is_still_accepted_after_continuations(
    stage: PlayerTracker,
) -> None:
    # 0.3 limits from the detections' median on the other side, 1.2 from where
    # the continuations would have taken the reference: accepted.
    result = _shifted_continuations(stage, shifted(NEAR_JERSEY, db=-0.3 * MAX_COLOUR))
    assert result.continuations_used == 6
    assert [o.frame_index for o in result.track(1).observations] == list(range(10))
    assert result.colour_refusals == 0


def test_continuations_do_not_keep_a_track_alive_past_its_last_detection(
    stage: PlayerTracker,
) -> None:
    # Detected in frames 0-2, then found cut off in every frame after. The track
    # takes continuations up to exactly max_missing after frame 2 and is closed
    # in the next frame; a later detection at the same spot is a new identity.
    last_detection = 2
    end = last_detection + 3 * LIMIT_FRAMES
    detections = [server(f) for f in range(last_detection + 1)] + [
        server(f) for f in range(end, end + 3)
    ]
    continuations = [cut(f, 500.0, 400.0) for f in range(last_detection + 1, end)]
    result = stage.track(detections, times(end + 3, dt=EXACT_DT), continuations)
    first = result.track(1)
    assert first.last_frame == last_detection + LIMIT_FRAMES
    assert flags(first)[last_detection + 1:] == [True] * LIMIT_FRAMES
    assert result.continuations_used == LIMIT_FRAMES
    assert result.closed_stale == 1
    assert [track.track_id for track in result.tracks] == [1, 2]
    assert result.track(2).first_frame == end


def test_a_detection_only_track_closes_as_it_did_before_continuations() -> None:
    # Seen at frame 0 and next at exactly max_missing later: still open. One
    # frame later than that: closed, and the return is a new identity.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    stamps = times(LIMIT_FRAMES + 2, dt=EXACT_DT)
    on_time = stage.track([server(0), server(LIMIT_FRAMES)], stamps)
    late = stage.track([server(0), server(LIMIT_FRAMES + 1)], stamps)
    assert len(on_time.tracks) == 1
    assert on_time.closed_stale == 0
    assert len(late.tracks) == 2
    assert late.closed_stale == 1


@pytest.mark.parametrize(
    "where",
    (
        Point(x=4.5, y=COURT.length / 4.0),  # on the court
        Point(x=4.5, y=COURT.length),  # on the far baseline: on it is not behind it
        Point(x=4.5, y=-2.0),  # behind the near baseline
    ),
    ids=("on-court", "on-the-far-baseline", "behind-the-near-baseline"),
)
def test_a_track_last_detected_anywhere_but_behind_the_far_baseline_is_offered_none(
    where: Point,
) -> None:
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    result = stage.track(
        [seen(0, 500.0, 400.0, marker=where)], times(2), [cut(1, 500.0, 400.0)]
    )
    assert len(result.tracks) == 1
    assert len(result.tracks[0].observations) == 1
    assert result.continuations_used == 0


def test_a_track_last_detected_behind_the_far_baseline_is_offered_one() -> None:
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    result = stage.track([server(0)], times(2), [cut(1, 500.0, 400.0)])
    assert flags(result.tracks[0]) == [False, True]
    assert result.continuations_used == 1


def test_the_baseline_is_judged_on_the_last_detection_not_the_last_observation() -> None:
    # Detected behind the far baseline, then carried by a continuation whose
    # court position lies on the court: still offered the next one.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    on_court = Point(x=4.5, y=COURT.length / 4.0)
    result = stage.track(
        [server(0)], times(3), [cut(f, 500.0, 400.0, marker=on_court) for f in (1, 2)]
    )
    assert flags(result.tracks[0]) == [False, True, True]
    assert result.continuations_used == 2


def test_a_track_that_walked_onto_the_court_is_offered_none(stage: PlayerTracker) -> None:
    # Detected behind the far baseline, then detected on the court: it is the
    # LAST detection that counts, not any earlier one.
    on_court = Point(x=4.5, y=COURT.length - 1.0)
    detections = [server(f) for f in range(3)] + [seen(3, 500.0, 400.0, marker=on_court)]
    result = stage.track(detections, times(5), [cut(4, 500.0, 400.0)])
    assert result.tracks[0].last_frame == 3
    assert result.continuations_used == 0


def test_the_far_baseline_comes_from_the_court_the_stage_was_given() -> None:
    # Two metres behind the standard far baseline is inside a court three
    # metres longer, so on that court the track is offered nothing.
    config = StubConfig({**SETTINGS, CONFIG_KEY_MIN_CONFIRM: 1})
    longer = CourtModel(half_length=COURT.half_length + 1.5)
    standard = PlayerTracker(config).track([server(0)], times(2), [cut(1, 500.0, 400.0)])
    given = PlayerTracker(config, court=longer).track(
        [server(0)], times(2), [cut(1, 500.0, 400.0)]
    )
    assert standard.continuations_used == 1
    assert given.continuations_used == 0


def test_on_court_tracks_are_unchanged_by_continuations(stage: PlayerTracker) -> None:
    # Six near-court players with gaps, and a seated spectator's cut-off box
    # within reach of each in every frame: the tracks are exactly those of the
    # same detections without continuations. The rally_0011 failure was the
    # opposite: on-court tracks latched onto spectators.
    detections = [
        seen(f, 200.0 + 150.0 * k, 400.0, marker=Point(x=float(k), y=3.0))
        for k in range(6)
        for f in range(12)
        if (f + k) % 4
    ]
    continuations = [
        cut(f, 200.0 + 150.0 * k, 400.0, marker=behind_far(float(k)))
        for k in range(6)
        for f in range(12)
    ]
    without = stage.track(detections, times(12))
    with_them = stage.track(detections, times(12), continuations)
    assert with_them.tracks == without.tracks
    assert with_them.continuations_used == 0


@pytest.mark.parametrize("fraction, taken", ((0.9, True), (1.1, False)))
def test_a_continuation_beyond_motion_reach_is_not_taken(fraction: float, taken: bool) -> None:
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    step = fraction * GATE * HEIGHT
    result = stage.track([server(0)], times(2), [cut(1, 500.0 + step, 400.0)])
    assert len(result.tracks) == 1
    assert len(result.tracks[0].observations) == (2 if taken else 1)
    assert result.continuations_used == (1 if taken else 0)


@pytest.mark.parametrize("fraction, taken", ((0.9, True), (1.1, False)))
def test_a_continuation_beyond_the_colour_gate_is_not_taken(fraction: float, taken: bool) -> None:
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    colour = shifted(NEAR_JERSEY, db=fraction * MAX_COLOUR)
    result = stage.track([server(0)], times(2), [cut(1, 500.0, 400.0, colour=colour)])
    assert len(result.tracks) == 1
    assert len(result.tracks[0].observations) == (2 if taken else 1)
    assert result.continuations_used == (1 if taken else 0)


def test_the_continuations_note_counts_those_taken_of_those_given(stage: PlayerTracker) -> None:
    # Two continuations carry the server; a third, far off, is dropped.
    detections = [server(f) for f in (0, 1, 2, 5)]
    continuations = [cut(f, 500.0, 400.0) for f in (3, 4)] + [
        cut(3, 500.0 + 10 * GATE * HEIGHT, 400.0)
    ]
    result = stage.track(detections, times(6), continuations)
    assert result.continuations_used == 2
    assert (
        f"{result.continuations_used} of {len(continuations)} continuations "
        f"extended a track a detection had started; the rest were dropped, as a "
        f"continuation never starts one"
    ) in result.notes


def test_the_note_reports_continuations_given_even_when_none_was_taken(
    stage: PlayerTracker,
) -> None:
    # A player on the court is never offered one, so all of them are dropped;
    # the note still says how many were given.
    detections = [seen(f, 500.0, 400.0) for f in (0, 1, 2, 4)]
    continuations = [cut(3, 500.0, 400.0), cut(3, 900.0, 400.0)]
    result = stage.track(detections, times(5), continuations)
    assert result.continuations_used == 0
    assert (
        f"0 of {len(continuations)} continuations extended a track a detection "
        f"had started; the rest were dropped, as a continuation never starts one"
    ) in result.notes


# Whether the frame the continuations arrive in also holds a detection, of a
# player elsewhere on the court: the stage takes a different path for each.
WITH_A_DETECTION_ELSEWHERE = pytest.mark.parametrize(
    "elsewhere", (False, True), ids=("empty-frame", "frame-with-a-detection")
)


def _elsewhere(frames: Sequence[int]) -> list[Seen]:
    """A still player on the court, far out of reach of the server."""
    return [seen(f, 1100.0, 400.0, marker=Point(x=8.0, y=3.0)) for f in frames]


@WITH_A_DETECTION_ELSEWHERE
def test_a_continuation_won_in_a_close_tie_lowers_the_worst_margin(elsewhere: bool) -> None:
    # A still server, alone for frames 0-3 (full margins), then only cut off in
    # frame 4 with two continuations in reach: one 0.2 gates from where he
    # stood, a rival 0.6 gates the other way. The win is by 0.4 of a gate, and
    # that close a call caps the confidence like any other match.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    unit = SETTINGS[CONFIG_KEY_MAX_SPEED] * EXACT_DT * HEIGHT
    detections = [server(f) for f in range(4)] + (_elsewhere(range(5)) if elsewhere else [])
    continuations = [cut(4, 500.0 + 0.2 * unit, 400.0), cut(4, 500.0 - 0.6 * unit, 400.0)]
    result = stage.track(detections, times(5, dt=EXACT_DT), continuations)
    assert result.continuations_used == 1
    assert result.worst_margin == pytest.approx(0.4, abs=1e-9)
    assert result.worst_margin_frame == 4
    assert result.confidence == result.worst_margin
    assert result.median_margin == 1.0


@WITH_A_DETECTION_ELSEWHERE
def test_a_continuation_refused_on_colour_counts_as_a_colour_refusal(elsewhere: bool) -> None:
    # In reach of the server, in the other team's jersey.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    detections = [server(0)] + (_elsewhere(range(2)) if elsewhere else [])
    result = stage.track(
        detections, times(2), [cut(1, 500.0, 400.0, colour=FAR_JERSEY)]
    )
    assert result.continuations_used == 0
    assert result.colour_refusals == 1
    assert any(
        note.startswith("1 pairs within motion reach were refused") for note in result.notes
    )


def test_no_continuations_given_means_no_continuations_note(stage: PlayerTracker) -> None:
    result = stage.track([server(f) for f in range(4)], times(4))
    assert result.continuations_used == 0
    assert not any("continuation" in note for note in result.notes)


def test_every_observation_kept_or_discarded_is_a_detection_or_a_continuation_taken(
    stage: PlayerTracker,
) -> None:
    # A kept server carried by a continuation, and a stranger behind the far
    # baseline detected once, who never confirms and so is offered the
    # continuation in his reach but cannot take it: that one is dropped.
    player = [server(f, 300.0) for f in (0, 1, 2, 4)]
    stranger = [server(1, 1000.0)]
    continuations = [cut(3, 300.0, 400.0), cut(2, 1000.0, 400.0)]
    result = stage.track(player + stranger, times(5), continuations)
    kept = sum(len(track.observations) for track in result.tracks)
    assert result.continuations_used == 1
    assert result.discarded_observations == len(stranger)
    assert kept + result.discarded_observations == (
        result.detection_count + result.continuations_used
    )
    assert result.detection_count == len(player) + len(stranger)


def test_a_continuation_in_a_frame_with_no_timestamp_raises(stage: PlayerTracker) -> None:
    with pytest.raises(TrackError, match="frame 7, which has no timestamp"):
        stage.track([seen(0, 500.0, 400.0)], times(3), [cut(7, 500.0, 400.0)])


def test_a_continuation_with_no_height_raises(stage: PlayerTracker) -> None:
    flat = Seen(
        frame_index=1,
        box=Rect(x=0.0, y=0.0, width=10.0, height=0.0),
        court_position=Point(x=0.0, y=0.0),
    )
    with pytest.raises(TrackError, match="frame 1 has box height 0.0; distances are measured in box heights"):
        stage.track([seen(0, 500.0, 400.0)], times(2), [flat])


def test_a_continuation_with_a_colour_of_another_length_raises(stage: PlayerTracker) -> None:
    with pytest.raises(
        TrackError, match="frame 1 has a colour of 3 components where the first had 2"
    ):
        stage.track(
            [seen(0, 500.0, 400.0)], times(2), [cut(1, 500.0, 400.0, colour=(50.0, 38.0, 11.0))]
        )


def test_a_continuation_with_no_colour_raises(stage: PlayerTracker) -> None:
    with pytest.raises(TrackError, match="frame 1 has no colour"):
        stage.track([seen(0, 500.0, 400.0)], times(2), [cut(1, 500.0, 400.0, colour=())])


def test_reading_continuations_returns_what_was_written(tmp_path: Path) -> None:
    written = [cut(2, 500.0, 120.0, marker=Point(x=4.5, y=20.0), colour=(12, 30))]
    path = write_detections(tmp_path / "d.json", [seen(0, 500.0, 400.0)], times(3), written)
    assert read_continuations(path) == [
        FileDetection(
            frame_index=2,
            box=written[0].box,
            court_position=Point(x=4.5, y=20.0),
            appearance=(12.0, 30.0),
        )
    ]


def test_a_file_without_continuations_reads_as_having_none(tmp_path: Path) -> None:
    path = write_detections(tmp_path / "d.json", [seen(0, 500.0, 400.0)], times(1))
    assert "continuations" not in json.loads(path.read_text())
    assert read_continuations(path) == []


def test_a_malformed_continuation_names_the_file(tmp_path: Path) -> None:
    path = write_detections(tmp_path / "d.json", [seen(0, 500.0, 400.0)], times(1))
    data = json.loads(path.read_text())
    data["continuations"] = [{"frameIndex": 0}]
    path.write_text(json.dumps(data))
    with pytest.raises(DetectionsFileError, match="holds a malformed continuation") as error:
        read_continuations(path)
    assert str(path) in str(error.value)
    assert "'box'" in str(error.value)


def test_reading_continuations_from_a_missing_file_raises_this_module_s_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(DetectionsFileError, match="could not be read"):
        read_continuations(tmp_path / "absent.json")


def test_the_cli_passes_the_continuations_to_the_stage(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    # A server detected in frames 0-2 and 5, found only cut off in 3-4.
    path = write_detections(
        tmp_path / "d.json",
        [server(f) for f in (0, 1, 2, 5)],
        times(6),
        [cut(f, 500.0, 400.0) for f in (3, 4)],
    )
    assert main([str(path), "--config", str(config_file)]) == EXIT_TRACKED
    summary = json.loads(capsys.readouterr().out)
    assert summary["continuationsUsed"] == 2
    assert summary["tracks"][0]["observations"] == 6


def test_the_cli_fails_on_a_malformed_continuation(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    path = write_detections(tmp_path / "d.json", [seen(0, 500.0, 400.0)], times(1))
    data = json.loads(path.read_text())
    data["continuations"] = [{"frameIndex": 0, "box": "not a box"}]
    path.write_text(json.dumps(data))
    assert main([str(path), "--config", str(config_file)]) == EXIT_FAILED
    assert "holds a malformed continuation" in capsys.readouterr().err


def test_describe_reports_the_continuations_used(stage: PlayerTracker) -> None:
    detections = [server(f) for f in (0, 1, 2, 4)]
    result = stage.track(detections, times(5), [cut(3, 500.0, 400.0)])
    assert result.continuations_used == 1
    assert describe(result)["continuationsUsed"] == result.continuations_used


# --- Only a confirmed track takes a continuation ------------------------------
#
# A tentative track is not yet a person: on rally_0011 the server's arm-raised
# frame, refused on colour, opened one that sat nearer his continuations, took
# them all and was discarded with them.


@WITH_A_DETECTION_ELSEWHERE
def test_a_tentative_track_nearer_a_continuation_does_not_take_it_from_a_confirmed_one(
    elsewhere: bool,
) -> None:
    # A is confirmed behind the far baseline by frame 2. In frame 2 a second
    # box opens tentative track B, 1.6 gates away so out of A's reach. In
    # frame 3 only a continuation is found, 0.9 gates from A and 0.7 from B:
    # B is the cheaper pair and still does not take it; A does.
    stage = make()
    needed = SETTINGS[CONFIG_KEY_MIN_CONFIRM]
    unit = GATE * HEIGHT
    a = [server(f) for f in range(needed)]
    b = [server(needed - 1, 500.0 + 1.6 * unit, marker=behind_far(8.0))]
    frames = needed + 1
    detections = a + b + (_elsewhere(range(frames)) if elsewhere else [])
    continuations = [cut(needed, 500.0 + 0.9 * unit, 400.0)]
    result = stage.track(detections, times(frames), continuations)
    first = next(track for track in result.tracks if track.observations[0].box == a[0].box)
    assert flags(first) == [False] * needed + [True]
    assert result.continuations_used == 1
    assert result.discarded_tracks == 1
    assert result.discarded_observations == len(b)


def test_a_track_is_offered_continuations_from_the_frame_it_is_confirmed() -> None:
    # Two detections confirm. Detection, continuation, detection, continuation:
    # the first continuation comes while the track is tentative and is
    # dropped, the second after it is confirmed and is taken.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 2})
    continuations = [cut(f, 500.0, 400.0) for f in (1, 3)]
    result = stage.track([server(f) for f in (0, 2)], times(4), continuations)
    assert len(result.tracks) == 1
    assert [o.frame_index for o in result.tracks[0].observations] == [0, 2, 3]
    assert flags(result.tracks[0]) == [False, False, True]
    assert result.continuations_used == 1


# --- A server is also matched against the far half's colour -------------------
#
# The server's torso band reads differently standing and airborne. Here his
# standing colour lies 0.9 limits to one side of the far players' jersey and his
# airborne colour 0.9 limits to the other, so the two are 1.8 limits apart:
# beyond his own reference, within the far half's colour. The far players stand
# in the middle of the far half, out of motion reach of the server in pixels,
# so they never compete for his boxes.

FAR_HALF = Point(x=4.5, y=COURT.net_y + COURT.half_length / 2.0)
STANDING = shifted(FAR_JERSEY, db=-0.9 * MAX_COLOUR)
AIRBORNE = shifted(FAR_JERSEY, db=0.9 * MAX_COLOUR)


def far_players(
    frames: Sequence[int],
    colours: Sequence[Sequence[float]] = (FAR_JERSEY,) * 3,
    marker: Point = FAR_HALF,
) -> list[Seen]:
    """Players standing still at ``marker``, one per colour, far out of the
    server's reach in pixels."""
    return [
        seen(f, 900.0 + 150.0 * k, 100.0, marker=marker, colour=colour)
        for f in frames
        for k, colour in enumerate(colours)
    ]


def _serve(
    where: Point,
    others: Sequence[Seen] = (),
    continuations: Sequence[Seen] = (),
    stage: Optional[PlayerTracker] = None,
) -> tuple[TrackingResult, Track]:
    """A player detected standing at ``where`` in frame 0 and airborne behind
    the far baseline in frame 1, at the same pixels. Returns the result and
    the track that began with the standing box."""
    # The premise: his own reference refuses his airborne box, the far
    # players' jersey accepts it, and they stand in the far half.
    assert math.dist(STANDING, AIRBORNE) > MAX_COLOUR
    assert math.dist(FAR_JERSEY, AIRBORNE) <= MAX_COLOUR
    assert FAR_HALF.y > COURT.net_y and FAR_HALF.y < COURT.length
    stage = stage if stage is not None else make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    standing = seen(0, 500.0, 400.0, marker=where, colour=STANDING)
    airborne = seen(1, 500.0, 400.0, marker=behind_far(4.5), colour=AIRBORNE)
    result = stage.track([standing, airborne, *others], times(2), continuations)
    first = next(track for track in result.tracks if track.observations[0].box == standing.box)
    return result, first


@pytest.mark.parametrize(
    "where, taken",
    (
        (behind_far(4.5), True),
        (Point(x=4.5, y=COURT.length), False),  # on the far baseline
        (Point(x=4.5, y=COURT.net_y / 2.0), False),  # on the near half
        (Point(x=4.5, y=-2.0), False),  # behind the near baseline
    ),
    ids=("behind-the-far-baseline", "on-the-far-baseline", "on-the-court", "behind-the-near-baseline"),
)
def test_a_box_in_the_far_half_s_colour_is_legal_only_for_a_track_last_detected_behind_the_far_baseline(
    where: Point, taken: bool
) -> None:
    result, first = _serve(where, far_players(range(2)))
    assert len(first.observations) == (2 if taken else 1)
    assert result.colour_refusals == (0 if taken else 1)


def test_the_far_half_s_colour_is_added_to_the_reference_not_put_in_its_place() -> None:
    # A track behind the far baseline whose next box matches its own reference
    # and lies 1.25 limits from the far players' jersey still takes it.
    standing = shifted(FAR_JERSEY, da=1.25 * MAX_COLOUR)
    assert math.dist(standing, FAR_JERSEY) > MAX_COLOUR
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    detections = [
        server(0, colour=standing),
        server(1, colour=standing),
        *far_players(range(2)),
    ]
    result = stage.track(detections, times(2))
    assert len(result.tracks) == 1 + 3
    assert result.colour_refusals == 0


@pytest.mark.parametrize(
    "others, continuations",
    (
        ((), ()),
        (far_players(range(2), marker=Point(x=4.5, y=COURT.net_y / 2.0)), ()),
        (far_players(range(2), marker=behind_far(1.0)), ()),
        (far_players(range(2), marker=Point(x=4.5, y=COURT.net_y)), ()),
        ((), far_players(range(2))),
    ),
    ids=(
        "nobody",
        "detections-on-the-near-half",
        "detections-behind-the-far-baseline",
        "detections-on-the-net",
        "continuations-in-the-far-half",
    ),
)
def test_with_no_detection_in_the_far_half_a_server_has_only_his_own_reference(
    others: Sequence[Seen], continuations: Sequence[Seen]
) -> None:
    # The far players' jersey is everywhere here except on a DETECTION standing
    # between the net and the far baseline, so there is no far-half colour and
    # the airborne box is refused.
    result, first = _serve(behind_far(4.5), others, continuations)
    assert len(first.observations) == 1
    assert result.colour_refusals == 1
    assert result.continuations_used == 0


def test_the_far_half_s_colour_is_a_per_axis_median_not_a_mean() -> None:
    # Two players in the jersey and one reading ten limits off on both axes:
    # the median is the jersey, the mean is over four limits from it.
    outlier = shifted(FAR_JERSEY, da=10.0 * MAX_COLOUR, db=10.0 * MAX_COLOUR)
    colours = (FAR_JERSEY, FAR_JERSEY, outlier)
    mean = tuple(sum(c[axis] for c in colours) / len(colours) for axis in range(2))
    assert math.dist(mean, AIRBORNE) > MAX_COLOUR
    result, first = _serve(behind_far(4.5), far_players(range(2), colours))
    assert len(first.observations) == 2
    assert result.colour_refusals == 0


def test_the_far_half_s_colour_pools_the_whole_clip_not_the_frames_so_far() -> None:
    # The far players are detected only after the airborne box.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    standing = seen(0, 500.0, 400.0, marker=behind_far(4.5), colour=STANDING)
    airborne = seen(1, 500.0, 400.0, marker=behind_far(4.5), colour=AIRBORNE)
    result = stage.track([standing, airborne, *far_players((2, 3))], times(4))
    first = next(track for track in result.tracks if track.observations[0].box == standing.box)
    assert [o.frame_index for o in first.observations] == [0, 1]


def test_the_far_half_s_colour_belongs_to_one_clip() -> None:
    # The same stage run on a clip with far players, then on one without:
    # nothing carries over, so the second refuses the airborne box.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    _, with_them = _serve(behind_far(4.5), far_players(range(2)), stage=stage)
    result, alone = _serve(behind_far(4.5), stage=stage)
    assert len(with_them.observations) == 2
    assert len(alone.observations) == 1
    assert result.colour_refusals == 1


@WITH_A_DETECTION_ELSEWHERE
@pytest.mark.parametrize("with_far_players", (True, False), ids=("far-players", "no-far-players"))
def test_a_continuation_in_the_far_half_s_colour_extends_a_server(
    elsewhere: bool, with_far_players: bool
) -> None:
    # Standing behind the far baseline in frame 0, only cut off in frame 1, in
    # his airborne colour. The far players are seen in frame 0 only, so frame 1
    # holds a detection only when ``elsewhere`` puts one there.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    detections = [seen(0, 500.0, 400.0, marker=behind_far(4.5), colour=STANDING)]
    detections += far_players((0,)) if with_far_players else []
    detections += _elsewhere(range(2)) if elsewhere else []
    result = stage.track(
        detections, times(2), [cut(1, 500.0, 400.0, marker=behind_far(4.5), colour=AIRBORNE)]
    )
    first = next(track for track in result.tracks if track.observations[0].box == detections[0].box)
    assert flags(first) == ([False, True] if with_far_players else [False])
    assert result.continuations_used == (1 if with_far_players else 0)
    assert result.colour_refusals == (0 if with_far_players else 1)


def test_the_far_half_s_colour_is_judged_on_the_last_detection_not_the_last_observation() -> None:
    # Detected standing behind the far baseline, carried in frame 1 by a
    # continuation in his own colour whose court position lies on the near
    # half, then detected airborne in frame 2: the last DETECTION was behind
    # the far baseline, so the far half's colour still applies.
    stage = make(**{CONFIG_KEY_MIN_CONFIRM: 1})
    standing = seen(0, 500.0, 400.0, marker=behind_far(4.5), colour=STANDING)
    on_court = Point(x=4.5, y=COURT.net_y / 2.0)
    carried = cut(1, 500.0, 400.0, marker=on_court, colour=STANDING)
    airborne = seen(2, 500.0, 400.0, marker=behind_far(4.5), colour=AIRBORNE)
    result = stage.track([standing, airborne, *far_players(range(3))], times(3), [carried])
    first = next(track for track in result.tracks if track.observations[0].box == standing.box)
    assert flags(first) == [False, True, False]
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
