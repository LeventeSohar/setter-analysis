"""
Tests for FR-33, the setter's features before the set (``src/features``).

The stage reads FR-10's SETTER, FR-30's set contact, FR-32's keypoints and
FR-6/7's image-to-court transform from a dataset, and measures two things: the
setter's median distance short of the net over a window before the contact,
and his shoulder line's direction on the court over a later window, as an
axial (doubled-angle) mean. These tests build synthetic datasets in memory; the
keypoints are made-up pixels. No video, no model, no OpenCV, no other stage
(NFR-R8).

The projection claim in the module docstring (two points at one height land on
the floor on a line parallel to the one joining them) is checked against a
pinhole camera built in this file from the geometry CONTEXT.md section 1
records, with each shoulder dropped to the floor along its own ray: a
computation that shares nothing with the stage's transform arithmetic.

Windows are stated in frames at ``FPS`` and turned into seconds for the
config, so the expected frames come from the frame counts, not from the
stage's float comparisons.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import re
from pathlib import Path
from typing import Optional, Sequence

import pytest

from src.config.loader import DEFAULT_CONFIG_PATH, load_config
from src.courtmodel.model import CourtModel
from src.dataset.io import write_dataset
from src.dataset.schema import (
    KEYPOINT_NAMES,
    Calibration,
    ClipMetadata,
    CourtSide,
    Dataset,
    Frame,
    Keypoint,
    Player,
    PlayerObservation,
    PlayerRole,
    Point,
    Rect,
    Size,
    Team,
)
from src.features.cli import EXIT_FAILED, EXIT_RESOLVED, EXIT_UNRESOLVED, describe, main
from src.features.extractor import (
    CONFIG_KEY_DISTANCE_END,
    CONFIG_KEY_DISTANCE_START,
    CONFIG_KEY_EARLY_START,
    CONFIG_KEY_MIN_CONFIDENCE,
    CONFIG_KEY_MIN_CONSISTENCY,
    CONFIG_KEY_MIN_DISTANCE_FRAMES,
    CONFIG_KEY_MIN_SHOULDER_FRAMES,
    CONFIG_KEY_MIN_SPAN,
    CONFIG_KEY_SHOULDER_END,
    CONFIG_KEY_SHOULDER_WINDOW,
    FeatureError,
    FeatureExtractor,
    FeatureResult,
)

# -- settings ---------------------------------------------------------------------


class StubConfig:
    """A config object with no loader behind it and no defaults."""

    def __init__(self, values: dict[str, object]) -> None:
        self._values = dict(values)

    def get(self, key: str) -> object:
        if key not in self._values:
            raise KeyError(f"{key} is not set")
        return self._values[key]


FPS = 30.0
"""The reference footage's frame rate (CONTEXT.md section 1, ``--count-frames``)."""

DISTANCE_FURTHEST_FRAMES = 17
DISTANCE_NEAREST_FRAMES = 10
SHOULDER_NEAREST_FRAMES = 3
SHOULDER_LENGTH_FRAMES = 7
"""The study's windows as the docstring states them: frames -17 to -10 and -10 to -3."""
EARLY_FURTHEST_FRAMES = 30
"""The fallback window's far end: one second at ``FPS``, the shipped config's
starting value ("one second, the window FR-32 poses")."""

MIN_DISTANCE_FRAMES = 3
MIN_SHOULDER_FRAMES = 4
"""Different from each other, so reading one key for the other shows."""
MIN_CONFIDENCE = 0.4
MIN_SPAN = 0.2
MIN_CONSISTENCY = 0.7

SETTINGS: dict[str, object] = {
    CONFIG_KEY_DISTANCE_START: DISTANCE_FURTHEST_FRAMES / FPS,
    CONFIG_KEY_DISTANCE_END: DISTANCE_NEAREST_FRAMES / FPS,
    CONFIG_KEY_EARLY_START: EARLY_FURTHEST_FRAMES / FPS,
    CONFIG_KEY_MIN_DISTANCE_FRAMES: MIN_DISTANCE_FRAMES,
    CONFIG_KEY_SHOULDER_END: SHOULDER_NEAREST_FRAMES / FPS,
    CONFIG_KEY_SHOULDER_WINDOW: SHOULDER_LENGTH_FRAMES / FPS,
    CONFIG_KEY_MIN_CONFIDENCE: MIN_CONFIDENCE,
    CONFIG_KEY_MIN_SPAN: MIN_SPAN,
    CONFIG_KEY_MIN_SHOULDER_FRAMES: MIN_SHOULDER_FRAMES,
    CONFIG_KEY_MIN_CONSISTENCY: MIN_CONSISTENCY,
}
KEYS = tuple(SETTINGS)
COUNT_KEYS = (CONFIG_KEY_MIN_DISTANCE_FRAMES, CONFIG_KEY_MIN_SHOULDER_FRAMES)
NUMBER_KEYS = tuple(key for key in KEYS if key not in COUNT_KEYS)
FRACTION_KEYS = (CONFIG_KEY_MIN_CONFIDENCE, CONFIG_KEY_MIN_CONSISTENCY)

DISTANCE_OFFSETS = tuple(range(DISTANCE_NEAREST_FRAMES, DISTANCE_FURTHEST_FRAMES + 1))
SHOULDER_OFFSETS = tuple(
    range(SHOULDER_NEAREST_FRAMES, SHOULDER_NEAREST_FRAMES + SHOULDER_LENGTH_FRAMES + 1)
)
"""Frames before the contact each window holds, both ends included."""

SETTER = 11
TEAMMATE = 4
FAR_PLAYER = 20
CONTACT = 40
FRAME_COUNT = CONTACT + 10
NET_Y = 9.0
"""``CourtModel``'s default half length: the net line in court metres."""

IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
LEFT = KEYPOINT_NAMES.index("left_shoulder")
RIGHT = KEYPOINT_NAMES.index("right_shoulder")
BOX = Rect(x=0.0, y=0.0, width=50.0, height=150.0)


def stage(**changes: object) -> FeatureExtractor:
    return FeatureExtractor(StubConfig({**SETTINGS, **changes}))


def body(
    left: tuple[float, float],
    right: tuple[float, float],
    left_confidence: float = 0.9,
    right_confidence: float = 0.9,
) -> tuple[Keypoint, ...]:
    """Seventeen keypoints: the two shoulders as given, every other point fully
    confident and somewhere unrelated, so reading the wrong index shows."""
    points = [
        Keypoint(x=1000.0 + 7.0 * n, y=50.0 + 13.0 * n * n, confidence=1.0)
        for n in range(len(KEYPOINT_NAMES))
    ]
    points[LEFT] = Keypoint(x=left[0], y=left[1], confidence=left_confidence)
    points[RIGHT] = Keypoint(x=right[0], y=right[1], confidence=right_confidence)
    return tuple(points)


def at_angle(degrees: float, span: float = 0.5, centre: tuple[float, float] = (4.0, 7.0)):
    """Shoulders ``span`` apart along a line ``degrees`` from the x axis, for the identity transform."""
    dx = span / 2 * math.cos(math.radians(degrees))
    dy = span / 2 * math.sin(math.radians(degrees))
    return body((centre[0] + dx, centre[1] + dy), (centre[0] - dx, centre[1] - dy))


def obs(
    offset: int,
    *,
    track: Optional[int] = SETTER,
    position: Point = Point(x=4.5, y=8.0),
    keypoints: Optional[tuple[Keypoint, ...]] = None,
    contact: int = CONTACT,
) -> PlayerObservation:
    """An observation ``offset`` frames before the contact."""
    return PlayerObservation(
        frame_index=contact - offset,
        track_id=track,
        bounding_box=BOX,
        court_position=position,
        keypoints=keypoints,
    )


def clip(
    observations: Sequence[PlayerObservation],
    *,
    contact: Optional[int] = CONTACT,
    transform: Optional[list[list[float]]] = IDENTITY,
    players: Optional[list[Player]] = None,
    analysed: Optional[CourtSide] = CourtSide.NEAR,
    frame_count: int = FRAME_COUNT,
    frame_indices: Optional[Sequence[int]] = None,
) -> Dataset:
    """A clip at ``FPS`` with the setter's observations as given."""
    indices = range(frame_count) if frame_indices is None else frame_indices
    side = CourtSide.NEAR if analysed is None else analysed
    other = CourtSide.FAR if side is CourtSide.NEAR else CourtSide.NEAR
    return Dataset(
        clip=ClipMetadata(
            id="features-test", source_file="synthetic", duration=frame_count / FPS,
            frame_rate=FPS, resolution=Size(width=1280, height=720),
        ),
        calibration=None if transform is None else Calibration(transform=transform),
        frames=[Frame(index=i, timestamp=i / FPS) for i in indices],
        observations=list(observations),
        players=(
            players
            if players is not None
            else [
                Player(track_id=SETTER, team=side, role=PlayerRole.SETTER),
                Player(track_id=TEAMMATE, team=side, role=PlayerRole.UNKNOWN),
                Player(track_id=FAR_PLAYER, team=other, role=None),
            ]
        ),
        teams=[
            Team(side=side, is_analysed=analysed is not None),
            Team(side=other, is_analysed=False),
        ],
        set_contact=contact,
        setter_touched=None if contact is None else True,
    )


def short_of_net(metres: float) -> Point:
    """A near-side position ``metres`` short of the net (negative: past it)."""
    return Point(x=4.5, y=NET_Y - metres)


def standard(
    *, angle: float = 30.0, distance: float = 1.2, contact: int = CONTACT
) -> list[PlayerObservation]:
    """The setter seen on every frame of both windows, still, shoulders at ``angle``."""
    offsets = sorted(set(DISTANCE_OFFSETS) | set(SHOULDER_OFFSETS))
    return [
        obs(k, position=short_of_net(distance), keypoints=at_angle(angle), contact=contact)
        for k in offsets
    ]


def axial_difference(a: float, b: float) -> float:
    """How far apart two line angles are, in degrees, a line and its reverse being one."""
    return abs((a - b + 90.0) % 180.0 - 90.0)


# =============================================================================
# 1. Construction
# =============================================================================


def test_the_stage_builds_from_the_ten_keys() -> None:
    assert isinstance(stage(), FeatureExtractor)


@pytest.mark.parametrize("key", KEYS)
def test_an_unset_key_fails_when_the_stage_is_built_naming_it(key: str) -> None:
    values = {k: v for k, v in SETTINGS.items() if k != key}
    with pytest.raises(FeatureError, match=re.escape(f"{key} is not available")):
        FeatureExtractor(StubConfig(values))


@pytest.mark.parametrize("key", NUMBER_KEYS)
@pytest.mark.parametrize("bad", [True, False, "0.5", None, [0.5]], ids=repr)
def test_a_number_key_that_is_not_a_number_is_refused_naming_it(key: str, bad: object) -> None:
    with pytest.raises(FeatureError, match=re.escape(f"{key} must be a number, got {bad!r}")):
        stage(**{key: bad})


@pytest.mark.parametrize("key", NUMBER_KEYS)
@pytest.mark.parametrize("bad", [0, 0.0, -0.1, math.nan, math.inf, -math.inf], ids=repr)
def test_a_number_key_that_is_not_positive_and_finite_is_refused_naming_it(
    key: str, bad: float
) -> None:
    with pytest.raises(FeatureError, match=re.escape(f"{key} must be a positive number")):
        stage(**{key: bad})


@pytest.mark.parametrize("key", FRACTION_KEYS)
def test_a_fraction_above_one_is_refused_naming_its_bound(key: str) -> None:
    with pytest.raises(
        FeatureError, match=re.escape(f"{key} must be a positive number and at most 1, got 1.01")
    ):
        stage(**{key: 1.01})


@pytest.mark.parametrize("key", FRACTION_KEYS)
def test_a_fraction_of_exactly_one_is_accepted(key: str) -> None:
    assert isinstance(stage(**{key: 1.0}), FeatureExtractor)


@pytest.mark.parametrize("key", [k for k in NUMBER_KEYS if k not in FRACTION_KEYS])
def test_a_time_or_a_span_has_no_ceiling(key: str) -> None:
    changes: dict[str, object] = {key: 5.0}
    if key == CONFIG_KEY_DISTANCE_END:
        changes[CONFIG_KEY_DISTANCE_START] = 6.0
        changes[CONFIG_KEY_EARLY_START] = 7.0
    if key == CONFIG_KEY_DISTANCE_START:
        changes[CONFIG_KEY_EARLY_START] = 6.0
    assert isinstance(stage(**changes), FeatureExtractor)


@pytest.mark.parametrize("key", COUNT_KEYS)
@pytest.mark.parametrize("bad", [True, False, 0, -1, 3.0, 2.5, "3", None], ids=repr)
def test_a_count_key_that_is_not_a_whole_number_of_at_least_one_is_refused(
    key: str, bad: object
) -> None:
    with pytest.raises(
        FeatureError, match=re.escape(f"{key} must be a whole number of at least 1, got {bad!r}")
    ):
        stage(**{key: bad})


@pytest.mark.parametrize("key", COUNT_KEYS)
def test_a_count_of_one_is_accepted(key: str) -> None:
    assert isinstance(stage(**{key: 1}), FeatureExtractor)


@pytest.mark.parametrize(
    "end, start", [(0.5, 0.5), (0.6, 0.5)], ids=["equal", "reversed"]
)
def test_a_distance_window_whose_end_is_not_nearer_the_contact_is_refused(
    end: float, start: float
) -> None:
    with pytest.raises(
        FeatureError,
        match=re.escape(
            f"{CONFIG_KEY_DISTANCE_END} must be less than {CONFIG_KEY_DISTANCE_START}, "
            f"got {end!r} and {start!r}"
        ),
    ):
        stage(**{CONFIG_KEY_DISTANCE_END: end, CONFIG_KEY_DISTANCE_START: start})


def test_the_shipped_config_builds_the_stage() -> None:
    assert isinstance(FeatureExtractor(load_config(DEFAULT_CONFIG_PATH)), FeatureExtractor)


def test_the_shipped_windows_are_the_study_s_frames_at_thirty_frames_per_second() -> None:
    """The docstring: frames -17 to -10 for the distance, -10 to -3 for the shoulders."""
    every = [
        obs(k, position=short_of_net(1.0), keypoints=at_angle(10.0, span=0.5))
        for k in range(0, 30)
    ]
    result = FeatureExtractor(load_config(DEFAULT_CONFIG_PATH)).extract(
        clip(every, frame_count=CONTACT + 1)
    )
    assert result.distance_frames == len(range(10, 17 + 1))
    assert result.shoulder_frames == len(range(3, 10 + 1))


# =============================================================================
# 2. Wiring faults raise; footage reports
# =============================================================================


def test_a_dataset_with_no_analysed_team_raises() -> None:
    with pytest.raises(
        FeatureError,
        match=re.escape("dataset has no team marked as analysed; team separation must run before"),
    ):
        stage().extract(clip(standard(), analysed=None))


def test_no_set_contact_is_unresolved_saying_so() -> None:
    result = stage().extract(clip(standard(), contact=None))
    assert not result.is_resolved
    assert result.notes == (
        "no set contact: FR-30 has not run, found no setter contact or could not decide",
    )
    assert (result.net_distance, result.shoulder_angle, result.setter_track) == (None, None, None)


@pytest.mark.parametrize("count", [0, 2])
def test_not_exactly_one_analysed_side_setter_is_unresolved_counting_them(count: int) -> None:
    players = [Player(track_id=SETTER + n, team=CourtSide.NEAR, role=PlayerRole.SETTER) for n in range(count)]
    players.append(Player(track_id=TEAMMATE, team=CourtSide.NEAR, role=PlayerRole.UNKNOWN))
    result = stage().extract(clip(standard(), players=players))
    assert not result.is_resolved
    assert result.notes == (
        f"{count} analysed-side tracks are marked SETTER; FR-10 names exactly one when it resolves",
    )


def test_a_setter_on_the_other_team_is_not_the_analysed_setter() -> None:
    players = [
        Player(track_id=SETTER, team=CourtSide.FAR, role=PlayerRole.SETTER),
        Player(track_id=TEAMMATE, team=CourtSide.NEAR, role=PlayerRole.UNKNOWN),
    ]
    result = stage().extract(clip(standard(), players=players))
    assert not result.is_resolved
    assert result.notes[0].startswith("0 analysed-side tracks are marked SETTER")


def test_a_far_setter_beside_the_analysed_one_does_not_count_twice() -> None:
    players = [
        Player(track_id=SETTER, team=CourtSide.NEAR, role=PlayerRole.SETTER),
        Player(track_id=FAR_PLAYER, team=CourtSide.FAR, role=PlayerRole.SETTER),
    ]
    result = stage().extract(clip(standard(), players=players))
    assert result.is_resolved
    assert result.setter_track == SETTER


def test_a_contact_frame_the_clip_does_not_hold_is_unresolved_naming_it() -> None:
    result = stage().extract(clip(standard(), contact=FRAME_COUNT + 5))
    assert not result.is_resolved
    assert result.notes == (f"set contact frame {FRAME_COUNT + 5} is not in this clip",)
    assert result.setter_track == SETTER


def test_neither_feature_measured_is_unresolved_with_both_reasons() -> None:
    result = stage().extract(clip([obs(0, position=short_of_net(1.0))]))
    assert not result.is_resolved
    assert result.setter_track == SETTER
    [note] = result.notes
    assert note.startswith(f"setter track {SETTER}: no net distance: 0 setter observations")
    assert "no shoulder orientation: 0 of 0 frames usable" in note


def test_a_setter_never_seen_is_unresolved_not_an_error() -> None:
    result = stage().extract(clip([obs(12, track=TEAMMATE, position=short_of_net(1.0))]))
    assert not result.is_resolved
    assert (result.distance_frames, result.shoulder_frames) == (0, 0)


# =============================================================================
# 3. The ordinary case
# =============================================================================


def test_a_still_setter_gives_both_features() -> None:
    result = stage().extract(clip(standard(angle=30.0, distance=1.2)))
    assert result.is_resolved
    assert result.setter_track == SETTER
    assert result.net_distance == pytest.approx(1.2)
    assert result.distance_frames == len(DISTANCE_OFFSETS)
    assert result.shoulder_angle == pytest.approx(30.0)
    assert result.shoulder_frames == len(SHOULDER_OFFSETS)
    assert result.shoulder_consistency == pytest.approx(1.0)


def test_the_note_states_both_features_and_their_counts() -> None:
    [note] = stage().extract(clip(standard(angle=30.0, distance=1.2))).notes
    lateral = short_of_net(1.2).x
    assert note == (
        f"setter track {SETTER}: net distance 1.20 m short of the net and {lateral:.2f} m from "
        f"the team's left sideline, medians of {len(DISTANCE_OFFSETS)} observations; shoulder "
        f"line +30.0 degrees from the net, from {len(SHOULDER_OFFSETS)} of "
        f"{len(SHOULDER_OFFSETS)} frames, consistency 1.00"
    )


def test_other_tracks_are_not_the_setter() -> None:
    others = [
        obs(k, track=TEAMMATE, position=short_of_net(5.0), keypoints=at_angle(80.0))
        for k in set(DISTANCE_OFFSETS) | set(SHOULDER_OFFSETS)
    ]
    result = stage().extract(clip(standard(angle=30.0, distance=1.2) + others))
    assert result.net_distance == pytest.approx(1.2)
    assert result.shoulder_angle == pytest.approx(30.0)


def test_extracting_writes_nothing_to_the_dataset() -> None:
    dataset = clip(standard())
    before = copy.deepcopy(dataset.to_dict())
    stage().extract(dataset)
    assert dataset.to_dict() == before


# =============================================================================
# 4. Net distance
# =============================================================================


def distance_coded(offsets: Sequence[int], contact: int = CONTACT) -> list[PlayerObservation]:
    """The setter ``offset / 100`` m short of the net at each offset, so the
    median names which frames were taken."""
    return [obs(k, position=short_of_net(k / 100.0), contact=contact) for k in offsets]


def test_the_distance_window_holds_exactly_its_frames_both_ends_included() -> None:
    offsets = range(0, 30)
    result = stage().extract(clip(distance_coded(offsets)))
    assert result.distance_frames == len(DISTANCE_OFFSETS)
    middle = (DISTANCE_OFFSETS[0] + DISTANCE_OFFSETS[-1]) / 2
    assert result.net_distance == pytest.approx(middle / 100.0)


@pytest.mark.parametrize("end", ["nearest", "furthest"])
def test_an_end_frame_float_rounding_would_drop_is_kept(end: str) -> None:
    """Frame times are ``index / FPS``; for some contacts the plain comparison
    puts an end frame a hair outside the window. Those contacts exist, and on
    every one of them the end frame is taken."""
    offset = DISTANCE_NEAREST_FRAMES if end == "nearest" else DISTANCE_FURTHEST_FRAMES
    bound = SETTINGS[CONFIG_KEY_DISTANCE_END if end == "nearest" else CONFIG_KEY_DISTANCE_START]

    def dropped(contact: int) -> bool:
        before = contact / FPS - (contact - offset) / FPS
        return not (bound <= before) if end == "nearest" else not (before <= bound)

    contacts = [c for c in range(30, 300) if dropped(c)]
    assert contacts, "no contact exercises the rounding; the test would prove nothing"
    for contact in contacts[:5]:
        result = stage().extract(
            clip([obs(offset, position=short_of_net(1.0), contact=contact)], contact=contact,
                 frame_count=contact + 1)
        )
        assert result.distance_frames == 1, f"contact {contact}"
        assert "no net distance: 1 setter observations from " in result.notes[0], (
            f"contact {contact}"
        )


def test_the_net_distance_is_the_median_of_an_odd_count() -> None:
    picks = [(10, 0.5), (11, 3.0), (12, 0.7)]
    result = stage().extract(clip([obs(k, position=short_of_net(d)) for k, d in picks]))
    assert result.net_distance == pytest.approx(0.7)


def test_the_net_distance_is_the_mean_of_the_middle_two_of_an_even_count() -> None:
    picks = [(10, 0.5), (11, 3.0), (12, 0.7), (13, 1.1)]
    result = stage().extract(clip([obs(k, position=short_of_net(d)) for k, d in picks]))
    assert result.net_distance == pytest.approx((0.7 + 1.1) / 2)


def test_one_wild_position_does_not_move_the_median_far() -> None:
    picks = [(10, 1.0), (11, 1.0), (12, 1.0), (13, 1.0), (14, 8.0)]
    result = stage().extract(clip([obs(k, position=short_of_net(d)) for k, d in picks]))
    assert result.net_distance == pytest.approx(1.0)


def test_the_minimum_count_of_observations_is_enough() -> None:
    picks = DISTANCE_OFFSETS[:MIN_DISTANCE_FRAMES]
    result = stage().extract(clip([obs(k, position=short_of_net(1.0)) for k in picks]))
    assert result.net_distance == pytest.approx(1.0)
    assert result.distance_frames == MIN_DISTANCE_FRAMES


def test_one_observation_short_of_the_minimum_gives_no_distance_saying_why() -> None:
    picks = DISTANCE_OFFSETS[: MIN_DISTANCE_FRAMES - 1]
    result = stage().extract(clip([obs(k, position=short_of_net(1.0)) for k in picks]))
    assert result.net_distance is None
    assert result.position_window is None
    assert result.distance_frames == MIN_DISTANCE_FRAMES - 1
    assert (
        f"no net distance: {MIN_DISTANCE_FRAMES - 1} setter observations from "
        f"{SETTINGS[CONFIG_KEY_DISTANCE_START]:g} to {SETTINGS[CONFIG_KEY_DISTANCE_END]:g} s "
        f"before the contact and 0 from {SETTINGS[CONFIG_KEY_EARLY_START]:g} to "
        f"{SETTINGS[CONFIG_KEY_DISTANCE_START]:g} s, {MIN_DISTANCE_FRAMES} needed"
    ) in result.notes[0]


def test_frames_outside_the_window_do_not_count_toward_the_minimum() -> None:
    outside = [DISTANCE_NEAREST_FRAMES - 1, DISTANCE_FURTHEST_FRAMES + 1, 0, 25]
    result = stage().extract(clip([obs(k, position=short_of_net(1.0)) for k in outside]))
    assert result.net_distance is None
    # Two of the four (17 + 1 and 25 frames before) lie in the early window, not
    # enough for it either; none lies in the regular one, and that is the count.
    assert result.distance_frames == 0
    assert (
        f"no net distance: 0 setter observations from "
        f"{SETTINGS[CONFIG_KEY_DISTANCE_START]:g} to {SETTINGS[CONFIG_KEY_DISTANCE_END]:g} s "
        f"before the contact and 2 from"
    ) in result.notes[0]


def test_past_the_net_is_negative() -> None:
    result = stage().extract(clip([obs(k, position=short_of_net(-0.4)) for k in DISTANCE_OFFSETS]))
    assert result.net_distance == pytest.approx(-0.4)


@pytest.mark.parametrize("metres", [1.5, -0.5])
def test_the_far_team_analysed_measures_from_its_own_side(metres: float) -> None:
    """For the far team, short of the net is further from the near baseline."""
    position = Point(x=4.5, y=NET_Y + metres)
    result = stage().extract(
        clip([obs(k, position=position) for k in DISTANCE_OFFSETS], analysed=CourtSide.FAR)
    )
    assert result.net_distance == pytest.approx(metres)


def test_an_observation_on_a_frame_the_clip_does_not_list_is_not_counted() -> None:
    missing = CONTACT - DISTANCE_OFFSETS[0]
    indices = [i for i in range(FRAME_COUNT) if i != missing]
    result = stage().extract(
        clip([obs(k, position=short_of_net(1.0)) for k in DISTANCE_OFFSETS], frame_indices=indices)
    )
    assert result.distance_frames == len(DISTANCE_OFFSETS) - 1


# =============================================================================
# 4b. Lateral position: across the court from the team's own left sideline
# =============================================================================

COURT_WIDTH = CourtModel().width
"""The default court the stage builds when given none; the far side mirrors about it."""


def across(x: float, metres: float = 1.0) -> Point:
    """A near-side position ``metres`` short of the net and ``x`` from the camera's left."""
    return Point(x=x, y=NET_Y - metres)


def test_a_still_setter_s_lateral_position_is_his_distance_from_the_left() -> None:
    result = stage().extract(clip([obs(k, position=across(2.3)) for k in DISTANCE_OFFSETS]))
    assert result.lateral_position == pytest.approx(2.3)


def test_the_lateral_position_is_the_median_of_an_odd_count() -> None:
    picks = [(10, 1.0), (11, 7.5), (12, 2.0)]
    result = stage().extract(clip([obs(k, position=across(x)) for k, x in picks]))
    assert result.lateral_position == pytest.approx(2.0)


def test_the_lateral_position_is_the_mean_of_the_middle_two_of_an_even_count() -> None:
    picks = [(10, 1.0), (11, 7.5), (12, 2.0), (13, 3.0)]
    result = stage().extract(clip([obs(k, position=across(x)) for k, x in picks]))
    assert result.lateral_position == pytest.approx((2.0 + 3.0) / 2)


def test_the_lateral_position_is_its_own_median_not_the_median_distance_s_observation() -> None:
    """The observation with the median net distance (0.7 m) stands at x 1.0;
    the median x over the three is 2.0."""
    picks = [(10, 0.5, 2.0), (11, 3.0, 8.0), (12, 0.7, 1.0)]
    result = stage().extract(clip([obs(k, position=across(x, d)) for k, d, x in picks]))
    assert result.net_distance == pytest.approx(0.7)
    assert result.lateral_position == pytest.approx(2.0)


def test_the_lateral_position_uses_the_net_distance_s_window_only() -> None:
    """Frames just outside the distance window, nearer and further, stand far
    to the right; the shoulder window's frames nearest the contact too."""
    inside = [obs(k, position=across(1.5)) for k in DISTANCE_OFFSETS]
    outside_offsets = [DISTANCE_NEAREST_FRAMES - 1, DISTANCE_FURTHEST_FRAMES + 1] + list(
        range(0, DISTANCE_NEAREST_FRAMES - 1)
    )
    outside = [obs(k, position=across(8.5)) for k in outside_offsets] * 2
    result = stage().extract(clip(inside + outside))
    assert result.lateral_position == pytest.approx(1.5)
    assert result.distance_frames == len(DISTANCE_OFFSETS)


def test_other_tracks_do_not_move_the_lateral_position() -> None:
    others = [obs(k, track=TEAMMATE, position=across(8.0)) for k in DISTANCE_OFFSETS] * 3
    result = stage().extract(clip([obs(k, position=across(1.0)) for k in DISTANCE_OFFSETS] + others))
    assert result.lateral_position == pytest.approx(1.0)


@pytest.mark.parametrize("x", [2.0, 7.25])
def test_the_far_team_s_lateral_position_is_mirrored(x: float) -> None:
    """The far team faces the camera: its left is the camera's right."""
    position = Point(x=x, y=NET_Y + 1.0)
    result = stage().extract(
        clip([obs(k, position=position) for k in DISTANCE_OFFSETS], analysed=CourtSide.FAR)
    )
    assert result.lateral_position == pytest.approx(COURT_WIDTH - x)


def test_the_lateral_position_follows_the_court_the_stage_is_given() -> None:
    narrow = CourtModel(width=6.0)
    position = Point(x=1.0, y=NET_Y + 1.0)
    result = FeatureExtractor(StubConfig(SETTINGS), court=narrow).extract(
        clip([obs(k, position=position) for k in DISTANCE_OFFSETS], analysed=CourtSide.FAR)
    )
    assert result.lateral_position == pytest.approx(narrow.width - 1.0)


@pytest.mark.parametrize("x", [-0.6, COURT_WIDTH + 0.4])
def test_a_setter_outside_the_sidelines_is_not_clamped(x: float) -> None:
    result = stage().extract(clip([obs(k, position=across(x)) for k in DISTANCE_OFFSETS]))
    assert result.lateral_position == pytest.approx(x)


def test_the_lateral_position_is_measured_with_exactly_the_minimum_count() -> None:
    picks = DISTANCE_OFFSETS[:MIN_DISTANCE_FRAMES]
    result = stage().extract(clip([obs(k, position=across(3.3)) for k in picks]))
    assert result.net_distance is not None
    assert result.lateral_position == pytest.approx(3.3)


def test_no_net_distance_means_no_lateral_position_and_the_note_does_not_give_one() -> None:
    picks = DISTANCE_OFFSETS[: MIN_DISTANCE_FRAMES - 1]
    result = stage().extract(clip([obs(k, position=across(3.3)) for k in picks]))
    assert (result.net_distance, result.lateral_position) == (None, None)
    assert "sideline" not in result.notes[0]
    assert "no net distance:" in result.notes[0]


def test_a_shoulder_angle_alone_gives_no_lateral_position() -> None:
    result = shoulders_only({k: at_angle(20.0) for k in SHOULDER_OFFSETS[: MIN_SHOULDER_FRAMES + 1]})
    assert result.is_resolved
    assert result.lateral_position is None


@pytest.mark.parametrize(
    "dataset",
    [
        clip(standard(), contact=None),
        clip(standard(), players=[]),
        clip(standard(), contact=FRAME_COUNT + 5),
        clip([]),
    ],
    ids=["no-set-contact", "no-setter", "contact-not-in-clip", "setter-never-seen"],
)
def test_every_unmeasured_net_distance_leaves_the_lateral_position_unset(dataset: Dataset) -> None:
    result = stage().extract(dataset)
    assert result.net_distance is None
    assert result.lateral_position is None


def test_the_lateral_position_is_measured_without_a_calibration() -> None:
    """It comes from court positions the dataset already holds, as the net
    distance does; only the shoulder line needs the transform."""
    result = stage().extract(
        clip([obs(k, position=across(5.5)) for k in DISTANCE_OFFSETS], transform=None)
    )
    assert result.lateral_position == pytest.approx(5.5)


# =============================================================================
# 4c. The early window: the fallback when the regular one holds too few
# =============================================================================

EARLY_OFFSETS = tuple(range(DISTANCE_FURTHEST_FRAMES + 1, EARLY_FURTHEST_FRAMES + 1))
"""Frames before the contact the early window holds: past the regular window's
start (which stays the regular window's) up to the early start, included."""


def early_note(distance: float, lateral: float, count: int, regular: int) -> str:
    return (
        f"net distance {distance:.2f} m short of the net and {lateral:.2f} m from the "
        f"team's left sideline, medians of {count} observations from the early window, "
        f"{SETTINGS[CONFIG_KEY_EARLY_START]:g} to {SETTINGS[CONFIG_KEY_DISTANCE_START]:g} s "
        f"before the contact ({regular} in the regular one)"
    )


def neither_note(regular: int, early: int) -> str:
    return (
        f"no net distance: {regular} setter observations from "
        f"{SETTINGS[CONFIG_KEY_DISTANCE_START]:g} to {SETTINGS[CONFIG_KEY_DISTANCE_END]:g} s "
        f"before the contact and {early} from {SETTINGS[CONFIG_KEY_EARLY_START]:g} to "
        f"{SETTINGS[CONFIG_KEY_DISTANCE_START]:g} s, {MIN_DISTANCE_FRAMES} needed"
    )


@pytest.mark.parametrize(
    "early",
    [DISTANCE_FURTHEST_FRAMES / FPS, (DISTANCE_FURTHEST_FRAMES - 1) / FPS],
    ids=["equal", "nearer"],
)
def test_an_early_start_not_before_the_regular_start_is_refused_naming_both(early: float) -> None:
    start = SETTINGS[CONFIG_KEY_DISTANCE_START]
    with pytest.raises(
        FeatureError,
        match=re.escape(
            f"{CONFIG_KEY_EARLY_START} must be greater than {CONFIG_KEY_DISTANCE_START}, "
            f"got {early!r} and {start!r}"
        ),
    ):
        stage(**{CONFIG_KEY_EARLY_START: early})


def test_an_early_start_one_frame_before_the_regular_start_is_accepted() -> None:
    assert isinstance(
        stage(**{CONFIG_KEY_EARLY_START: (DISTANCE_FURTHEST_FRAMES + 1) / FPS}), FeatureExtractor
    )


def test_the_shipped_early_window_lies_before_the_regular_one() -> None:
    config = load_config(DEFAULT_CONFIG_PATH)
    assert config.get(CONFIG_KEY_EARLY_START) > config.get(CONFIG_KEY_DISTANCE_START)


def test_a_full_regular_window_is_used_and_flagged_regular() -> None:
    result = stage().extract(clip([obs(k, position=short_of_net(1.0)) for k in DISTANCE_OFFSETS]))
    assert result.position_window == "regular"
    assert "early" not in result.notes[0]


def test_enough_in_the_regular_window_ignores_the_early_one_even_when_it_holds_more() -> None:
    regular = [obs(k, position=across(2.0, 1.0)) for k in DISTANCE_OFFSETS[:MIN_DISTANCE_FRAMES]]
    early = [obs(k, position=across(7.0, 5.0)) for k in EARLY_OFFSETS]
    assert len(early) > len(regular)
    result = stage().extract(clip(regular + early))
    assert result.position_window == "regular"
    assert result.net_distance == pytest.approx(1.0)
    assert result.lateral_position == pytest.approx(2.0)
    assert result.distance_frames == MIN_DISTANCE_FRAMES
    assert (
        f"net distance 1.00 m short of the net and 2.00 m from the team's left sideline, "
        f"medians of {MIN_DISTANCE_FRAMES} observations;"
    ) in result.notes[0]


def test_a_short_regular_window_falls_back_to_the_early_one_from_its_observations_only() -> None:
    """The two regular observations stand where, pooled, they would move both
    medians: five values 0.2, 0.2, 2.0, 2.5, 3.0 have median 2.0, not 2.5."""
    regular = [obs(k, position=across(8.0, 0.2)) for k in DISTANCE_OFFSETS[: MIN_DISTANCE_FRAMES - 1]]
    early = [
        obs(EARLY_OFFSETS[0], position=across(1.0, 2.0)),
        obs(EARLY_OFFSETS[4], position=across(2.0, 3.0)),
        obs(EARLY_OFFSETS[-1], position=across(1.5, 2.5)),
    ]
    result = stage().extract(clip(regular + early))
    assert result.position_window == "early"
    assert result.net_distance == pytest.approx(2.5)
    assert result.lateral_position == pytest.approx(1.5)
    assert result.distance_frames == len(early)
    assert result.is_resolved is True
    assert early_note(2.5, 1.5, len(early), len(regular)) in result.notes[0]


def test_an_empty_regular_window_falls_back_saying_none_were_there() -> None:
    early = [obs(k, position=short_of_net(3.0)) for k in EARLY_OFFSETS[:MIN_DISTANCE_FRAMES]]
    result = stage().extract(clip(early))
    assert result.position_window == "early"
    assert result.net_distance == pytest.approx(3.0)
    assert "(0 in the regular one)" in result.notes[0]


def test_both_windows_short_measure_nothing_and_the_note_gives_both_counts() -> None:
    regular = [obs(k, position=short_of_net(1.0)) for k in DISTANCE_OFFSETS[: MIN_DISTANCE_FRAMES - 1]]
    early = [obs(k, position=short_of_net(2.0)) for k in EARLY_OFFSETS[: MIN_DISTANCE_FRAMES - 1]]
    result = stage().extract(clip(regular + early))
    assert result.net_distance is None
    assert result.lateral_position is None
    assert result.position_window is None
    assert result.is_resolved is False
    assert neither_note(len(regular), len(early)) in result.notes[0]


def test_no_set_contact_has_no_position_window() -> None:
    result = stage().extract(clip(standard(), contact=None))
    assert result.position_window is None


@pytest.mark.parametrize("contact", range(EARLY_OFFSETS[MIN_DISTANCE_FRAMES - 2], 120))
def test_an_observation_at_the_regular_start_counts_there_and_not_again_early(contact: int) -> None:
    """One at the regular window's start and one nearer: two in the regular
    window, short. Two more in the early window: short too, unless the start
    frame were counted again there, which would make three. Every contact, so
    that the float time of the start frame lands on both sides of the bound."""
    regular = [
        obs(DISTANCE_FURTHEST_FRAMES, position=short_of_net(1.0), contact=contact),
        obs(DISTANCE_NEAREST_FRAMES, position=short_of_net(1.0), contact=contact),
    ]
    early = [
        obs(k, position=short_of_net(2.0), contact=contact)
        for k in EARLY_OFFSETS[: MIN_DISTANCE_FRAMES - 1]
    ]
    result = stage().extract(clip(regular + early, contact=contact, frame_count=contact + 1))
    assert result.net_distance is None, f"contact {contact}"
    assert neither_note(2, 2) in result.notes[0], f"contact {contact}"


def test_the_early_start_frame_is_in_the_early_window() -> None:
    picks = [EARLY_OFFSETS[0], EARLY_OFFSETS[1], EARLY_FURTHEST_FRAMES]
    result = stage().extract(clip([obs(k, position=short_of_net(2.0)) for k in picks]))
    assert result.position_window == "early"
    assert result.distance_frames == len(picks)


def test_a_frame_before_the_early_start_is_not_in_the_early_window() -> None:
    picks = [EARLY_OFFSETS[0], EARLY_OFFSETS[1], EARLY_FURTHEST_FRAMES + 1]
    result = stage().extract(clip([obs(k, position=short_of_net(2.0)) for k in picks]))
    assert result.net_distance is None
    assert neither_note(0, 2) in result.notes[0]


def test_an_early_start_frame_float_rounding_would_drop_is_kept() -> None:
    bound = SETTINGS[CONFIG_KEY_EARLY_START]

    def dropped(contact: int) -> bool:
        return not (contact / FPS - (contact - EARLY_FURTHEST_FRAMES) / FPS <= bound)

    contacts = [c for c in range(EARLY_FURTHEST_FRAMES, 400) if dropped(c)]
    assert contacts, "no contact exercises the rounding; the test would prove nothing"
    for contact in contacts[:5]:
        picks = [EARLY_OFFSETS[0], EARLY_OFFSETS[1], EARLY_FURTHEST_FRAMES]
        result = stage().extract(
            clip([obs(k, position=short_of_net(2.0), contact=contact) for k in picks],
                 contact=contact, frame_count=contact + 1)
        )
        assert result.position_window == "early", f"contact {contact}"
        assert result.distance_frames == len(picks), f"contact {contact}"


@pytest.mark.parametrize(
    "regular_count, early_count",
    [(MIN_DISTANCE_FRAMES - 1, MIN_DISTANCE_FRAMES - 1), (0, MIN_DISTANCE_FRAMES - 1),
     (MIN_DISTANCE_FRAMES - 1, 0), (1, MIN_DISTANCE_FRAMES - 1)],
)
def test_with_both_windows_short_the_frame_count_is_the_regular_window_s(
    regular_count: int, early_count: int
) -> None:
    """Nothing measured: the count is the regular window's, never the early one's."""
    regular = [obs(k, position=short_of_net(1.0)) for k in DISTANCE_OFFSETS[:regular_count]]
    early = [obs(k, position=short_of_net(2.0)) for k in EARLY_OFFSETS[:early_count]]
    result = stage().extract(clip(regular + early))
    assert result.net_distance is None
    assert result.distance_frames == regular_count


def test_with_the_early_window_used_the_frame_count_is_the_early_window_s() -> None:
    regular = [obs(k, position=short_of_net(1.0)) for k in DISTANCE_OFFSETS[: MIN_DISTANCE_FRAMES - 1]]
    early = [obs(k, position=short_of_net(2.0)) for k in EARLY_OFFSETS[: MIN_DISTANCE_FRAMES + 2]]
    assert len(early) != len(regular)
    result = stage().extract(clip(regular + early))
    assert result.position_window == "early"
    assert result.distance_frames == len(early)


def test_with_the_regular_window_used_the_frame_count_is_the_regular_window_s() -> None:
    regular = [obs(k, position=short_of_net(1.0)) for k in DISTANCE_OFFSETS[: MIN_DISTANCE_FRAMES + 1]]
    early = [obs(k, position=short_of_net(2.0)) for k in EARLY_OFFSETS]
    result = stage().extract(clip(regular + early))
    assert result.position_window == "regular"
    assert result.distance_frames == len(regular)


def test_the_fallback_leaves_the_shoulder_angle_alone() -> None:
    """The early observations carry shoulders at another angle; the shoulder
    window is the same with or without them, and so is the answer."""
    shoulders = [
        obs(k, position=short_of_net(1.0), keypoints=at_angle(30.0))
        for k in SHOULDER_OFFSETS
        if k < DISTANCE_NEAREST_FRAMES
    ]
    early = [
        obs(k, position=short_of_net(2.0), keypoints=at_angle(-60.0))
        for k in EARLY_OFFSETS[:MIN_DISTANCE_FRAMES]
    ]
    alone = stage().extract(clip(shoulders))
    fallen_back = stage().extract(clip(shoulders + early))
    assert fallen_back.position_window == "early"
    assert alone.shoulder_angle == pytest.approx(30.0)
    assert fallen_back.shoulder_angle == pytest.approx(alone.shoulder_angle)
    assert fallen_back.shoulder_frames == alone.shoulder_frames
    assert fallen_back.shoulder_consistency == pytest.approx(alone.shoulder_consistency)


# =============================================================================
# 5. Shoulder orientation
# =============================================================================


def shoulders_only(bodies: dict[int, tuple[Keypoint, ...]], transform=IDENTITY) -> FeatureResult:
    """Run with the setter's keypoints on the given offsets and nothing for the distance."""
    return stage().extract(
        clip([obs(k, position=short_of_net(1.0), keypoints=b) for k, b in bodies.items()],
             transform=transform)
    )


def test_the_shoulder_window_holds_exactly_its_frames_both_ends_included() -> None:
    result = shoulders_only({k: at_angle(20.0) for k in range(0, 30)})
    assert result.shoulder_frames == len(SHOULDER_OFFSETS)
    assert f"from {len(SHOULDER_OFFSETS)} of {len(SHOULDER_OFFSETS)} frames" in result.notes[0]


def test_frames_just_outside_the_shoulder_window_do_not_move_the_angle() -> None:
    bodies = {k: at_angle(20.0) for k in SHOULDER_OFFSETS}
    bodies[SHOULDER_NEAREST_FRAMES - 1] = at_angle(-60.0)
    bodies[SHOULDER_OFFSETS[-1] + 1] = at_angle(-60.0)
    result = shoulders_only(bodies)
    assert result.shoulder_angle == pytest.approx(20.0)
    assert result.shoulder_consistency == pytest.approx(1.0)


@pytest.mark.parametrize("end", ["nearest", "furthest"])
def test_a_shoulder_end_frame_float_rounding_would_drop_is_kept(end: str) -> None:
    offset = SHOULDER_OFFSETS[0] if end == "nearest" else SHOULDER_OFFSETS[-1]
    near = SETTINGS[CONFIG_KEY_SHOULDER_END]
    far = SETTINGS[CONFIG_KEY_SHOULDER_END] + SETTINGS[CONFIG_KEY_SHOULDER_WINDOW]

    def dropped(contact: int) -> bool:
        before = contact / FPS - (contact - offset) / FPS
        return not (near <= before) if end == "nearest" else not (before <= far)

    contacts = [c for c in range(30, 300) if dropped(c)]
    assert contacts, "no contact exercises the rounding; the test would prove nothing"
    for contact in contacts[:5]:
        result = stage(**{CONFIG_KEY_MIN_SHOULDER_FRAMES: 1}).extract(
            clip([obs(offset, position=short_of_net(1.0), keypoints=at_angle(20.0), contact=contact)],
                 contact=contact, frame_count=contact + 1)
        )
        assert result.shoulder_frames == 1, f"contact {contact}"


def test_the_minimum_count_of_shoulder_frames_is_enough() -> None:
    result = shoulders_only({k: at_angle(20.0) for k in SHOULDER_OFFSETS[:MIN_SHOULDER_FRAMES]})
    assert result.shoulder_angle == pytest.approx(20.0)


def test_one_frame_short_of_the_minimum_gives_no_angle_saying_why() -> None:
    usable = MIN_SHOULDER_FRAMES - 1
    result = shoulders_only({k: at_angle(20.0) for k in SHOULDER_OFFSETS[:usable]})
    assert result.shoulder_angle is None
    assert (result.shoulder_cos2, result.shoulder_sin2) == (None, None)
    assert result.shoulder_frames == usable
    assert (
        f"no shoulder orientation: {usable} of {usable} frames usable "
        f"({MIN_SHOULDER_FRAMES} needed), consistency 1.00 ({MIN_CONSISTENCY:g} needed)"
    ) in result.notes[0]


@pytest.mark.parametrize("which", ["left", "right"])
def test_a_shoulder_under_the_confidence_gate_drops_the_frame(which: str) -> None:
    low = MIN_CONFIDENCE - 0.01
    weak = (
        body((3.75, 7.0), (4.25, 7.0), left_confidence=low)
        if which == "left"
        else body((3.75, 7.0), (4.25, 7.0), right_confidence=low)
    )
    bodies = {k: at_angle(20.0) for k in SHOULDER_OFFSETS}
    bodies[SHOULDER_OFFSETS[0]] = weak
    result = shoulders_only(bodies)
    assert result.shoulder_frames == len(SHOULDER_OFFSETS) - 1
    assert result.shoulder_angle == pytest.approx(20.0)
    assert f"from {len(SHOULDER_OFFSETS) - 1} of {len(SHOULDER_OFFSETS)} frames" in result.notes[0]


def test_both_shoulders_exactly_at_the_confidence_gate_count() -> None:
    at = body((3.75, 7.0), (4.25, 7.0), MIN_CONFIDENCE, MIN_CONFIDENCE)
    result = shoulders_only({k: at for k in SHOULDER_OFFSETS})
    assert result.shoulder_frames == len(SHOULDER_OFFSETS)


def test_only_the_shoulders_confidence_matters() -> None:
    points = list(at_angle(20.0))
    for n in range(len(points)):
        if n not in (LEFT, RIGHT):
            points[n] = dataclasses.replace(points[n], confidence=0.0)
    result = shoulders_only({k: tuple(points) for k in SHOULDER_OFFSETS})
    assert result.shoulder_frames == len(SHOULDER_OFFSETS)


def test_a_frame_with_no_keypoints_is_not_usable() -> None:
    bodies: dict = {k: at_angle(20.0) for k in SHOULDER_OFFSETS}
    bodies[SHOULDER_OFFSETS[0]] = None
    result = shoulders_only(bodies)
    assert result.shoulder_frames == len(SHOULDER_OFFSETS) - 1


def test_shoulders_exactly_the_minimum_span_apart_count() -> None:
    result = shoulders_only({k: body((0.0, 0.0), (MIN_SPAN, 0.0)) for k in SHOULDER_OFFSETS})
    assert result.shoulder_frames == len(SHOULDER_OFFSETS)


def test_shoulders_closer_than_the_minimum_span_do_not_count() -> None:
    result = shoulders_only(
        {k: body((0.0, 0.0), (MIN_SPAN * 0.9, 0.0)) for k in SHOULDER_OFFSETS}
    )
    assert result.shoulder_frames == 0
    assert result.shoulder_angle is None
    assert "consistency none" in result.notes[0]
    assert result.shoulder_consistency is None


SCALING = [[0.01, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 1.0]]
"""One pixel is 1 cm across the court and 2 cm along it."""


def test_the_span_is_measured_on_the_court_not_in_the_image() -> None:
    """15 px across is 0.15 m through ``SCALING``: under the span gate, though
    15 is far over it as a number of pixels."""
    near = shoulders_only({k: body((0.0, 0.0), (15.0, 0.0)) for k in SHOULDER_OFFSETS}, SCALING)
    assert near.shoulder_frames == 0
    wide = shoulders_only({k: body((0.0, 0.0), (30.0, 0.0)) for k in SHOULDER_OFFSETS}, SCALING)
    assert wide.shoulder_frames == len(SHOULDER_OFFSETS)


def test_the_angle_is_taken_on_the_court_through_a_scaling() -> None:
    """30 px across and 15 down the image is 0.3 m by 0.3 m on the court: 45
    degrees, where the image says 26.6."""
    result = shoulders_only({k: body((0.0, 0.0), (30.0, 15.0)) for k in SHOULDER_OFFSETS}, SCALING)
    assert result.shoulder_angle == pytest.approx(45.0)


PERSPECTIVE = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.01, 0.0, 1.0]]
"""Divides by ``1 + x / 100``: (0, 100) stays put, (100, 100) lands on (50, 50)."""


def test_the_angle_is_taken_on_the_court_through_a_perspective_transform() -> None:
    """Level in the image, but on the court the line runs from (0, 100) to (50, 50):
    -45 degrees. Without the division by the third row it would read 0."""
    result = shoulders_only(
        {k: body((0.0, 100.0), (100.0, 100.0)) for k in SHOULDER_OFFSETS}, PERSPECTIVE
    )
    assert result.shoulder_angle == pytest.approx(-45.0)


def test_a_shoulder_on_the_transform_s_horizon_is_not_usable() -> None:
    """``PERSPECTIVE`` sends x = -100 to infinity."""
    bodies = {k: body((0.0, 0.0), (0.0, 1.0)) for k in SHOULDER_OFFSETS}
    bodies[SHOULDER_OFFSETS[0]] = body((-100.0, 0.0), (0.0, 0.0))
    result = shoulders_only(bodies, PERSPECTIVE)
    assert result.shoulder_frames == len(SHOULDER_OFFSETS) - 1


def test_parallel_to_the_net_is_zero_and_pointing_at_it_is_ninety() -> None:
    parallel = shoulders_only({k: body((0.0, 0.0), (1.0, 0.0)) for k in SHOULDER_OFFSETS})
    assert parallel.shoulder_angle == pytest.approx(0.0, abs=1e-9)
    towards = shoulders_only({k: body((0.0, 0.0), (0.0, 1.0)) for k in SHOULDER_OFFSETS})
    assert abs(towards.shoulder_angle) == pytest.approx(90.0)


@pytest.mark.parametrize("degrees", [-80.0, -45.0, -10.0, 0.0, 10.0, 45.0, 80.0])
def test_a_single_steady_angle_is_returned_in_minus_ninety_to_ninety(degrees: float) -> None:
    result = shoulders_only({k: at_angle(degrees) for k in SHOULDER_OFFSETS})
    assert result.shoulder_angle == pytest.approx(degrees)
    assert -90.0 <= result.shoulder_angle <= 90.0


@pytest.mark.parametrize("degrees", [-80.0, 0.0, 35.0, 80.0])
def test_left_and_right_swapped_give_the_same_answer(degrees: float) -> None:
    straight = shoulders_only({k: at_angle(degrees) for k in SHOULDER_OFFSETS})
    swapped_bodies = {}
    for n, k in enumerate(SHOULDER_OFFSETS):
        points = list(at_angle(degrees))
        if n % 2:
            points[LEFT], points[RIGHT] = points[RIGHT], points[LEFT]
        swapped_bodies[k] = tuple(points)
    swapped = shoulders_only(swapped_bodies)
    assert swapped.shoulder_angle == pytest.approx(straight.shoulder_angle)
    assert swapped.shoulder_consistency == pytest.approx(1.0)


def test_two_angles_average_as_lines() -> None:
    bodies = {k: at_angle(20.0 if n % 2 else 40.0) for n, k in enumerate(SHOULDER_OFFSETS)}
    result = shoulders_only(bodies)
    assert result.shoulder_angle == pytest.approx(30.0)
    assert result.shoulder_consistency == pytest.approx(math.cos(math.radians(20.0)))


def test_angles_either_side_of_ninety_average_to_ninety_not_zero() -> None:
    """85 and -85 are lines 10 degrees apart; their plain mean, 0, is perpendicular to both."""
    bodies = {k: at_angle(85.0 if n % 2 else -85.0) for n, k in enumerate(SHOULDER_OFFSETS)}
    result = shoulders_only(bodies)
    assert abs(result.shoulder_angle) == pytest.approx(90.0)
    assert result.shoulder_consistency == pytest.approx(math.cos(math.radians(10.0)))


def test_an_uneven_mix_across_the_wrap_lands_on_the_right_side() -> None:
    """80 and -70 are 30 degrees apart through 90; their line mean is 95, which is -85."""
    bodies = {k: at_angle(80.0 if n % 2 else -70.0) for n, k in enumerate(SHOULDER_OFFSETS)}
    result = shoulders_only(bodies)
    assert axial_difference(result.shoulder_angle, -85.0) == pytest.approx(0.0, abs=1e-9)
    assert result.shoulder_angle == pytest.approx(-85.0)


def mixed(parallel: int, perpendicular: int) -> dict[int, tuple[Keypoint, ...]]:
    offsets = SHOULDER_OFFSETS[: parallel + perpendicular]
    return {k: at_angle(0.0 if n < parallel else 90.0) for n, k in enumerate(offsets)}


def test_the_consistency_is_the_mean_doubled_vector_s_length() -> None:
    """Seven frames along the net and one across: doubled, seven at 0 and one at
    180, so the mean vector is (7 - 1) / 8 long."""
    result = shoulders_only(mixed(7, 1))
    assert result.shoulder_consistency == pytest.approx(6 / 8)
    assert result.shoulder_angle == pytest.approx(0.0, abs=1e-9)


def test_a_consistency_under_the_gate_gives_no_angle_but_is_reported() -> None:
    result = shoulders_only(mixed(3, 1))
    assert result.shoulder_angle is None
    assert result.shoulder_consistency == pytest.approx(2 / 4)
    assert result.shoulder_frames == 4
    assert f"consistency 0.50 ({MIN_CONSISTENCY:g} needed)" in result.notes[0]


def test_a_consistency_exactly_at_the_gate_is_kept() -> None:
    result = stage(**{CONFIG_KEY_MIN_CONSISTENCY: 0.75}).extract(
        clip([obs(k, position=short_of_net(1.0), keypoints=b) for k, b in mixed(7, 1).items()])
    )
    assert result.shoulder_angle == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("degrees", [0.0, 30.0, 45.0, -60.0, 89.0])
def test_cos2_and_sin2_are_the_doubled_angle_s(degrees: float) -> None:
    result = shoulders_only({k: at_angle(degrees) for k in SHOULDER_OFFSETS})
    assert result.shoulder_cos2 == pytest.approx(math.cos(math.radians(2 * degrees)))
    assert result.shoulder_sin2 == pytest.approx(math.sin(math.radians(2 * degrees)))


def test_cos2_and_sin2_agree_on_either_side_of_the_wrap() -> None:
    a = shoulders_only({k: at_angle(89.9) for k in SHOULDER_OFFSETS})
    b = shoulders_only({k: at_angle(-89.9) for k in SHOULDER_OFFSETS})
    assert a.shoulder_cos2 == pytest.approx(b.shoulder_cos2, abs=1e-3)
    assert a.shoulder_sin2 == pytest.approx(b.shoulder_sin2, abs=1e-2)


# -- a camera, for the projection claim ----------------------------------------
# CONTEXT.md section 1: the camera recovered from rally_0001's homography sits
# 39.5 m behind the near baseline and 8.13 m above the floor, focal length about
# 5600 px, looking up the court. Court x across (0 to 9), y away (0 to 18).

CAMERA = (4.5, -39.5, 8.13)
FOCAL = 5600.0
PRINCIPAL = (640.0, 360.0)
SHOULDER_HEIGHT = 1.4
HALF_SPAN = 0.2


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(a):
    length = math.sqrt(_dot(a, a))
    return tuple(x / length for x in a)


FORWARD = _unit(_sub((4.5, 9.0, 0.0), CAMERA))
RIGHTWARD = _unit(_cross(FORWARD, (0.0, 0.0, 1.0)))
DOWNWARD = _cross(FORWARD, RIGHTWARD)


def to_image(point: tuple[float, float, float]) -> tuple[float, float]:
    d = _sub(point, CAMERA)
    depth = _dot(d, FORWARD)
    return (
        PRINCIPAL[0] + FOCAL * _dot(d, RIGHTWARD) / depth,
        PRINCIPAL[1] + FOCAL * _dot(d, DOWNWARD) / depth,
    )


def floor_to_image_matrix() -> list[list[float]]:
    """K [r1 r2 t] for the plane z = 0."""
    rows = (RIGHTWARD, DOWNWARD, FORWARD)
    t = [-_dot(r, CAMERA) for r in rows]
    extrinsic = [[rows[i][0], rows[i][1], t[i]] for i in range(3)]
    k = [[FOCAL, 0.0, PRINCIPAL[0]], [0.0, FOCAL, PRINCIPAL[1]], [0.0, 0.0, 1.0]]
    return [[sum(k[i][m] * extrinsic[m][j] for m in range(3)) for j in range(3)] for i in range(3)]


def inverse(m: list[list[float]]) -> list[list[float]]:
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    adj = [
        [e * i - f * h, c * h - b * i, b * f - c * e],
        [f * g - d * i, a * i - c * g, c * d - a * f],
        [d * h - e * g, b * g - a * h, a * e - b * d],
    ]
    return [[value / det for value in row] for row in adj]


IMAGE_TO_COURT = inverse(floor_to_image_matrix())


def to_floor_along_ray(point: tuple[float, float, float]) -> tuple[float, float]:
    """Where the camera's ray through ``point`` meets the floor."""
    scale = CAMERA[2] / (CAMERA[2] - point[2])
    return (CAMERA[0] + (point[0] - CAMERA[0]) * scale, CAMERA[1] + (point[1] - CAMERA[1]) * scale)


def shoulders_3d(centre, degrees, left_raise=0.0):
    dx = HALF_SPAN * math.cos(math.radians(degrees))
    dy = HALF_SPAN * math.sin(math.radians(degrees))
    left = (centre[0] + dx, centre[1] + dy, SHOULDER_HEIGHT + left_raise)
    right = (centre[0] - dx, centre[1] - dy, SHOULDER_HEIGHT)
    return left, right


BOTH_WINDOWS = tuple(sorted(set(DISTANCE_OFFSETS) | set(SHOULDER_OFFSETS)))


def filmed(centre, degrees, left_raise=0.0, analysed=CourtSide.NEAR) -> FeatureResult:
    left, right = shoulders_3d(centre, degrees, left_raise)
    keypoints = body(to_image(left), to_image(right))
    feet = Point(x=centre[0], y=centre[1])
    return stage().extract(
        clip([obs(k, position=feet, keypoints=keypoints) for k in BOTH_WINDOWS],
             transform=IMAGE_TO_COURT, analysed=analysed)
    )


def test_the_camera_s_floor_map_returns_floor_points() -> None:
    """The helper itself: a floor point filmed and mapped back lands where it was."""
    m = IMAGE_TO_COURT
    for floor in [(0.0, 0.0), (9.0, 18.0), (3.0, 8.0)]:
        u, v = to_image((floor[0], floor[1], 0.0))
        w = m[2][0] * u + m[2][1] * v + m[2][2]
        back = ((m[0][0] * u + m[0][1] * v + m[0][2]) / w, (m[1][0] * u + m[1][1] * v + m[1][2]) / w)
        assert back == (pytest.approx(floor[0], abs=1e-6), pytest.approx(floor[1], abs=1e-6))


@pytest.mark.parametrize("degrees", [0.0, 25.0, 60.0, 89.0, -40.0])
@pytest.mark.parametrize("centre", [(4.5, 8.0), (2.0, 6.5), (7.0, 3.0)])
def test_level_shoulders_filmed_from_above_give_their_true_angle(centre, degrees) -> None:
    """The docstring's claim: through the floor map, level shoulders keep their direction."""
    result = filmed(centre, degrees)
    assert axial_difference(result.shoulder_angle, degrees) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("degrees", [0.0, 25.0, 60.0, -40.0])
def test_a_far_side_setter_half_turned_gives_the_same_angle(degrees: float) -> None:
    """The far team's frame is ours turned half round: (x, y) -> (9 - x, 18 - y)
    and his body faces the other way. A line's angle does not change."""
    near = filmed((3.0, 7.5), degrees)
    far = filmed((9.0 - 3.0, 18.0 - 7.5), degrees + 180.0, analysed=CourtSide.FAR)
    assert far.is_resolved and near.is_resolved
    assert far.shoulder_angle == pytest.approx(near.shoulder_angle, abs=1e-6)
    assert far.net_distance == pytest.approx(near.net_distance)


def test_unlevel_shoulders_read_turned_and_the_stage_does_not_correct_it() -> None:
    """The docstring: a height difference is magnified into depth and is not
    corrected. Five centimetres on a setter square to the net at the net: the
    stage reads the line through the two shoulders' floor shadows from the
    camera, which is well off parallel."""
    centre = (4.5, 8.5)
    left, right = shoulders_3d(centre, 0.0, left_raise=0.05)
    shadow_left, shadow_right = to_floor_along_ray(left), to_floor_along_ray(right)
    expected = math.degrees(
        math.atan2(shadow_left[1] - shadow_right[1], shadow_left[0] - shadow_right[0])
    )
    result = filmed(centre, 0.0, left_raise=0.05)
    assert axial_difference(result.shoulder_angle, expected) == pytest.approx(0.0, abs=1e-6)
    assert abs(result.shoulder_angle) > 30.0


# =============================================================================
# 6. Each feature on its own, and the reporting
# =============================================================================


def test_a_net_distance_alone_resolves_and_the_note_says_why_there_is_no_angle() -> None:
    result = stage().extract(
        clip([obs(k, position=short_of_net(1.0)) for k in DISTANCE_OFFSETS])
    )
    assert result.is_resolved
    assert result.net_distance == pytest.approx(1.0)
    assert result.shoulder_angle is None
    assert "no shoulder orientation" in result.notes[0]
    assert "net distance 1.00 m short of the net" in result.notes[0]


def test_a_shoulder_angle_alone_resolves_and_the_note_says_why_there_is_no_distance() -> None:
    result = shoulders_only({k: at_angle(20.0) for k in SHOULDER_OFFSETS[: MIN_SHOULDER_FRAMES + 1]})
    # the shoulder offsets nearest the contact lie outside the distance window
    assert result.is_resolved
    assert result.net_distance is None
    assert result.shoulder_angle == pytest.approx(20.0)
    assert "no net distance" in result.notes[0]
    assert "shoulder line +20.0 degrees from the net" in result.notes[0]


def test_no_calibration_still_measures_the_distance_and_says_why_no_angle() -> None:
    result = stage().extract(clip(standard(), transform=None))
    assert result.is_resolved
    assert result.net_distance == pytest.approx(1.2)
    assert result.shoulder_angle is None
    assert (result.shoulder_frames, result.shoulder_consistency) == (0, None)
    assert result.notes[0].endswith("no shoulder orientation: the clip has no calibration")


def test_no_calibration_and_no_distance_is_unresolved() -> None:
    result = stage().extract(clip(standard(contact=CONTACT)[:1], transform=None))
    assert not result.is_resolved


def test_too_few_shoulder_frames_still_report_their_consistency() -> None:
    result = shoulders_only({k: at_angle(20.0) for k in SHOULDER_OFFSETS[:1]})
    assert result.shoulder_angle is None
    assert result.shoulder_consistency == pytest.approx(1.0)
    assert result.shoulder_frames == 1


# =============================================================================
# The CLI
# =============================================================================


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


SUMMARY_KEYS = {
    "isResolved", "setterTrack", "netDistance", "lateralPosition", "distanceFrames",
    "positionWindow", "shoulderAngle",
    "shoulderCos2", "shoulderSin2", "shoulderFrames", "shoulderConsistency", "notes",
}


def test_the_cli_prints_both_features_and_exits_zero(tmp_path: Path, config_file: Path, capsys) -> None:
    source = write_dataset(clip(standard(angle=30.0, distance=1.2)), tmp_path / "in.json")
    assert main([str(source), "--config", str(config_file)]) == EXIT_RESOLVED
    summary = json.loads(capsys.readouterr().out)
    assert set(summary) == SUMMARY_KEYS
    assert summary["isResolved"] is True
    assert summary["setterTrack"] == SETTER
    assert summary["netDistance"] == pytest.approx(1.2)
    assert summary["lateralPosition"] == pytest.approx(short_of_net(1.2).x)
    assert summary["distanceFrames"] == len(DISTANCE_OFFSETS)
    assert summary["positionWindow"] == "regular"
    assert summary["shoulderAngle"] == pytest.approx(30.0)
    assert summary["shoulderCos2"] == pytest.approx(math.cos(math.radians(60.0)))
    assert summary["shoulderSin2"] == pytest.approx(math.sin(math.radians(60.0)))
    assert summary["shoulderFrames"] == len(SHOULDER_OFFSETS)
    assert summary["shoulderConsistency"] == pytest.approx(1.0)
    assert summary["notes"][0].startswith(f"setter track {SETTER}: net distance 1.20 m")


def _camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(part.capitalize() for part in rest)


def test_describe_has_a_key_for_every_field_of_the_result() -> None:
    """A field added to ``FeatureResult`` and left out of the CLI's summary fails here."""
    summary = describe(stage().extract(clip(standard())))
    assert {_camel(f.name) for f in dataclasses.fields(FeatureResult)} == set(summary)


@pytest.mark.parametrize("window", ["regular", "early", None])
def test_describe_gives_the_position_window(window: Optional[str]) -> None:
    if window == "regular":
        observations = [obs(k, position=short_of_net(1.0)) for k in DISTANCE_OFFSETS]
    elif window == "early":
        observations = [obs(k, position=short_of_net(1.0)) for k in EARLY_OFFSETS]
    else:
        observations = [obs(k, position=short_of_net(1.0)) for k in EARLY_OFFSETS[:1]]
    result = stage().extract(clip(observations))
    assert result.position_window == window
    assert describe(result)["positionWindow"] == window


def test_describe_holds_every_field_of_the_result() -> None:
    result = stage().extract(clip(standard()))
    summary = describe(result)
    assert summary["netDistance"] == result.net_distance
    assert summary["lateralPosition"] == result.lateral_position
    assert summary["shoulderAngle"] == result.shoulder_angle
    assert summary["notes"] == list(result.notes)


def test_the_cli_exits_two_when_neither_feature_is_measured(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(clip(standard(), contact=None), tmp_path / "in.json")
    assert main([str(source), "--config", str(config_file)]) == EXIT_UNRESOLVED
    summary = json.loads(capsys.readouterr().out)
    assert summary["isResolved"] is False
    assert summary["notes"][0].startswith("no set contact")


def test_the_cli_writes_the_printed_summary_to_output(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(clip(standard()), tmp_path / "in.json")
    target = tmp_path / "new" / "dir" / "summary.json"
    assert main([str(source), "--config", str(config_file), "--output", str(target)]) == EXIT_RESOLVED
    printed = capsys.readouterr().out
    assert json.loads(target.read_text()) == json.loads(printed)


def test_the_cli_writes_nothing_back_to_the_dataset(tmp_path: Path, config_file: Path) -> None:
    source = write_dataset(clip(standard()), tmp_path / "in.json")
    before = source.read_bytes()
    main([str(source), "--config", str(config_file)])
    assert source.read_bytes() == before


def test_the_cli_fails_on_a_missing_file(tmp_path: Path, config_file: Path, capsys) -> None:
    assert main([str(tmp_path / "absent.json"), "--config", str(config_file)]) == EXIT_FAILED
    assert "absent.json" in capsys.readouterr().err


def test_the_cli_fails_on_a_file_that_is_not_json(tmp_path: Path, config_file: Path, capsys) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json")
    assert main([str(path), "--config", str(config_file)]) == EXIT_FAILED
    assert capsys.readouterr().err.startswith("error: ")


@pytest.mark.parametrize("key", KEYS)
def test_the_cli_fails_when_the_config_lacks_a_key(tmp_path: Path, capsys, key: str) -> None:
    config_path = write_config(
        tmp_path / "partial.yaml", {k: v for k, v in SETTINGS.items() if k != key}
    )
    source = write_dataset(clip(standard()), tmp_path / "in.json")
    assert main([str(source), "--config", str(config_path)]) == EXIT_FAILED
    assert f"{key} is not available" in capsys.readouterr().err


def test_the_cli_fails_on_a_missing_config_file(tmp_path: Path, capsys) -> None:
    source = write_dataset(clip(standard()), tmp_path / "in.json")
    assert main([str(source), "--config", str(tmp_path / "nowhere.yaml")]) == EXIT_FAILED
    assert "nowhere.yaml" in capsys.readouterr().err


def test_the_cli_fails_on_a_dataset_with_no_analysed_team(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(clip(standard(), analysed=None), tmp_path / "in.json")
    target = tmp_path / "summary.json"
    assert main([str(source), "--config", str(config_file), "--output", str(target)]) == EXIT_FAILED
    assert "no team marked as analysed" in capsys.readouterr().err
    assert not target.exists()


def test_the_cli_runs_on_the_shipped_config_by_default(tmp_path: Path, capsys) -> None:
    source = write_dataset(clip(standard()), tmp_path / "in.json")
    assert main([str(source)]) == EXIT_RESOLVED
    assert json.loads(capsys.readouterr().out)["isResolved"] is True
