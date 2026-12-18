"""
Tests for FR-32, the setter's pose before the set (``src/detect/pose.py``).

The stage reads FR-10's setter and FR-30's set contact from a dataset, takes
the frames within ``pose.window_seconds`` up to and including the contact, and
on each one keeps the single pose whose box overlaps the setter's box at least
``pose.min_box_overlap`` by intersection over union. These tests feed it
synthetic datasets and a stub ``PoseFinder`` that answers per image; the images
are plain strings. No model, no weights, no video and no OpenCV (NFR-R8).

The YOLO seam and the frame reader are never imported at module level: the CLI
tests replace both in ``sys.modules`` through a fixture, and ``YoloPose``'s
parsing is reached through a fixture with a fake model injected, which needs
no ultralytics because the seam imports it only to load weights.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import sys
import types
from pathlib import Path
from typing import Any, Optional, Sequence

import pytest

from src.dataset.io import read_dataset, write_dataset
from src.dataset.schema import (
    KEYPOINT_NAMES,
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
from src.detect.cli import EXIT_EMPTY, EXIT_FAILED, EXIT_FOUND, describe_pose, main
from src.detect.pose import (
    CONFIG_KEY_MIN_CONFIDENCE,
    CONFIG_KEY_MIN_OVERLAP,
    CONFIG_KEY_WINDOW,
    PoseError,
    PoseResult,
    SetterPose,
    apply_pose,
)

# -- settings and fixtures ------------------------------------------------------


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

WINDOW_SECONDS = 1.0
MIN_CONFIDENCE = 0.25
MIN_OVERLAP = 0.5
SETTINGS = {
    CONFIG_KEY_WINDOW: WINDOW_SECONDS,
    CONFIG_KEY_MIN_CONFIDENCE: MIN_CONFIDENCE,
    CONFIG_KEY_MIN_OVERLAP: MIN_OVERLAP,
}
KEYS = tuple(SETTINGS)
BOUNDED_KEYS = (CONFIG_KEY_MIN_CONFIDENCE, CONFIG_KEY_MIN_OVERLAP)
"""The two keys that are fractions; the window is a time and has no ceiling."""

SETTER = 11
OTHER = 4
FAR_PLAYER = 20
SETTER_BOX = Rect(x=400.0, y=200.0, width=100.0, height=200.0)
ELSEWHERE = Rect(x=900.0, y=200.0, width=100.0, height=200.0)
"""A box sharing no pixel with ``SETTER_BOX``."""

WINDOW_FRAMES = round(WINDOW_SECONDS * FPS)
"""Frames per window length at ``FPS``; exact for these two values."""
CONTACT = WINDOW_FRAMES + 10
"""A contact far enough in that the whole window lies inside the clip."""


def stage(**changes: object) -> SetterPose:
    return SetterPose(StubConfig({**SETTINGS, **changes}))


def image(index: int) -> str:
    return f"image-{index}"


def points(offset: float) -> list[tuple[float, float, float]]:
    """Seventeen distinct (x, y, confidence) triples, so a swap or a reorder shows."""
    return [
        (offset + number, offset + 2.0 * number, 0.5 + number / 100.0)
        for number in range(len(KEYPOINT_NAMES))
    ]


def as_keypoints(triples: Sequence[tuple[float, float, float]]) -> tuple[Keypoint, ...]:
    return tuple(Keypoint(x=x, y=y, confidence=c) for x, y, c in triples)


def pose(box: Rect, confidence: float = 0.9, offset: float = 0.0) -> tuple:
    return (box, confidence, points(offset))


def observation(frame: int, track: Optional[int], box: Rect = SETTER_BOX, keypoints=None):
    return PlayerObservation(
        frame_index=frame,
        track_id=track,
        bounding_box=box,
        court_position=Point(x=4.0, y=7.0),
        keypoints=keypoints,
    )


def clip(
    *,
    frame_count: int = CONTACT + 10,
    contact: Optional[int] = CONTACT,
    setter_frames: Optional[Sequence[int]] = None,
    players: Optional[list[Player]] = None,
    teams: Optional[list[Team]] = None,
    extra: Sequence[PlayerObservation] = (),
    timestamps: Optional[Sequence[float]] = None,
) -> Dataset:
    """A clip with the setter (track ``SETTER``) boxed at ``SETTER_BOX`` on ``setter_frames``.

    By default he is seen on every frame of the clip, so a window's frames are
    exactly the frames needed.
    """
    stamps = (
        list(timestamps) if timestamps is not None else [i / FPS for i in range(frame_count)]
    )
    frames = [Frame(index=i, timestamp=t) for i, t in enumerate(stamps)]
    seen = range(len(frames)) if setter_frames is None else setter_frames
    return Dataset(
        clip=ClipMetadata(
            id="pose-test", source_file="synthetic", duration=len(frames) / FPS,
            frame_rate=FPS, resolution=Size(width=1280, height=720),
        ),
        calibration=None,
        frames=frames,
        observations=[observation(i, SETTER) for i in seen] + list(extra),
        players=(
            players
            if players is not None
            else [
                Player(track_id=SETTER, team=CourtSide.NEAR, role=PlayerRole.SETTER),
                Player(track_id=OTHER, team=CourtSide.NEAR, role=PlayerRole.UNKNOWN),
                Player(track_id=FAR_PLAYER, team=CourtSide.FAR, role=None),
            ]
        ),
        teams=(
            teams
            if teams is not None
            else [
                Team(side=CourtSide.NEAR, is_analysed=True),
                Team(side=CourtSide.FAR, is_analysed=False),
            ]
        ),
        set_contact=contact,
        setter_touched=None if contact is None else True,
    )


def expected_window(dataset: Dataset, seconds: float = WINDOW_SECONDS) -> list[int]:
    """The window as the docstring states it, in exact arithmetic on the frame times.

    Frames at ``index / FPS`` are compared as fractions of the frame rate, so the
    answer does not depend on the float rounding the stage has to work around.
    """
    from fractions import Fraction

    contact = dataset.set_contact
    return [
        frame.index
        for frame in dataset.frames
        if 0 <= Fraction(contact - frame.index) / Fraction(FPS) <= Fraction(seconds)
    ]


class Finder:
    """A ``PoseFinder`` answering from ``per_image``; records every image asked about."""

    def __init__(self, per_image: Optional[dict[str, list]] = None, default: Optional[list] = None):
        self.per_image = dict(per_image or {})
        self.default = default
        self.asked: list[str] = []

    def poses(self, picture: Any) -> list:
        self.asked.append(picture)
        if picture in self.per_image:
            return self.per_image[picture]
        return [] if self.default is None else self.default


def images_for(frames: Sequence[int]) -> dict[int, str]:
    return {index: image(index) for index in frames}


def measure(dataset: Dataset, finder: Finder, sp: Optional[SetterPose] = None) -> PoseResult:
    sp = sp or stage()
    return sp.measure(dataset, images_for(sp.frames_needed(dataset)), finder)


def only_setter_pose() -> Finder:
    """A finder that places the setter's own pose, exactly on his box, in every image."""
    return Finder(default=[pose(SETTER_BOX)])


# -- 1. Construction --------------------------------------------------------------


def test_the_stage_builds_from_the_three_keys() -> None:
    assert stage().min_confidence == MIN_CONFIDENCE


@pytest.mark.parametrize("key", KEYS)
def test_an_unset_key_fails_when_the_stage_is_built_naming_it(key: str) -> None:
    values = {k: v for k, v in SETTINGS.items() if k != key}
    with pytest.raises(PoseError, match=re.escape(f"{key} is not available")):
        SetterPose(StubConfig(values))


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("bad", [True, False, "0.5", None, [0.5]], ids=repr)
def test_a_key_that_is_not_a_number_is_refused_naming_it(key: str, bad: object) -> None:
    with pytest.raises(PoseError, match=re.escape(f"{key} must be a number, got {bad!r}")):
        stage(**{key: bad})


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("bad", [0, 0.0, -0.1, math.nan, math.inf, -math.inf], ids=repr)
def test_a_key_that_is_not_positive_and_finite_is_refused_naming_it(key: str, bad: float) -> None:
    with pytest.raises(PoseError, match=re.escape(f"{key} must be a positive number")):
        stage(**{key: bad})


@pytest.mark.parametrize("key", BOUNDED_KEYS)
def test_a_fraction_above_one_is_refused_naming_its_bound(key: str) -> None:
    with pytest.raises(PoseError, match=re.escape(f"{key} must be a positive number and at most 1")):
        stage(**{key: 1.01})


@pytest.mark.parametrize("key", BOUNDED_KEYS)
def test_a_fraction_of_exactly_one_is_accepted(key: str) -> None:
    stage(**{key: 1.0})


def test_a_window_longer_than_a_second_is_accepted() -> None:
    """The window is a time, not a fraction, so it has no ceiling of one."""
    stage(**{CONFIG_KEY_WINDOW: 2.5})


def test_a_whole_number_is_read_as_a_float() -> None:
    sp = stage(**{CONFIG_KEY_MIN_CONFIDENCE: 1})
    assert sp.min_confidence == 1.0
    assert isinstance(sp.min_confidence, float)


# -- 2. Wiring raises; footage reports --------------------------------------------


def test_a_dataset_with_no_analysed_team_raises_from_measure() -> None:
    dataset = clip(teams=[Team(side=CourtSide.NEAR, is_analysed=False)])
    with pytest.raises(PoseError, match="no team marked as analysed; team separation must run"):
        stage().measure(dataset, {}, Finder())


def test_a_dataset_with_no_analysed_team_raises_from_frames_needed() -> None:
    dataset = clip(teams=[])
    with pytest.raises(PoseError, match="no team marked as analysed"):
        stage().frames_needed(dataset)


def test_a_missing_image_for_a_needed_frame_raises_naming_the_frame() -> None:
    dataset = clip()
    needed = stage().frames_needed(dataset)
    images = images_for(needed[1:])
    with pytest.raises(PoseError, match=rf"no image was given for frame {needed[0]}\b"):
        stage().measure(dataset, images, only_setter_pose())


def test_a_pose_with_the_wrong_number_of_keypoints_raises_naming_both_counts() -> None:
    short = (SETTER_BOX, 0.9, points(0.0)[:-1])
    with pytest.raises(
        PoseError,
        match=rf"returned {len(KEYPOINT_NAMES) - 1} keypoints in frame \d+; "
        rf"the schema holds {len(KEYPOINT_NAMES)}",
    ):
        measure(clip(), Finder(default=[short]))


def test_no_set_contact_reports_unresolved_rather_than_raising() -> None:
    result = measure(clip(contact=None), only_setter_pose())
    assert not result.is_resolved
    assert result.notes == (
        "no set contact: FR-30 has not run, found no setter contact or could not decide",
    )
    assert result.window == ()
    assert result.setter_track is None
    assert result.coverage == 0.0


@pytest.mark.parametrize("count", [0, 2])
def test_anything_but_one_analysed_side_setter_reports_unresolved_naming_the_count(
    count: int,
) -> None:
    players = [
        Player(track_id=100 + n, team=CourtSide.NEAR, role=PlayerRole.SETTER) for n in range(count)
    ]
    result = measure(clip(players=players), only_setter_pose())
    assert not result.is_resolved
    assert len(result.notes) == 1
    assert result.notes[0].startswith(f"{count} analysed-side tracks are marked SETTER")
    assert "FR-10 names exactly one" in result.notes[0]


def test_a_setter_on_the_far_side_is_not_the_analysed_team_s_setter() -> None:
    players = [
        Player(track_id=SETTER, team=CourtSide.FAR, role=PlayerRole.SETTER),
    ]
    result = measure(clip(players=players), only_setter_pose())
    assert not result.is_resolved
    assert result.notes[0].startswith("0 analysed-side tracks are marked SETTER")


def test_a_far_side_setter_beside_the_near_one_does_not_make_two() -> None:
    players = [
        Player(track_id=SETTER, team=CourtSide.NEAR, role=PlayerRole.SETTER),
        Player(track_id=FAR_PLAYER, team=CourtSide.FAR, role=PlayerRole.SETTER),
    ]
    assert measure(clip(players=players), only_setter_pose()).is_resolved


def test_a_set_contact_outside_the_clip_reports_unresolved_naming_it() -> None:
    dataset = clip(frame_count=CONTACT, contact=CONTACT + 5)
    result = measure(dataset, only_setter_pose())
    assert not result.is_resolved
    assert result.notes == (f"set contact frame {CONTACT + 5} is not in this clip",)


def test_a_setter_never_boxed_in_the_window_reports_unresolved_with_the_window() -> None:
    dataset = clip(setter_frames=[CONTACT + 1, CONTACT + 2])
    result = measure(dataset, only_setter_pose())
    assert not result.is_resolved
    assert result.setter_track == SETTER
    assert list(result.window) == expected_window(dataset)
    assert result.coverage == 0.0
    assert f"{len(result.window)} without his box" in result.notes[0]


@pytest.mark.parametrize(
    "build",
    [
        lambda: clip(contact=None),
        lambda: clip(players=[]),
        lambda: clip(frame_count=CONTACT, contact=CONTACT + 5),
    ],
    ids=["no-contact", "no-setter", "contact-outside"],
)
def test_frames_needed_is_empty_when_the_stage_cannot_run(build) -> None:
    assert stage().frames_needed(build()) == ()


def test_unresolved_before_measuring_asks_the_finder_nothing() -> None:
    finder = only_setter_pose()
    stage().measure(clip(contact=None), {}, finder)
    assert finder.asked == []


# -- 3. The ordinary case ---------------------------------------------------------


def test_one_frame_one_pose_on_the_setter_s_box_is_measured() -> None:
    dataset = clip(frame_count=1, contact=0)
    result = measure(dataset, Finder({image(0): [pose(SETTER_BOX, offset=7.0)]}))
    assert result.is_resolved
    assert result.setter_track == SETTER
    assert result.window == (0,)
    assert dict(result.poses) == {0: as_keypoints(points(7.0))}
    assert result.coverage == 1.0


def test_every_frame_of_the_window_is_measured_when_the_setter_is_always_found() -> None:
    dataset = clip()
    result = measure(dataset, only_setter_pose())
    assert list(result.window) == expected_window(dataset)
    assert sorted(result.poses) == list(result.window)
    assert result.coverage == 1.0


def test_the_keypoints_keep_the_model_s_order_and_values_as_floats() -> None:
    integer_points = [(n, 2 * n, 1) for n in range(len(KEYPOINT_NAMES))]
    dataset = clip(frame_count=1, contact=0)
    result = measure(dataset, Finder({image(0): [(SETTER_BOX, 0.9, integer_points)]}))
    kept = result.poses[0]
    assert [(p.x, p.y, p.confidence) for p in kept] == [
        (float(x), float(y), float(c)) for x, y, c in integer_points
    ]
    assert all(isinstance(value, float) for p in kept for value in (p.x, p.y, p.confidence))


# -- 4. The window ------------------------------------------------------------------


def test_the_window_ends_at_the_contact_and_includes_it() -> None:
    dataset = clip()
    window = measure(dataset, only_setter_pose()).window
    assert window[-1] == CONTACT


def test_nothing_after_the_contact_is_in_the_window_or_asked_for() -> None:
    dataset = clip(frame_count=CONTACT + 20)
    finder = only_setter_pose()
    result = measure(dataset, finder)
    assert max(result.window) == CONTACT
    assert all(int(asked.split("-")[1]) <= CONTACT for asked in finder.asked)


def test_the_window_is_every_frame_within_its_length_before_the_contact() -> None:
    dataset = clip()
    window = list(measure(dataset, only_setter_pose()).window)
    assert window == expected_window(dataset)
    assert window[0] == CONTACT - WINDOW_FRAMES
    assert CONTACT - WINDOW_FRAMES - 1 not in window


def test_the_window_s_first_frame_is_kept_where_float_rounding_would_lose_it() -> None:
    """At 30 fps, ``c/30 - (c-30)/30`` comes out just above 1.0 for some ``c``."""
    contacts = [
        c for c in range(WINDOW_FRAMES, 400)
        if c / FPS - (c - WINDOW_FRAMES) / FPS > WINDOW_SECONDS
    ]
    assert contacts, "precondition: some contact frame rounds the window start out"
    contact = contacts[0]
    dataset = clip(frame_count=contact + 5, contact=contact)
    window = measure(dataset, only_setter_pose()).window
    assert window[0] == contact - WINDOW_FRAMES
    assert list(window) == expected_window(dataset)


def test_the_window_comes_from_the_timestamps_not_from_frame_counts() -> None:
    """Frames bunched in time: more frames than ``seconds * fps`` fall within the window."""
    stamps = [i / (2 * FPS) for i in range(CONTACT + 1)]
    dataset = clip(frame_count=CONTACT + 1, timestamps=stamps)
    window = measure(dataset, only_setter_pose()).window
    assert window[-1] == CONTACT
    assert len(window) == CONTACT + 1, "every frame is within one second at double the rate"


def test_a_shorter_window_holds_fewer_frames() -> None:
    dataset = clip()
    half = stage(**{CONFIG_KEY_WINDOW: WINDOW_SECONDS / 2})
    window = list(measure(dataset, only_setter_pose(), half).window)
    assert window == expected_window(dataset, WINDOW_SECONDS / 2)


def test_a_contact_near_the_clip_s_start_has_a_window_cut_at_frame_zero() -> None:
    dataset = clip(contact=3)
    assert measure(dataset, only_setter_pose()).window == (0, 1, 2, 3)


def test_frames_needed_are_the_window_s_frames_where_the_setter_has_a_box_in_order() -> None:
    seen = [CONTACT - 5, CONTACT - 20, CONTACT, CONTACT + 3, 1]
    dataset = clip(setter_frames=seen)
    window = set(expected_window(dataset))
    assert stage().frames_needed(dataset) == tuple(sorted(f for f in seen if f in window))


def test_the_finder_is_asked_only_about_frames_where_the_setter_has_a_box() -> None:
    seen = [CONTACT - 4, CONTACT - 2, CONTACT]
    finder = only_setter_pose()
    measure(clip(setter_frames=seen), finder)
    assert finder.asked == [image(f) for f in seen]


# -- 5. Which pose is the setter's --------------------------------------------------


@pytest.mark.parametrize("decoy_first", [True, False], ids=["decoy-first", "decoy-last"])
def test_the_setter_s_pose_is_chosen_by_overlap_not_by_order_or_confidence(
    decoy_first: bool,
) -> None:
    setter_pose = pose(SETTER_BOX, confidence=MIN_CONFIDENCE, offset=1.0)
    decoy = pose(ELSEWHERE, confidence=0.99, offset=500.0)
    found = [decoy, setter_pose] if decoy_first else [setter_pose, decoy]
    result = measure(clip(frame_count=1, contact=0), Finder({image(0): found}))
    assert result.poses[0] == as_keypoints(points(1.0))


def test_two_poses_over_the_threshold_leave_the_frame_unmeasured_even_with_a_clear_best() -> None:
    """No margin decides between two: 0.95 against 0.5 is still two poses on his box."""
    near_exact = Rect(x=SETTER_BOX.x, y=SETTER_BOX.y, width=SETTER_BOX.width, height=SETTER_BOX.height * 0.95)
    half = Rect(x=SETTER_BOX.x, y=SETTER_BOX.y, width=SETTER_BOX.width, height=SETTER_BOX.height * 0.5)
    dataset = clip(frame_count=1, contact=0)
    result = measure(dataset, Finder({image(0): [pose(near_exact), pose(half, offset=99.0)]}))
    assert not result.is_resolved
    assert result.poses == {}
    assert result.notes[0].endswith("1 with more than one")


def test_a_second_pose_just_under_the_threshold_does_not_make_the_frame_ambiguous() -> None:
    under = Rect(x=SETTER_BOX.x, y=SETTER_BOX.y, width=SETTER_BOX.width, height=SETTER_BOX.height * 0.49)
    result = measure(
        clip(frame_count=1, contact=0),
        Finder({image(0): [pose(under, offset=99.0), pose(SETTER_BOX, offset=3.0)]}),
    )
    assert result.poses[0] == as_keypoints(points(3.0))


def test_a_pose_overlapping_exactly_the_threshold_counts() -> None:
    """Half the setter's box, inside it: intersection over union is exactly one half."""
    half = Rect(x=SETTER_BOX.x, y=SETTER_BOX.y, width=SETTER_BOX.width, height=SETTER_BOX.height / 2)
    assert MIN_OVERLAP == 0.5, "the box above is built for this threshold"
    result = measure(clip(frame_count=1, contact=0), Finder({image(0): [pose(half)]}))
    assert result.is_resolved


def test_a_pose_just_under_the_overlap_threshold_leaves_the_frame_unmatched() -> None:
    under = Rect(x=SETTER_BOX.x, y=SETTER_BOX.y, width=SETTER_BOX.width, height=SETTER_BOX.height * 0.49)
    result = measure(clip(frame_count=1, contact=0), Finder({image(0): [pose(under)]}))
    assert not result.is_resolved
    assert "1 with no pose overlapping it" in result.notes[0]


def test_overlap_is_intersection_over_union_not_coverage_of_the_setter_s_box() -> None:
    """A pose box four times his area, containing him whole, covers all of his box
    but overlaps it one quarter by intersection over union."""
    around = Rect(
        x=SETTER_BOX.x - SETTER_BOX.width / 2, y=SETTER_BOX.y - SETTER_BOX.height / 2,
        width=SETTER_BOX.width * 2, height=SETTER_BOX.height * 2,
    )
    result = measure(clip(frame_count=1, contact=0), Finder({image(0): [pose(around)]}))
    assert not result.is_resolved


def test_overlap_is_not_coverage_of_the_pose_s_box_either() -> None:
    """A small pose box wholly inside his box: all of it is his, a quarter of the union."""
    inside = Rect(
        x=SETTER_BOX.x + SETTER_BOX.width / 4, y=SETTER_BOX.y + SETTER_BOX.height / 4,
        width=SETTER_BOX.width / 2, height=SETTER_BOX.height / 2,
    )
    result = measure(clip(frame_count=1, contact=0), Finder({image(0): [pose(inside)]}))
    assert not result.is_resolved


def test_a_pose_box_that_only_touches_the_setter_s_box_does_not_overlap_it() -> None:
    touching = Rect(x=SETTER_BOX.x + SETTER_BOX.width, y=SETTER_BOX.y, width=50.0, height=SETTER_BOX.height)
    sp = stage(**{CONFIG_KEY_MIN_OVERLAP: 1e-9})
    result = measure(clip(frame_count=1, contact=0), Finder({image(0): [pose(touching)]}), sp)
    assert not result.is_resolved


def test_a_pose_under_the_minimum_confidence_is_ignored_even_if_it_fits_the_box() -> None:
    low = pose(SETTER_BOX, confidence=MIN_CONFIDENCE * 0.99)
    result = measure(clip(frame_count=1, contact=0), Finder({image(0): [low]}))
    assert not result.is_resolved
    assert "1 with no pose overlapping it" in result.notes[0]


def test_a_pose_at_exactly_the_minimum_confidence_is_considered() -> None:
    result = measure(
        clip(frame_count=1, contact=0), Finder({image(0): [pose(SETTER_BOX, confidence=MIN_CONFIDENCE)]})
    )
    assert result.is_resolved


def test_an_ignored_low_confidence_pose_does_not_make_the_frame_ambiguous() -> None:
    found = [pose(SETTER_BOX, confidence=MIN_CONFIDENCE / 2, offset=50.0), pose(SETTER_BOX, offset=2.0)]
    result = measure(clip(frame_count=1, contact=0), Finder({image(0): found}))
    assert result.poses[0] == as_keypoints(points(2.0))


def test_an_ignored_pose_is_not_checked_for_its_keypoint_count() -> None:
    low_and_short = (ELSEWHERE, MIN_CONFIDENCE / 2, points(0.0)[:3])
    result = measure(
        clip(frame_count=1, contact=0), Finder({image(0): [low_and_short, pose(SETTER_BOX)]})
    )
    assert result.is_resolved


def test_the_setter_s_box_of_each_frame_is_used_not_one_box_for_the_window() -> None:
    """He moves: frame 0's pose fits frame 0's box, frame 1's fits frame 1's."""
    moved = Rect(x=ELSEWHERE.x, y=ELSEWHERE.y, width=SETTER_BOX.width, height=SETTER_BOX.height)
    dataset = clip(frame_count=2, contact=1, setter_frames=[])
    dataset.observations = [observation(0, SETTER, SETTER_BOX), observation(1, SETTER, moved)]
    finder = Finder({image(0): [pose(SETTER_BOX, offset=0.0)], image(1): [pose(moved, offset=10.0)]})
    result = measure(dataset, finder)
    assert dict(result.poses) == {0: as_keypoints(points(0.0)), 1: as_keypoints(points(10.0))}


# -- 6. What it does not do -------------------------------------------------------


def test_another_player_s_box_is_never_the_one_matched() -> None:
    """Another near-side player boxed exactly where a pose is: still not the setter's.

    His observation comes after the setter's, so a box lookup that ignored the
    track would end on his.
    """
    dataset = clip(
        frame_count=1, contact=0, setter_frames=[0], extra=[observation(0, OTHER, ELSEWHERE)]
    )
    result = measure(dataset, Finder({image(0): [pose(ELSEWHERE, offset=8.0)]}))
    assert not result.is_resolved


def test_measure_does_not_change_the_dataset() -> None:
    dataset = clip()
    before = dataset.to_dict()
    measure(dataset, only_setter_pose())
    assert dataset.to_dict() == before


def test_the_result_carries_no_confidence() -> None:
    """Confidence is deliberately not computed: each keypoint carries the model's own."""
    result = measure(clip(), only_setter_pose())
    assert "confidence" not in {field.name for field in dataclasses.fields(result)}
    assert not hasattr(result, "confidence")


def test_the_result_names_no_direction_and_no_feature() -> None:
    names = {field.name for field in dataclasses.fields(PoseResult)}
    assert names == {"is_resolved", "notes", "setter_track", "window", "poses"}


# -- 7. Reporting -----------------------------------------------------------------


NOTE = re.compile(
    r"setter track (\d+): (\d+) of (\d+) frames from (\d+) to (\d+) measured; "
    r"(\d+) without his box, (\d+) with no pose overlapping it (\S+) or more, "
    r"(\d+) with more than one"
)


def mixed_clip() -> tuple[Dataset, Finder, dict[str, int]]:
    """A window with each kind of frame: measured, unboxed, unmatched and ambiguous."""
    dataset = clip()
    window = expected_window(dataset)
    unboxed = window[:3]
    dataset.observations = [o for o in dataset.observations if o.frame_index not in unboxed]
    unmatched = window[3:5]
    ambiguous = window[5:6]
    per_image = {image(f): [pose(ELSEWHERE)] for f in unmatched}
    per_image.update({image(f): [pose(SETTER_BOX), pose(SETTER_BOX, offset=1.0)] for f in ambiguous})
    counts = {
        "window": len(window),
        "unboxed": len(unboxed),
        "unmatched": len(unmatched),
        "ambiguous": len(ambiguous),
    }
    counts["measured"] = (
        counts["window"] - counts["unboxed"] - counts["unmatched"] - counts["ambiguous"]
    )
    return dataset, Finder(per_image, default=[pose(SETTER_BOX)]), counts


def test_the_note_counts_each_kind_of_frame() -> None:
    dataset, finder, counts = mixed_clip()
    result = measure(dataset, finder)
    assert len(result.notes) == 1
    match = NOTE.fullmatch(result.notes[0])
    assert match, result.notes[0]
    track, measured, total, first, last, unboxed, unmatched, threshold, ambiguous = match.groups()
    assert int(track) == SETTER
    assert int(measured) == counts["measured"] == len(result.poses)
    assert int(total) == counts["window"]
    assert (int(first), int(last)) == (result.window[0], result.window[-1])
    assert int(unboxed) == counts["unboxed"]
    assert int(unmatched) == counts["unmatched"]
    assert float(threshold) == MIN_OVERLAP
    assert int(ambiguous) == counts["ambiguous"]


def test_coverage_is_the_share_of_the_window_measured() -> None:
    dataset, finder, counts = mixed_clip()
    result = measure(dataset, finder)
    assert result.coverage == counts["measured"] / counts["window"]


def test_coverage_counts_unboxed_frames_against_it() -> None:
    """An unboxed frame is part of the window: coverage is over the window, not the boxes."""
    dataset = clip()
    window = expected_window(dataset)
    dataset.observations = [o for o in dataset.observations if o.frame_index != window[0]]
    result = measure(dataset, only_setter_pose())
    assert result.coverage == (len(window) - 1) / len(window)


def test_resolved_needs_only_one_measured_frame() -> None:
    dataset = clip()
    window = expected_window(dataset)
    finder = Finder({image(window[-1]): [pose(SETTER_BOX)]}, default=[])
    result = measure(dataset, finder)
    assert result.is_resolved
    assert list(result.poses) == [window[-1]]


def test_a_result_with_no_window_has_zero_coverage() -> None:
    assert PoseResult(is_resolved=False, notes=()).coverage == 0.0


# -- 8. apply_pose --------------------------------------------------------------------


def stale() -> tuple[Keypoint, ...]:
    return as_keypoints(points(900.0))


def applied_clip() -> Dataset:
    """Setter on frames 0-2, another player and an untracked person with stale keypoints."""
    dataset = clip(frame_count=3, contact=2, setter_frames=[0, 1, 2])
    dataset.observations[1] = observation(1, SETTER, keypoints=stale())
    dataset.observations += [
        observation(0, OTHER, ELSEWHERE, keypoints=stale()),
        observation(1, None, ELSEWHERE, keypoints=stale()),
    ]
    return dataset


def resolved_on(frames: Sequence[int]) -> PoseResult:
    return PoseResult(
        is_resolved=True, notes=("n",), setter_track=SETTER, window=(0, 1, 2),
        poses={f: as_keypoints(points(float(f))) for f in frames},
    )


def keypoints_by(dataset: Dataset) -> dict[tuple[Optional[int], int], Any]:
    return {(o.track_id, o.frame_index): o.keypoints for o in dataset.observations}


def test_apply_pose_puts_each_measured_frame_s_keypoints_on_the_setter() -> None:
    out = keypoints_by(apply_pose(applied_clip(), resolved_on([0, 2])))
    assert out[(SETTER, 0)] == as_keypoints(points(0.0))
    assert out[(SETTER, 2)] == as_keypoints(points(2.0))


def test_apply_pose_clears_the_setter_s_stale_keypoints_on_an_unmeasured_frame() -> None:
    out = keypoints_by(apply_pose(applied_clip(), resolved_on([0, 2])))
    assert out[(SETTER, 1)] is None


def test_apply_pose_clears_stale_keypoints_on_every_other_observation() -> None:
    out = keypoints_by(apply_pose(applied_clip(), resolved_on([0, 1, 2])))
    assert out[(OTHER, 0)] is None
    assert out[(None, 1)] is None


def test_an_unresolved_result_clears_every_observation_s_keypoints() -> None:
    result = PoseResult(is_resolved=False, notes=("no set contact",))
    out = apply_pose(applied_clip(), result)
    assert all(o.keypoints is None for o in out.observations)


def test_a_result_with_no_setter_never_poses_an_untracked_observation() -> None:
    """``setter_track`` None must not match ``track_id`` None, even with poses present."""
    result = PoseResult(
        is_resolved=False, notes=(), setter_track=None, poses={1: as_keypoints(points(1.0))}
    )
    out = keypoints_by(apply_pose(applied_clip(), result))
    assert out[(None, 1)] is None


def test_apply_pose_returns_a_copy_and_leaves_the_original_alone() -> None:
    dataset = applied_clip()
    before = keypoints_by(dataset)
    out = apply_pose(dataset, resolved_on([0, 2]))
    assert out is not dataset
    assert keypoints_by(dataset) == before


def test_apply_pose_changes_nothing_but_keypoints() -> None:
    dataset = applied_clip()
    out = apply_pose(dataset, resolved_on([0, 2]))
    strip = lambda d: [dataclasses.replace(o, keypoints=None) for o in d.observations]  # noqa: E731
    assert strip(out) == strip(dataset)
    assert (out.frames, out.players, out.teams, out.set_contact) == (
        dataset.frames, dataset.players, dataset.teams, dataset.set_contact,
    )


def test_the_measured_keypoints_survive_the_dataset_file(tmp_path: Path) -> None:
    dataset = clip()
    result = measure(dataset, only_setter_pose())
    back = read_dataset(write_dataset(apply_pose(dataset, result), tmp_path / "posed.json"))
    posed = {o.frame_index: o.keypoints for o in back.observations if o.keypoints is not None}
    assert posed == dict(result.poses)


# -- 9. The CLI, --pose -----------------------------------------------------------------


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


class FakePose:
    """Stands in for the seam's ``YoloPose`` inside the CLI; ``per_image`` by file name."""

    built: list[dict[str, Any]] = []
    per_image: dict[str, list] = {}
    asked: list[Any] = []

    def __init__(self, **options: Any) -> None:
        FakePose.built.append(options)

    def poses(self, picture: Any) -> list:
        FakePose.asked.append(picture)
        return FakePose.per_image.get(picture, [])


@pytest.fixture(name="fake_seams")
def fake_seams_fixture(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Replace the frame reader and the YOLO seam in ``sys.modules``.

    Neither real module is imported, so this needs neither OpenCV nor
    ultralytics. ``load_frames`` returns each path's file name as its "image"
    and records the paths it was asked to read.
    """
    state = types.SimpleNamespace(frame_error=None, loaded=[], pose=FakePose)
    images = types.ModuleType("src.detect.images")

    class FrameError(Exception):
        pass

    def load_frames(paths: Sequence[Path]) -> list[Any]:
        if state.frame_error is not None:
            raise FrameError(state.frame_error)
        state.loaded.extend(Path(p).name for p in paths)
        return [Path(p).name for p in paths]

    images.FrameError = FrameError  # type: ignore[attr-defined]
    images.load_frames = load_frames  # type: ignore[attr-defined]
    yolo = types.ModuleType("src.detect.yolo")
    yolo.YoloPose = FakePose  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "src.detect.images", images)
    monkeypatch.setitem(sys.modules, "src.detect.yolo", yolo)
    monkeypatch.setattr(FakePose, "built", [])
    monkeypatch.setattr(FakePose, "per_image", {})
    monkeypatch.setattr(FakePose, "asked", [])
    return state


CLI_CONTACT = 5
CLI_FRAMES = 8


def cli_dataset(tmp_path: Path, **changes: Any) -> Path:
    return write_dataset(
        clip(**{"frame_count": CLI_FRAMES, "contact": CLI_CONTACT, **changes}), tmp_path / "in.json"
    )


def frame_files(tmp_path: Path, count: int = CLI_FRAMES) -> list[str]:
    return [str(tmp_path / f"frame_{i:03d}.png") for i in range(count)]


def run_cli(tmp_path: Path, config: Path, *extra: str, files=None, source=None) -> int:
    return main(
        (frame_files(tmp_path) if files is None else files)
        + ["--dataset", str(source or cli_dataset(tmp_path)), "--config", str(config), "--pose"]
        + list(extra)
    )


def test_the_cli_measures_the_setter_reports_and_writes_it_back(
    tmp_path: Path, config_file: Path, fake_seams, capsys
) -> None:
    files = frame_files(tmp_path)
    for path in files:
        fake_seams.pose.per_image[Path(path).name] = [pose(SETTER_BOX)]
    written = tmp_path / "out.json"
    code = run_cli(tmp_path, config_file, "--write", str(written), files=files)
    assert code == EXIT_FOUND
    summary = json.loads(capsys.readouterr().out)
    window = list(range(CLI_CONTACT + 1))
    assert summary["isResolved"] is True
    assert summary["setterTrack"] == SETTER
    assert summary["windowFrames"] == len(window)
    assert summary["posedFrames"] == window
    assert summary["coverage"] == 1.0
    assert len(summary["notes"]) == 1
    back = read_dataset(written)
    posed = sorted(o.frame_index for o in back.observations if o.keypoints is not None)
    assert posed == window


def test_the_cli_reads_only_the_frames_the_window_needs(
    tmp_path: Path, config_file: Path, fake_seams
) -> None:
    run_cli(tmp_path, config_file)
    assert fake_seams.loaded == [f"frame_{i:03d}.png" for i in range(CLI_CONTACT + 1)]


def test_the_cli_maps_frames_through_the_first_index(
    tmp_path: Path, config_file: Path, fake_seams, capsys
) -> None:
    """The setter is boxed from frame ``first`` on, so the frames given from there suffice."""
    first = 2
    files = frame_files(tmp_path, CLI_FRAMES - first)
    source = cli_dataset(tmp_path, setter_frames=range(first, CLI_FRAMES))
    code = run_cli(tmp_path, config_file, "--first-index", str(first), files=files, source=source)
    assert code == EXIT_EMPTY
    assert fake_seams.loaded == [
        f"frame_{index - first:03d}.png" for index in range(first, CLI_CONTACT + 1)
    ]


def test_the_cli_fails_when_the_window_needs_frames_not_given(
    tmp_path: Path, config_file: Path, fake_seams, capsys
) -> None:
    first = 2
    files = frame_files(tmp_path, CLI_FRAMES - first)
    code = run_cli(tmp_path, config_file, "--first-index", str(first), files=files)
    assert code == EXIT_FAILED
    err = capsys.readouterr().err
    assert "the window needs frames [0, 1], which are not among those given" in err
    assert "--first-index" in err
    assert fake_seams.pose.built == []
    assert fake_seams.loaded == []


def test_the_cli_builds_the_pose_model_at_the_stage_s_minimum_confidence(
    tmp_path: Path, config_file: Path, fake_seams
) -> None:
    run_cli(tmp_path, config_file, "--weights", "custom-pose.pt")
    assert fake_seams.pose.built == [{"confidence": MIN_CONFIDENCE, "weights": "custom-pose.pt"}]


def test_the_cli_leaves_the_weights_to_the_seam_when_none_are_given(
    tmp_path: Path, config_file: Path, fake_seams
) -> None:
    run_cli(tmp_path, config_file)
    assert fake_seams.pose.built == [{"confidence": MIN_CONFIDENCE}]


def test_the_cli_exits_two_when_no_frame_is_measured(
    tmp_path: Path, config_file: Path, fake_seams, capsys
) -> None:
    code = run_cli(tmp_path, config_file)
    assert code == EXIT_EMPTY
    summary = json.loads(capsys.readouterr().out)
    assert summary["isResolved"] is False
    assert summary["posedFrames"] == []


def test_the_cli_exits_two_with_no_set_contact_and_loads_neither_frames_nor_model(
    tmp_path: Path, config_file: Path, fake_seams, capsys
) -> None:
    code = run_cli(tmp_path, config_file, source=cli_dataset(tmp_path, contact=None))
    assert code == EXIT_EMPTY
    assert json.loads(capsys.readouterr().out)["notes"][0].startswith("no set contact")
    assert fake_seams.pose.built == []
    assert fake_seams.loaded == []


def test_the_cli_with_nothing_to_measure_needs_no_library(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(sys.modules, "src.detect.images", raising=False)
    monkeypatch.setitem(sys.modules, "cv2", None)
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    code = run_cli(tmp_path, config_file, source=cli_dataset(tmp_path, contact=None))
    assert code == EXIT_EMPTY


def test_the_cli_fails_on_a_dataset_with_no_analysed_team(
    tmp_path: Path, config_file: Path, fake_seams, capsys
) -> None:
    code = run_cli(tmp_path, config_file, source=cli_dataset(tmp_path, teams=[]))
    assert code == EXIT_FAILED
    assert "no team marked as analysed" in capsys.readouterr().err
    assert fake_seams.pose.built == []


def test_the_cli_fails_on_a_bad_config_naming_the_key(
    tmp_path: Path, fake_seams, capsys
) -> None:
    config = write_config(tmp_path / "bad.yaml", {**SETTINGS, CONFIG_KEY_MIN_OVERLAP: 2.0})
    code = run_cli(tmp_path, config)
    assert code == EXIT_FAILED
    assert f"{CONFIG_KEY_MIN_OVERLAP} must be a positive number and at most 1" in (
        capsys.readouterr().err
    )
    assert fake_seams.pose.built == []


def test_the_cli_fails_when_the_frames_cannot_be_read(
    tmp_path: Path, config_file: Path, fake_seams, capsys
) -> None:
    fake_seams.frame_error = "frame_000.png could not be read"
    code = run_cli(tmp_path, config_file)
    assert code == EXIT_FAILED
    assert "frame_000.png could not be read" in capsys.readouterr().err


def test_the_cli_names_a_missing_library_rather_than_crashing(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.delitem(sys.modules, "src.detect.images", raising=False)
    monkeypatch.setitem(sys.modules, "cv2", None)
    code = run_cli(tmp_path, config_file)
    assert code == EXIT_FAILED
    assert "measuring a pose needs cv2, which is not installed" in capsys.readouterr().err


def test_the_cli_without_write_leaves_the_dataset_untouched(
    tmp_path: Path, config_file: Path, fake_seams
) -> None:
    for path in frame_files(tmp_path):
        fake_seams.pose.per_image[Path(path).name] = [pose(SETTER_BOX)]
    source = cli_dataset(tmp_path)
    before = source.read_text()
    run_cli(tmp_path, config_file, source=source)
    assert source.read_text() == before
    assert sorted(p.name for p in tmp_path.iterdir() if p.suffix == ".json") == ["in.json"]


def test_describe_pose_lists_the_posed_frames_in_order() -> None:
    result = PoseResult(
        is_resolved=True, notes=("n",), setter_track=SETTER, window=(3, 4, 5, 6),
        poses={6: as_keypoints(points(0.0)), 3: as_keypoints(points(0.0))},
    )
    assert describe_pose(result) == {
        "isResolved": True, "setterTrack": SETTER, "windowFrames": 4,
        "posedFrames": [3, 6], "coverage": 0.5, "notes": ["n"],
    }


# -- 10. The seam's YoloPose, with a fake model --------------------------------------


@pytest.fixture(name="yolo_seam")
def yolo_seam_fixture() -> Any:
    """The YOLO seam, imported here and not at the top of the file.

    The seam imports ultralytics only when a model is loaded, and these tests
    inject a model, so no library is needed.
    """
    import importlib

    return importlib.import_module("src.detect.yolo")


class Listed:
    """Stands in for a tensor: answers ``tolist()``."""

    def __init__(self, value: Any) -> None:
        self.value = value

    def tolist(self) -> Any:
        return self.value


class FakePoseModel:
    def __init__(self, people: Sequence[tuple[tuple[float, ...], float, list]]) -> None:
        self.people = list(people)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, picture: Any, **options: Any) -> list[Any]:
        self.calls.append(options)
        boxes = [
            types.SimpleNamespace(xyxy=[Listed(list(xyxy))], conf=confidence)
            for xyxy, confidence, _ in self.people
        ]
        keypoints = types.SimpleNamespace(
            xy=Listed([[(x, y) for x, y, _ in triples] for _, _, triples in self.people]),
            conf=Listed([[c for _, _, c in triples] for _, _, triples in self.people]),
        )
        return [types.SimpleNamespace(boxes=boxes, keypoints=keypoints)]


def test_yolo_pose_loads_nothing_when_built(yolo_seam) -> None:
    finder = yolo_seam.YoloPose()
    assert finder._model is None


def test_yolo_pose_defaults_to_the_pose_weights_not_the_detector_s(yolo_seam) -> None:
    assert yolo_seam.DEFAULT_POSE_WEIGHTS != yolo_seam.DEFAULT_WEIGHTS
    assert yolo_seam.YoloPose()._weights == yolo_seam.DEFAULT_POSE_WEIGHTS


def test_yolo_pose_returns_each_person_s_box_confidence_and_keypoints(yolo_seam) -> None:
    first, second = points(0.0), points(300.0)
    finder = yolo_seam.YoloPose(confidence=MIN_CONFIDENCE)
    finder._model = FakePoseModel(
        [((10.0, 20.0, 60.0, 220.0), 0.9, first), ((300.0, 40.0, 340.0, 200.0), 0.3, second)]
    )
    found = finder.poses("image")
    assert found == [
        (Rect(x=10.0, y=20.0, width=50.0, height=200.0), 0.9, first),
        (Rect(x=300.0, y=40.0, width=40.0, height=160.0), 0.3, second),
    ]


def test_yolo_pose_asks_the_model_at_its_confidence(yolo_seam) -> None:
    finder = yolo_seam.YoloPose(confidence=MIN_CONFIDENCE)
    model = FakePoseModel([])
    finder._model = model
    assert finder.poses("image") == []
    assert model.calls == [{"verbose": False, "conf": MIN_CONFIDENCE}]


def test_yolo_pose_output_is_what_the_stage_reads(yolo_seam) -> None:
    """The seam's answer, fed straight to the stage, places the setter's keypoints."""
    triples = points(5.0)
    finder = yolo_seam.YoloPose(confidence=MIN_CONFIDENCE)
    right = SETTER_BOX.x + SETTER_BOX.width
    bottom = SETTER_BOX.y + SETTER_BOX.height
    finder._model = FakePoseModel([((SETTER_BOX.x, SETTER_BOX.y, right, bottom), 0.8, triples)])
    result = measure(clip(frame_count=1, contact=0), finder)  # type: ignore[arg-type]
    assert result.poses[0] == as_keypoints(triples)
