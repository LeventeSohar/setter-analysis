"""
Tests for FR-10, SetterIdentifier: the setter from movement after serve contact.

The stage names the analysed side's setter as the candidate whose median
distance to the setting zone, over the window after serve contact, leads the
next candidate's by at least the ambiguity margin. It reads no slots: since the
2025 rule change receivers stand anywhere, so it does not derive a rotation or
any role but SETTER and UNKNOWN.

No video, no model, no config file and no other stage (NFR-R8). Datasets are
built in memory and the config is a stub keyed on the module's exported
constants. The CLI tests near the bottom write a config file, because the CLI
is the composition root and loading one is its job.

The synthetic scenes are built so every number is exact in floating point:

* a player is placed at a stated distance from ``CourtModel.setting_zone_centre``
  along the line towards his baseline, and every distance is a multiple of a
  quarter metre, so the median the stage computes is the distance stated;
* the frame rate, contact and window are round, so the window's last frame
  lands exactly ``WINDOW_SECONDS`` after contact.

The test thresholds are round numbers, not the shipped ones, so a boundary case
lands on its boundary exactly. The shipped values are named below with where
they come from, and checked against config/default.yaml.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional

import pytest

import src.setter as package
from src.courtmodel.model import CourtModel
from src.dataset.io import read_dataset, write_dataset
from src.dataset.schema import (
    ClipMetadata,
    CourtSide,
    Dataset,
    Frame,
    Player,
    PlayerObservation,
    PlayerRole,
    Point,
    Rect,
    Size,
    Team,
)
from src.setter.cli import (
    EXIT_FAILED,
    EXIT_RESOLVED,
    EXIT_UNRESOLVED,
    build_parser,
    describe,
    main,
)
from src.setter.identifier import (
    CONFIG_KEY_AMBIGUITY_MARGIN,
    CONFIG_KEY_CONVERGENCE_WINDOW,
    CONFIG_KEY_MIN_SEEN_FRACTION,
    Candidate,
    SetterError,
    SetterIdentifier,
    SetterResult,
    apply_roles,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

NEAR = CourtSide.NEAR
FAR = CourtSide.FAR

ALL_KEYS = (
    CONFIG_KEY_CONVERGENCE_WINDOW,
    CONFIG_KEY_AMBIGUITY_MARGIN,
    CONFIG_KEY_MIN_SEEN_FRACTION,
)

# Test thresholds: round, so "exactly at the threshold" is exact.
WINDOW_SECONDS = 1.0
MARGIN = 0.5
MIN_SEEN = 0.5
SETTINGS: dict[str, object] = {
    CONFIG_KEY_CONVERGENCE_WINDOW: WINDOW_SECONDS,
    CONFIG_KEY_AMBIGUITY_MARGIN: MARGIN,
    CONFIG_KEY_MIN_SEEN_FRACTION: MIN_SEEN,
}

# The shipped values in config/default.yaml. All three are starting values;
# test_the_shipped_values_here_are_the_ones_in_the_config_file checks they have
# not drifted from the file, and the tests under "The measured numbers" check
# them against the measurements the module docstring and the config record.
SHIPPED: dict[str, object] = {
    CONFIG_KEY_CONVERGENCE_WINDOW: 1.5,
    CONFIG_KEY_AMBIGUITY_MARGIN: 0.5,
    CONFIG_KEY_MIN_SEEN_FRACTION: 0.33,
}

# Measurements, from the module docstring and config/default.yaml comments.
# rally_0001: the setter's median distance over the window, and the next one's.
RALLY_0001_SETTER_METRES = 1.73
RALLY_0001_NEXT_METRES = 6.72
# rally_0011, VNL 2026, a back-row setter at the net; the next is #17.
RALLY_0011_SETTER_METRES = 2.06
RALLY_0011_NEXT_METRES = 3.13
# Seconds from serve contact to the set, rally_0001 and rally_0011.
RALLY_0001_SET_SECONDS = 1.57
RALLY_0011_SET_SECONDS = 2.3
# Frames seen in the 45-frame window, both clips: setter 44-45, others 16-38.
MEASURED_WINDOW_FRAMES = 45
MEASURED_SETTER_SEEN_LOWEST = 44
MEASURED_OTHER_SEEN_LOWEST = 16
# The reference footage's frame rate (CONTEXT.md section 1).
REFERENCE_FRAME_RATE = 30.0

# A test frame rate, round so contact + window is an exact frame time.
FRAME_RATE = 10.0
CONTACT = 5
# Frames strictly after contact up to and including contact + window.
WINDOW_FRAME_COUNT = int(WINDOW_SECONDS * FRAME_RATE)
FIRST = CONTACT + 1
LAST = CONTACT + WINDOW_FRAME_COUNT
WINDOW = range(FIRST, LAST + 1)
# Frames before contact and after the window, so both edges have neighbours.
CLIP = range(0, LAST + 5)
# The fewest window frames a candidate may be seen in under MIN_SEEN.
FEWEST_SEEN = math.ceil(MIN_SEEN * WINDOW_FRAME_COUNT)

COURT = CourtModel()
ZONE = {side: COURT.setting_zone_centre(side) for side in (NEAR, FAR)}

# Far enough from the zone that no margin reaches it.
FAR_AWAY = 8 * MARGIN

Path_ = Callable[[int], Optional[Point]]


class StubConfig:
    """A config object with no loader behind it: dotted keys, no defaults."""

    def __init__(self, values: Mapping[str, object]) -> None:
        self._values = dict(values)
        self.requested: list[str] = []

    def get(self, key: str) -> object:
        self.requested.append(key)
        if key not in self._values:
            raise KeyError(f"{key} is not set")
        return self._values[key]


def stage(**overrides: object) -> SetterIdentifier:
    """The stage from the test settings, with dotted keys overridden."""
    return SetterIdentifier(StubConfig({**SETTINGS, **overrides}))


def with_key(key: str, value: object) -> SetterIdentifier:
    return SetterIdentifier(StubConfig({**SETTINGS, key: value}))


# -- Paths --------------------------------------------------------------------


def at(distance: float, side: CourtSide = NEAR) -> Point:
    """The point ``distance`` metres from a side's setting zone, towards its baseline."""
    zone = ZONE[side]
    if side is NEAR:
        return Point(x=zone.x, y=zone.y - distance)
    return Point(x=zone.x, y=zone.y + distance)


def still(distance: float, side: CourtSide = NEAR) -> Path_:
    return lambda _frame: at(distance, side)


def runs_in(before: float, after: float, contact: int = CONTACT) -> Path_:
    """At ``before`` up to and including ``contact``, at ``after`` from the frame after."""
    return lambda frame: at(before) if frame <= contact else at(after)


def seen_only(path: Path_, frames: Iterable[int]) -> Path_:
    """The same path, observed only in some frames."""
    keep = set(frames)
    return lambda frame: path(frame) if frame in keep else None


def with_reading(path: Path_, frame_at: int, point: Point) -> Path_:
    """The same path, with one reading replaced."""
    return lambda frame: point if frame == frame_at else path(frame)


# -- Dataset builders ---------------------------------------------------------


def near(track_id: int, role: Optional[PlayerRole] = None, slot: Optional[int] = None) -> Player:
    return Player(track_id, team=NEAR, slot=slot, role=role)


def far(track_id: int, role: Optional[PlayerRole] = None) -> Player:
    return Player(track_id, team=FAR, role=role)


def build(
    entries: Iterable[tuple[Player, Optional[Path_]]],
    frames: Iterable[int] = CLIP,
    analysed: Optional[CourtSide] = NEAR,
    contact: Optional[int] = CONTACT,
    seconds_per_index: float = 1.0 / FRAME_RATE,
) -> Dataset:
    """A dataset holding each player, observed wherever its path gives a point."""
    frame_list = [Frame(index=i, timestamp=i * seconds_per_index) for i in frames]
    entries = list(entries)
    observations = [
        PlayerObservation(
            frame_index=frame.index,
            track_id=player.track_id,
            bounding_box=Rect(x=0.0, y=0.0, width=1.0, height=1.0),
            court_position=point,
        )
        for player, path in entries
        if path is not None
        for frame in frame_list
        if (point := path(frame.index)) is not None
    ]
    teams = [Team(side=side, is_analysed=side is analysed) for side in (NEAR, FAR)]
    return Dataset(
        clip=ClipMetadata(
            id="synthetic",
            source_file="synthetic:test_setter",
            duration=len(frame_list) / FRAME_RATE,
            frame_rate=FRAME_RATE,
            resolution=Size(width=1280, height=720),
        ),
        calibration=None,
        frames=frame_list,
        observations=observations,
        players=[player for player, _ in entries],
        teams=teams,
        serve_contact=contact,
    )


def two(setter: float, other: float, **kwargs) -> Dataset:
    """Track 1 stands ``setter`` metres from the zone, track 2 ``other``."""
    return build([(near(1), still(setter)), (near(2), still(other))], **kwargs)


def resolved_scene() -> Dataset:
    """Track 1 the setter by a wide lead, a libero, a rare fragment and the far team."""
    return build([
        (near(1), still(MARGIN / 2)),
        (near(2), still(FAR_AWAY)),
        (near(3), still(FAR_AWAY + MARGIN)),
        (near(4, role=PlayerRole.LIBERO), still(0.0)),
        (near(5), seen_only(still(0.0), WINDOW[:1])),
        (far(6), still(0.0, FAR)),
        (far(7, role=PlayerRole.LIBERO), still(FAR_AWAY, FAR)),
    ])


def unresolved_scene() -> Dataset:
    """Track 1 nearest, but only half a margin ahead of track 2."""
    return build([
        (near(1), still(MARGIN / 2)),
        (near(2), still(MARGIN)),
        (near(4, role=PlayerRole.LIBERO), still(0.0)),
        (near(5), seen_only(still(0.0), WINDOW[:1])),
        (far(6), still(0.0, FAR)),
    ])


def roles_of(dataset: Dataset) -> dict[int, Optional[PlayerRole]]:
    return {player.track_id: player.role for player in dataset.players}


# =============================================================================
# Construction
# =============================================================================


def test_every_threshold_is_read_when_the_stage_is_built() -> None:
    config = StubConfig(SETTINGS)
    SetterIdentifier(config)
    assert set(config.requested) == set(ALL_KEYS)


@pytest.mark.parametrize("key", ALL_KEYS)
def test_an_unset_key_fails_when_the_stage_is_built_naming_the_key(key: str) -> None:
    values = {k: v for k, v in SETTINGS.items() if k != key}
    with pytest.raises(SetterError, match=rf"^{re.escape(key)} is not available"):
        SetterIdentifier(StubConfig(values))


@pytest.mark.parametrize("key", ALL_KEYS)
@pytest.mark.parametrize("value", [True, False, "0.5", None, [0.5]], ids=repr)
def test_a_threshold_that_is_not_a_number_is_refused_naming_the_key(
    key: str, value: object
) -> None:
    with pytest.raises(SetterError, match=rf"^{re.escape(key)} must be a number, got "):
        with_key(key, value)


@pytest.mark.parametrize("key", ALL_KEYS)
@pytest.mark.parametrize(
    "value", [math.nan, math.inf, -math.inf, 0, 0.0, -MARGIN], ids=repr
)
def test_a_threshold_that_is_not_finite_and_positive_is_refused_naming_the_key(
    key: str, value: float
) -> None:
    with pytest.raises(
        SetterError, match=rf"^{re.escape(key)} must be a positive number, got "
    ):
        with_key(key, value)


def test_a_seen_fraction_above_one_is_refused() -> None:
    with pytest.raises(
        SetterError, match=rf"^{re.escape(CONFIG_KEY_MIN_SEEN_FRACTION)} must be at most 1"
    ):
        with_key(CONFIG_KEY_MIN_SEEN_FRACTION, 1.0 + MIN_SEEN / 100)


def test_a_seen_fraction_of_exactly_one_is_accepted_and_demands_every_window_frame() -> None:
    everywhere = still(FAR_AWAY)
    dataset = build([
        (near(1), still(0.0)),
        (near(2), everywhere),
        (near(3), seen_only(everywhere, [f for f in CLIP if f != LAST])),
    ])
    result = with_key(CONFIG_KEY_MIN_SEEN_FRACTION, 1).identify(dataset)
    assert [c.track_id for c in result.candidates] == [1, 2]


def test_an_integer_threshold_is_accepted() -> None:
    result = stage(**{CONFIG_KEY_AMBIGUITY_MARGIN: 1}).identify(two(0.0, 2.0))
    assert result.is_resolved
    assert result.confidence == 1.0


def test_the_setting_zone_comes_from_the_court_model_it_was_given() -> None:
    # Track 2 stands on the default zone; track 1 stands where a court with a
    # deeper setting zone puts it. Each court names its own.
    deeper = CourtModel(setting_zone_net_distance=COURT.setting_zone_net_distance + 2.0)
    deeper_zone = deeper.setting_zone_centre(NEAR)
    dataset = build([
        (near(1), lambda _f: deeper_zone),
        (near(2), still(0.0)),
    ])
    assert stage().identify(dataset).setter_track == 2
    assert SetterIdentifier(StubConfig(SETTINGS), court=deeper).identify(dataset).setter_track == 1


# =============================================================================
# Wiring faults raise; footage reports
# =============================================================================


def test_a_dataset_with_no_analysed_team_raises() -> None:
    with pytest.raises(SetterError, match="no team marked as analysed"):
        stage().identify(two(0.0, FAR_AWAY, analysed=None))


def test_no_analysed_team_raises_even_when_there_is_no_serve_contact_either() -> None:
    with pytest.raises(SetterError, match="team separation must run before"):
        stage().identify(two(0.0, FAR_AWAY, analysed=None, contact=None))


def test_no_serve_contact_reports_unresolved_and_says_so() -> None:
    result = stage().identify(two(0.0, FAR_AWAY, contact=None))
    assert not result.is_resolved
    assert result.confidence == 0.0
    assert result.side is NEAR
    assert len(result.notes) == 1
    assert result.notes[0].startswith("no serve contact")
    assert result.setter_track is None
    assert result.candidates == ()
    assert result.window is None


def test_a_contact_frame_the_clip_does_not_hold_reports_unresolved() -> None:
    missing = max(CLIP) + 1
    result = stage().identify(two(0.0, FAR_AWAY, contact=missing))
    assert not result.is_resolved
    assert result.confidence == 0.0
    assert result.notes == (f"serve contact frame {missing} is not a frame of this clip",)


def test_a_contact_on_the_clip_s_last_frame_reports_that_nothing_follows_it() -> None:
    result = stage().identify(two(0.0, FAR_AWAY, contact=max(CLIP)))
    assert not result.is_resolved
    assert result.confidence == 0.0
    assert result.notes == ("no frame follows serve contact in this clip",)
    assert result.window is None


def test_an_empty_clip_reports_rather_than_raises() -> None:
    result = stage().identify(build([], frames=()))
    assert not result.is_resolved
    assert "is not a frame of this clip" in result.notes[0]


def test_a_clip_with_frames_and_no_players_reports_no_candidates() -> None:
    result = stage().identify(build([]))
    assert not result.is_resolved
    assert result.confidence == 0.0
    assert result.candidates == ()
    assert result.window == (FIRST, LAST)
    assert result.notes[0].startswith("0 track(s) seen in at least")
    assert "the setter is named only against a rival, and there is none" in result.notes[0]
    assert not result.notes[0].endswith(")")


def test_a_single_candidate_is_not_named_because_it_has_no_rival() -> None:
    result = stage().identify(build([(near(1), still(0.0))]))
    assert not result.is_resolved
    assert result.confidence == 0.0
    assert result.setter_track is None
    assert [c.track_id for c in result.candidates] == [1]
    assert result.notes[0].startswith("1 track(s) seen in at least 50% of frames")
    assert f"frames {FIRST}-{LAST}" in result.notes[0]
    assert "(track 1 median 0.00 m" in result.notes[0]


def test_a_lead_under_the_margin_reports_unresolved_naming_both_tracks() -> None:
    result = stage().identify(two(0.0, MARGIN / 2))
    assert not result.is_resolved
    assert result.confidence == 0.0
    assert result.setter_track is None
    assert [c.track_id for c in result.candidates] == [1, 2]
    note = result.notes[0]
    assert note.startswith("track 1 is nearest the setting zone after serve contact")
    assert f"leads track 2 by {MARGIN / 2:.2f} m, under the {MARGIN:g} m margin" in note


# =============================================================================
# The ordinary case
# =============================================================================


def test_the_player_who_stays_nearest_the_setting_zone_is_the_setter() -> None:
    result = stage().identify(two(0.0, FAR_AWAY))
    assert result.is_resolved
    assert result.side is NEAR
    assert result.setter_track == 1
    assert result.confidence == 1.0
    assert result.window == (FIRST, LAST)
    assert [(c.track_id, c.distance, c.seen) for c in result.candidates] == [
        (1, 0.0, WINDOW_FRAME_COUNT),
        (2, FAR_AWAY, WINDOW_FRAME_COUNT),
    ]


def test_the_order_players_are_listed_in_does_not_choose_the_setter() -> None:
    dataset = build([(near(2), still(FAR_AWAY)), (near(1), still(0.0))])
    assert stage().identify(dataset).setter_track == 1


def test_a_far_analysed_side_is_measured_against_the_far_setting_zone() -> None:
    dataset = build(
        [
            (far(1), still(0.0, FAR)),
            (far(2), still(FAR_AWAY, FAR)),
            (near(3), still(0.0, NEAR)),
            (near(4), still(MARGIN, NEAR)),
        ],
        analysed=FAR,
    )
    result = stage().identify(dataset)
    assert result.side is FAR
    assert result.setter_track == 1
    assert [c.track_id for c in result.candidates] == [1, 2]
    assert result.candidates[0].distance == 0.0


def test_the_resolved_note_names_the_setter_the_window_the_runner_up_and_the_lead() -> None:
    result = stage().identify(two(0.0, FAR_AWAY))
    assert result.notes == (
        f"track 1 stays nearest the setting zone over frames {FIRST}-{LAST} after serve "
        f"contact, leading track 2 by {FAR_AWAY:.2f} m: "
        f"track 1 median 0.00 m, seen in {WINDOW_FRAME_COUNT} of {WINDOW_FRAME_COUNT} "
        f"frames; track 2 median {FAR_AWAY:.2f} m, seen in {WINDOW_FRAME_COUNT} of "
        f"{WINDOW_FRAME_COUNT} frames",
    )


# =============================================================================
# The window: (contact, contact + window], by timestamp
# =============================================================================


def test_the_window_runs_from_the_frame_after_contact_to_window_seconds_after_it() -> None:
    result = stage().identify(two(0.0, FAR_AWAY))
    assert result.window == (FIRST, LAST)
    assert all(c.seen == WINDOW_FRAME_COUNT for c in result.candidates)


@pytest.mark.parametrize(
    "frame, counted",
    [(CONTACT - 1, False), (CONTACT, False), (FIRST, True), (LAST, True), (LAST + 1, False)],
    ids=["before-contact", "at-contact", "first-after", "window-end", "after-window"],
)
def test_one_reading_counts_only_inside_the_window(frame: int, counted: bool) -> None:
    # Fraction small enough that one window frame makes a candidate.
    lenient = stage(**{CONFIG_KEY_MIN_SEEN_FRACTION: 1 / WINDOW_FRAME_COUNT})
    dataset = build([
        (near(1), seen_only(still(0.0), [frame])),
        (near(2), still(FAR_AWAY)),
        (near(3), still(FAR_AWAY + MARGIN)),
    ])
    ids = [c.track_id for c in lenient.identify(dataset).candidates]
    assert (1 in ids) is counted


def test_the_window_is_measured_in_seconds_not_in_frame_indices() -> None:
    # Timestamps twice as dense as the index suggests: one window holds twice
    # as many indices.
    frames = range(0, CONTACT + 3 * WINDOW_FRAME_COUNT)
    dataset = two(0.0, FAR_AWAY, frames=frames, seconds_per_index=1.0 / (2 * FRAME_RATE))
    result = stage().identify(dataset)
    assert result.window == (FIRST, CONTACT + 2 * WINDOW_FRAME_COUNT)
    assert result.candidates[0].seen == 2 * WINDOW_FRAME_COUNT


def test_a_window_over_sampled_frames_holds_only_the_frames_the_clip_has() -> None:
    every_other = range(0, max(CLIP) + 1, 2)
    contact = CONTACT - 1
    result = stage().identify(two(0.0, FAR_AWAY, frames=every_other, contact=contact))
    held = [f for f in every_other if contact < f <= contact + WINDOW_FRAME_COUNT]
    assert result.window == (held[0], held[-1])
    assert [c.seen for c in result.candidates] == [len(held), len(held)]


# A contact frame where float rounding puts the frame exactly WINDOW_SECONDS
# later just past contact + window: with timestamps built as index * 0.1,
# 4 * 0.1 + 1.0 == 1.4 but 14 * 0.1 == 1.4000000000000001.
ROUNDING_CONTACT = 4


def test_the_frame_exactly_window_seconds_after_contact_is_in_the_window_despite_rounding() -> None:
    end = ROUNDING_CONTACT + WINDOW_FRAME_COUNT
    times = {frame.index: frame.timestamp for frame in build([]).frames}
    # The precondition that makes this test worth having: a plain `<=` drops it.
    assert not times[end] <= times[ROUNDING_CONTACT] + WINDOW_SECONDS
    lenient = stage(**{CONFIG_KEY_MIN_SEEN_FRACTION: 1 / WINDOW_FRAME_COUNT})
    dataset = build(
        [
            (near(1), seen_only(still(0.0), [end])),
            (near(2), still(FAR_AWAY)),
            (near(3), still(FAR_AWAY + MARGIN)),
        ],
        contact=ROUNDING_CONTACT,
    )
    result = lenient.identify(dataset)
    assert result.window == (ROUNDING_CONTACT + 1, end)
    assert result.candidates[0] == Candidate(
        track_id=1, distance=0.0, seen=1, frames=frozenset({end})
    )
    assert result.candidates[1].seen == WINDOW_FRAME_COUNT


def test_a_setter_who_runs_to_the_zone_after_contact_beats_one_who_stood_there_before() -> None:
    dataset = build([
        (near(1), runs_in(before=FAR_AWAY, after=0.0)),
        (near(2), runs_in(before=0.0, after=FAR_AWAY)),
    ])
    result = stage().identify(dataset)
    assert result.setter_track == 1
    assert [c.distance for c in result.candidates] == [0.0, FAR_AWAY]


def test_a_reading_at_the_contact_frame_itself_does_not_count() -> None:
    # Track 2 stands on the zone at contact and nowhere near it after.
    dataset = build([
        (near(1), still(MARGIN)),
        (near(2), with_reading(still(FAR_AWAY), CONTACT, at(0.0))),
    ])
    result = stage().identify(dataset)
    assert result.setter_track == 1
    assert result.candidates[1].distance == FAR_AWAY


# =============================================================================
# Who is a candidate
# =============================================================================


def test_the_other_team_is_never_a_candidate_even_on_our_setting_zone() -> None:
    dataset = build([
        (near(1), still(MARGIN)),
        (near(2), still(FAR_AWAY)),
        (far(3), still(0.0, NEAR)),
    ])
    result = stage().identify(dataset)
    assert [c.track_id for c in result.candidates] == [1, 2]
    assert result.setter_track == 1


def test_the_libero_is_never_a_candidate_even_on_the_setting_zone() -> None:
    dataset = build([
        (near(1), still(MARGIN)),
        (near(2), still(FAR_AWAY)),
        (near(3, role=PlayerRole.LIBERO), still(0.0)),
    ])
    result = stage().identify(dataset)
    assert [c.track_id for c in result.candidates] == [1, 2]
    assert result.setter_track == 1


def test_a_track_with_no_team_is_never_a_candidate() -> None:
    dataset = build([
        (near(1), still(MARGIN)),
        (near(2), still(FAR_AWAY)),
        (Player(3, team=None), still(0.0)),
    ])
    assert [c.track_id for c in stage().identify(dataset).candidates] == [1, 2]


def test_a_track_seen_in_exactly_the_minimum_fraction_of_the_window_is_a_candidate() -> None:
    dataset = build([
        (near(1), seen_only(still(0.0), WINDOW[:FEWEST_SEEN])),
        (near(2), still(FAR_AWAY)),
    ])
    result = stage().identify(dataset)
    assert result.candidates[0] == Candidate(
        track_id=1, distance=0.0, seen=FEWEST_SEEN, frames=frozenset(WINDOW[:FEWEST_SEEN])
    )
    assert result.setter_track == 1


def test_a_track_seen_in_one_frame_fewer_is_not_a_candidate() -> None:
    dataset = build([
        (near(1), seen_only(still(0.0), WINDOW[: FEWEST_SEEN - 1])),
        (near(2), still(FAR_AWAY)),
        (near(3), still(FAR_AWAY + MARGIN)),
    ])
    result = stage().identify(dataset)
    assert [c.track_id for c in result.candidates] == [2, 3]


def test_a_fragment_seen_briefly_on_the_zone_does_not_outrank_a_player_seen_throughout() -> None:
    dataset = build([
        (near(1), seen_only(still(0.0), WINDOW[:1])),
        (near(2), still(MARGIN)),
        (near(3), still(FAR_AWAY)),
    ])
    assert stage().identify(dataset).setter_track == 2


def test_a_track_seen_only_outside_the_window_is_not_a_candidate() -> None:
    outside = [f for f in CLIP if f not in WINDOW]
    dataset = build([
        (near(1), seen_only(still(0.0), outside)),
        (near(2), still(MARGIN)),
        (near(3), still(FAR_AWAY)),
    ])
    assert [c.track_id for c in stage().identify(dataset).candidates] == [2, 3]


# =============================================================================
# The ranking: median distance, lead over the second, ties by track id
# =============================================================================


def test_one_wild_frame_does_not_move_a_candidate_s_median_distance() -> None:
    wild = Point(x=ZONE[NEAR].x + 50.0, y=ZONE[NEAR].y - 50.0)
    dataset = build([
        (near(1), with_reading(still(0.0), WINDOW[len(WINDOW) // 2], wild)),
        (near(2), still(FAR_AWAY)),
    ])
    result = stage().identify(dataset)
    assert result.candidates[0].distance == 0.0
    assert result.confidence == 1.0


def test_passing_through_the_zone_once_does_not_make_a_player_the_setter() -> None:
    # Track 2 crosses the zone in one frame; its median is where it mostly is.
    dataset = build([
        (near(1), still(MARGIN)),
        (near(2), with_reading(still(FAR_AWAY), FIRST, at(0.0))),
    ])
    result = stage().identify(dataset)
    assert result.setter_track == 1
    assert result.candidates[1].distance == FAR_AWAY


def test_the_distance_is_measured_in_both_court_axes() -> None:
    # Track 1 is beside the zone, not behind it: a y-only distance would call it 0.
    beside = Point(x=ZONE[NEAR].x - FAR_AWAY, y=ZONE[NEAR].y)
    dataset = build([(near(1), lambda _f: beside), (near(2), still(0.0))])
    result = stage().identify(dataset)
    assert result.setter_track == 2
    assert result.candidates[1].distance == FAR_AWAY


def test_a_lead_of_exactly_the_margin_names_the_setter_with_confidence_zero() -> None:
    result = stage().identify(two(0.0, MARGIN))
    assert result.is_resolved
    assert result.setter_track == 1
    assert result.confidence == 0.0


@pytest.mark.parametrize(
    "lead_in_margins, confidence",
    [(1.0, 0.0), (1.5, 0.5), (1.75, 0.75), (2.0, 1.0), (4.0, 1.0)],
)
def test_confidence_is_how_far_the_lead_cleared_the_margin_capped_at_one(
    lead_in_margins: float, confidence: float
) -> None:
    setter = MARGIN / 2
    result = stage().identify(two(setter, setter + lead_in_margins * MARGIN))
    assert result.is_resolved
    assert result.confidence == confidence


def test_the_lead_is_over_the_second_candidate_not_the_last() -> None:
    dataset = build([
        (near(1), still(0.0)),
        (near(2), still(MARGIN / 2)),
        (near(3), still(FAR_AWAY)),
    ])
    result = stage().identify(dataset)
    assert not result.is_resolved
    assert "leads track 2 by" in result.notes[0]


def test_candidates_are_listed_nearest_first_whatever_order_the_players_came_in() -> None:
    dataset = build([
        (near(3), still(FAR_AWAY)),
        (near(1), still(MARGIN)),
        (near(2), still(0.0)),
    ])
    result = stage().identify(dataset)
    assert [c.track_id for c in result.candidates] == [2, 1, 3]
    assert [c.distance for c in result.candidates] == [0.0, MARGIN, FAR_AWAY]


def test_candidates_at_the_same_distance_are_listed_by_track_id() -> None:
    dataset = build([
        (near(9), still(MARGIN)),
        (near(4), still(MARGIN)),
        (near(7), still(0.0)),
        (near(2), still(FAR_AWAY)),
    ])
    result = stage().identify(dataset)
    assert [c.track_id for c in result.candidates] == [7, 4, 9, 2]


def test_a_tie_for_nearest_is_unresolved_and_the_lower_track_id_is_named_first() -> None:
    dataset = build([(near(8), still(0.0)), (near(3), still(0.0))])
    result = stage().identify(dataset)
    assert not result.is_resolved
    assert result.notes[0].startswith("track 3 is nearest")
    assert "leads track 8 by 0.00 m" in result.notes[0]


# =============================================================================
# The rival shares a frame with the first: FR-5 splits one player into
# consecutive tracks, and two tracks never seen together may be one player
# =============================================================================

# The window split into two halves that share no frame, each long enough under
# MIN_SEEN to make a candidate: one player's track before a break, and after.
EARLY = WINDOW[:FEWEST_SEEN]
LATE = WINDOW[FEWEST_SEEN:]
# The last frame of the early half, which a track seen in it shares with EARLY.
SHARED = EARLY[-1]

NEVER_SEEN_WITH = "never seen with"


def apart_note(skipped: list[int], first: int) -> str:
    """The clause naming candidates skipped for sharing no frame with the first."""
    return f"tracks {skipped} are never seen with track {first} and may be the same player"


def test_two_consecutive_tracks_of_one_player_do_not_refuse_the_setter() -> None:
    # Track 1 is the setter until a break, track 2 the same setter after it.
    # Ranked as rivals they would lead each other by a quarter metre; the lead
    # is over track 3, the nearest track ever seen with track 1.
    # The precondition: the halves share no frame and each makes a candidate.
    assert not set(EARLY) & set(LATE)
    assert min(len(EARLY), len(LATE)) >= FEWEST_SEEN
    rival = MARGIN * 1.5
    dataset = build([
        (near(1), seen_only(still(0.0), EARLY)),
        (near(2), seen_only(still(MARGIN / 2), LATE)),
        (near(3), still(rival)),
    ])
    result = stage().identify(dataset)
    assert result.is_resolved
    assert result.setter_track == 1
    assert result.confidence == rival / MARGIN - 1.0
    assert [c.track_id for c in result.candidates] == [1, 2, 3]
    note = result.notes[0]
    assert f"leading track 3 by {rival:.2f} m" in note
    assert note.endswith("; " + apart_note([2], 1))
    assert result.roles == {
        1: PlayerRole.SETTER,
        2: PlayerRole.UNKNOWN,
        3: PlayerRole.UNKNOWN,
    }


def test_the_skipped_track_is_written_unknown_and_the_first_setter() -> None:
    dataset = build([
        (near(1), seen_only(still(0.0), EARLY)),
        (near(2), seen_only(still(MARGIN / 2), LATE)),
        (near(3), still(FAR_AWAY)),
    ])
    written = apply_roles(dataset, stage().identify(dataset))
    assert roles_of(written) == {
        1: PlayerRole.SETTER,
        2: PlayerRole.UNKNOWN,
        3: PlayerRole.UNKNOWN,
    }


def test_every_track_ahead_of_the_rival_that_never_meets_the_first_is_named() -> None:
    # Tracks 2 and 3 are seen with each other but never with track 1, so 3 is
    # not a rival for sharing frames with 2: only sharing with the first counts.
    dataset = build([
        (near(1), seen_only(still(0.0), EARLY)),
        (near(2), seen_only(still(MARGIN / 4), LATE)),
        (near(3), seen_only(still(MARGIN / 2), LATE)),
        (near(4), still(FAR_AWAY)),
    ])
    result = stage().identify(dataset)
    assert result.is_resolved
    assert result.setter_track == 1
    assert f"leading track 4 by {FAR_AWAY:.2f} m" in result.notes[0]
    assert result.notes[0].endswith("; " + apart_note([2, 3], 1))


def test_a_track_that_never_meets_the_first_but_ranks_behind_the_rival_is_not_named() -> None:
    dataset = build([
        (near(1), seen_only(still(0.0), EARLY)),
        (near(2), still(FAR_AWAY)),
        (near(3), seen_only(still(FAR_AWAY + MARGIN), LATE)),
    ])
    result = stage().identify(dataset)
    assert result.is_resolved
    assert f"leading track 2 by {FAR_AWAY:.2f} m" in result.notes[0]
    assert NEVER_SEEN_WITH not in result.notes[0]


def test_one_shared_frame_makes_a_rival() -> None:
    # Track 2 is seen from the early half's last frame on: one frame with track 1.
    late_from_shared = [SHARED, *LATE]
    dataset = build([
        (near(1), seen_only(still(0.0), EARLY)),
        (near(2), seen_only(still(MARGIN / 2), late_from_shared)),
        (near(3), still(FAR_AWAY)),
    ])
    result = stage().identify(dataset)
    assert result.candidates[1].frames & result.candidates[0].frames == {SHARED}
    assert not result.is_resolved
    assert f"leads track 2 by {MARGIN / 2:.2f} m, under the {MARGIN:g} m margin" in result.notes[0]
    assert NEVER_SEEN_WITH not in result.notes[0]


def test_a_rival_seen_in_a_single_frame_of_the_window_is_still_a_rival() -> None:
    lenient = stage(**{CONFIG_KEY_MIN_SEEN_FRACTION: 1 / WINDOW_FRAME_COUNT})
    dataset = build([
        (near(1), still(0.0)),
        (near(2), seen_only(still(MARGIN / 2), [SHARED])),
        (near(3), still(FAR_AWAY)),
    ])
    result = lenient.identify(dataset)
    assert result.candidates[1].seen == 1
    assert not result.is_resolved
    assert "leads track 2 by" in result.notes[0]


def test_a_skipped_track_is_still_named_when_the_rival_is_within_the_margin() -> None:
    rival = MARGIN / 2
    dataset = build([
        (near(1), seen_only(still(0.0), EARLY)),
        (near(2), seen_only(still(MARGIN / 4), LATE)),
        (near(3), still(rival)),
    ])
    result = stage().identify(dataset)
    assert not result.is_resolved
    assert result.confidence == 0.0
    assert result.setter_track is None
    note = result.notes[0]
    assert f"leads track 3 by {rival:.2f} m, under the {MARGIN:g} m margin" in note
    assert note.endswith("; " + apart_note([2], 1))
    assert result.roles == {track: PlayerRole.UNKNOWN for track in (1, 2, 3)}


def test_no_candidate_seen_with_the_first_is_unresolved_because_nothing_shows_a_rival() -> None:
    # However far behind track 2 is, it may be track 1 after a break.
    dataset = build([
        (near(1), seen_only(still(0.0), EARLY)),
        (near(2), seen_only(still(FAR_AWAY), LATE)),
        (near(3, role=PlayerRole.LIBERO), still(MARGIN)),
    ])
    result = stage().identify(dataset)
    assert not result.is_resolved
    assert result.confidence == 0.0
    assert result.setter_track is None
    assert [c.track_id for c in result.candidates] == [1, 2]
    assert result.window == (FIRST, LAST)
    note = result.notes[0]
    assert note.startswith(
        "track 1 is nearest the setting zone after serve contact, but no other "
        "candidate is seen in a frame with it, so nothing shows a rival: "
    )
    assert note.endswith("; " + apart_note([2], 1))
    assert result.roles == {1: PlayerRole.UNKNOWN, 2: PlayerRole.UNKNOWN}


def test_a_candidate_s_frames_are_exactly_the_window_frames_it_was_seen_in() -> None:
    observed = [CONTACT - 1, CONTACT, FIRST, FIRST + 2, LAST, LAST + 1]
    lenient = stage(**{CONFIG_KEY_MIN_SEEN_FRACTION: 1 / WINDOW_FRAME_COUNT})
    dataset = build([
        (near(1), seen_only(still(0.0), observed)),
        (near(2), still(FAR_AWAY)),
    ])
    result = lenient.identify(dataset)
    first, second = result.candidates
    assert first.frames == frozenset({FIRST, FIRST + 2, LAST})
    assert first.seen == len(first.frames)
    assert second.frames == frozenset(WINDOW)


def test_when_every_candidate_meets_the_first_the_lead_is_over_the_second() -> None:
    # Track 2 shares only part of the window with track 1, which is enough.
    dataset = build([
        (near(1), still(0.0)),
        (near(2), seen_only(still(MARGIN * 1.5), LATE)),
        (near(3), still(FAR_AWAY)),
    ])
    result = stage().identify(dataset)
    assert result.is_resolved
    assert result.confidence == 0.5
    assert result.notes == (
        f"track 1 stays nearest the setting zone over frames {FIRST}-{LAST} after serve "
        f"contact, leading track 2 by {MARGIN * 1.5:.2f} m: "
        f"track 1 median 0.00 m, seen in {WINDOW_FRAME_COUNT} of {WINDOW_FRAME_COUNT} "
        f"frames; track 2 median {MARGIN * 1.5:.2f} m, seen in {len(LATE)} of "
        f"{WINDOW_FRAME_COUNT} frames; track 3 median {FAR_AWAY:.2f} m, seen in "
        f"{WINDOW_FRAME_COUNT} of {WINDOW_FRAME_COUNT} frames",
    )


@pytest.mark.parametrize("scene", [resolved_scene, unresolved_scene], ids=["resolved", "unresolved"])
def test_scenes_where_everyone_is_seen_together_carry_no_never_seen_with_note(
    scene: Callable[[], Dataset],
) -> None:
    result = stage().identify(scene())
    assert len(result.notes) == 1
    assert NEVER_SEEN_WITH not in result.notes[0]
    assert "may be the same player" not in result.notes[0]


# =============================================================================
# Roles, and what the stage does not do
# =============================================================================


def test_resolved_the_setter_is_setter_and_every_other_analysed_player_unknown() -> None:
    result = stage().identify(resolved_scene())
    assert result.is_resolved
    assert result.roles == {
        1: PlayerRole.SETTER,
        2: PlayerRole.UNKNOWN,
        3: PlayerRole.UNKNOWN,
        5: PlayerRole.UNKNOWN,
    }


def test_unresolved_on_the_margin_every_analysed_player_but_the_libero_is_unknown() -> None:
    result = stage().identify(unresolved_scene())
    assert not result.is_resolved
    assert result.roles == {1: PlayerRole.UNKNOWN, 2: PlayerRole.UNKNOWN, 5: PlayerRole.UNKNOWN}


def test_unresolved_with_one_candidate_every_analysed_player_but_the_libero_is_unknown() -> None:
    dataset = build([
        (near(1), still(0.0)),
        (near(2), seen_only(still(MARGIN), WINDOW[:1])),
        (near(3, role=PlayerRole.LIBERO), still(0.0)),
    ])
    result = stage().identify(dataset)
    assert not result.is_resolved
    assert result.roles == {1: PlayerRole.UNKNOWN, 2: PlayerRole.UNKNOWN}


def test_unresolved_before_measuring_names_no_role_and_writes_none() -> None:
    dataset = two(0.0, FAR_AWAY, contact=None)
    result = stage().identify(dataset)
    assert result.roles == {}
    assert roles_of(apply_roles(dataset, result)) == roles_of(dataset)


def test_applying_a_resolved_result_writes_setter_and_unknown_only() -> None:
    dataset = resolved_scene()
    written = apply_roles(dataset, stage().identify(dataset))
    assert roles_of(written) == {
        1: PlayerRole.SETTER,
        2: PlayerRole.UNKNOWN,
        3: PlayerRole.UNKNOWN,
        4: PlayerRole.LIBERO,
        5: PlayerRole.UNKNOWN,
        6: None,
        7: PlayerRole.LIBERO,
    }


def test_applying_an_unresolved_result_writes_unknown_and_no_setter() -> None:
    dataset = unresolved_scene()
    written = apply_roles(dataset, stage().identify(dataset))
    assert roles_of(written) == {
        1: PlayerRole.UNKNOWN,
        2: PlayerRole.UNKNOWN,
        4: PlayerRole.LIBERO,
        5: PlayerRole.UNKNOWN,
        6: None,
    }


def test_applying_leaves_the_libero_and_the_other_team_exactly_as_they_were() -> None:
    for dataset in (resolved_scene(), unresolved_scene()):
        written = apply_roles(dataset, stage().identify(dataset))
        untouched = [
            p for p in dataset.players if p.team is FAR or p.role is PlayerRole.LIBERO
        ]
        assert [p for p in written.players if p in untouched] == untouched
        assert len(written.players) == len(dataset.players)


def test_applying_ignores_a_named_track_on_the_other_side() -> None:
    dataset = resolved_scene()
    result = SetterResult(
        side=NEAR, is_resolved=True, confidence=1.0, notes=(),
        setter_track=6, roles={6: PlayerRole.SETTER},
    )
    assert roles_of(apply_roles(dataset, result))[6] is None


def test_applying_never_changes_a_libero_even_when_a_result_names_its_track() -> None:
    dataset = resolved_scene()
    result = SetterResult(
        side=NEAR, is_resolved=True, confidence=1.0, notes=(),
        setter_track=4, roles={4: PlayerRole.SETTER, 1: PlayerRole.UNKNOWN},
    )
    roles = roles_of(apply_roles(dataset, result))
    assert roles[4] is PlayerRole.LIBERO
    assert roles[1] is PlayerRole.UNKNOWN


def test_a_rerun_replaces_a_stale_setter_so_only_one_remains() -> None:
    dataset = build([
        (near(1), still(0.0)),
        (near(2, role=PlayerRole.SETTER), still(FAR_AWAY)),
    ])
    written = apply_roles(dataset, stage().identify(dataset))
    assert [p.track_id for p in written.players if p.role is PlayerRole.SETTER] == [1]


def test_the_stage_names_no_role_but_setter_and_unknown() -> None:
    result = stage().identify(resolved_scene())
    assert set(result.roles.values()) == {PlayerRole.SETTER, PlayerRole.UNKNOWN}


def test_the_stage_reads_no_slots() -> None:
    # Stale slots from the retired FR-9 route: one puts track 2 in the setter's
    # slot for rotation 1. The answer must be the same as with no slots.
    entries = [(near(1), still(0.0)), (near(2), still(FAR_AWAY)), (near(3), still(FAR_AWAY))]
    slotted = [
        (replace(player, slot=slot), path)
        for (player, path), slot in zip(entries, (4, 1, 2))
    ]
    plain = stage().identify(build(entries))
    stale = stage().identify(build(slotted))
    assert stale == plain


def test_applying_roles_writes_no_slot_so_no_rotation_is_derived() -> None:
    dataset = resolved_scene()
    written = apply_roles(dataset, stage().identify(dataset))
    assert all(p.slot is None for p in written.players)
    assert written.rotation() is None


def test_role_of_answers_none_for_a_track_given_no_role() -> None:
    result = stage().identify(resolved_scene())
    assert result.role_of(1) is PlayerRole.SETTER
    assert result.role_of(4) is None
    assert result.role_of(6) is None


# =============================================================================
# The measured numbers in the docstring and the config
# =============================================================================


def test_the_shipped_values_here_are_the_ones_in_the_config_file() -> None:
    from src.config.loader import load_config

    config = load_config(REPO_ROOT / "config" / "default.yaml")
    assert {key: config.get(key) for key in ALL_KEYS} == SHIPPED


def test_the_shipped_margin_is_under_the_lead_measured_on_both_clips() -> None:
    leads = (
        RALLY_0001_NEXT_METRES - RALLY_0001_SETTER_METRES,
        RALLY_0011_NEXT_METRES - RALLY_0011_SETTER_METRES,
    )
    assert SHIPPED[CONFIG_KEY_AMBIGUITY_MARGIN] <= min(leads)


def test_the_shipped_window_ends_before_the_set_on_both_clips() -> None:
    assert SHIPPED[CONFIG_KEY_CONVERGENCE_WINDOW] < min(
        RALLY_0001_SET_SECONDS, RALLY_0011_SET_SECONDS
    )


def test_the_shipped_seen_fraction_keeps_every_measured_candidate() -> None:
    fewest = SHIPPED[CONFIG_KEY_MIN_SEEN_FRACTION] * MEASURED_WINDOW_FRAMES
    assert MEASURED_OTHER_SEEN_LOWEST >= fewest
    assert MEASURED_SETTER_SEEN_LOWEST >= fewest


@pytest.mark.parametrize(
    "setter, other",
    [
        (RALLY_0001_SETTER_METRES, RALLY_0001_NEXT_METRES),
        (RALLY_0011_SETTER_METRES, RALLY_0011_NEXT_METRES),
    ],
    ids=["rally_0001", "rally_0011"],
)
def test_the_measured_medians_name_the_setter_under_the_shipped_values(
    setter: float, other: float
) -> None:
    contact = int(REFERENCE_FRAME_RATE)
    frames = range(0, contact + 3 * int(REFERENCE_FRAME_RATE))
    dataset = two(
        setter, other, frames=frames, contact=contact,
        seconds_per_index=1.0 / REFERENCE_FRAME_RATE,
    )
    result = SetterIdentifier(StubConfig(SHIPPED)).identify(dataset)
    assert result.is_resolved
    assert result.setter_track == 1
    margin = SHIPPED[CONFIG_KEY_AMBIGUITY_MARGIN]
    assert result.confidence == pytest.approx(min(1.0, (other - setter) / margin - 1.0))


# =============================================================================
# The package and the CLI
# =============================================================================


def test_the_package_exports_the_stage_and_not_its_composition_root() -> None:
    assert set(package.__all__) == {
        "Candidate", "ConfigLike", "SetterError", "SetterIdentifier",
        "SetterResult", "apply_roles",
    }
    assert not hasattr(package, "main")


def write_config(path: Path, values: Mapping[str, object]) -> Path:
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


@pytest.fixture(name="resolved_file")
def resolved_file_fixture(tmp_path: Path) -> Path:
    return write_dataset(resolved_scene(), tmp_path / "resolved.json")


@pytest.fixture(name="unresolved_file")
def unresolved_file_fixture(tmp_path: Path) -> Path:
    return write_dataset(unresolved_scene(), tmp_path / "unresolved.json")


def test_the_cli_exits_zero_and_prints_the_setter_window_candidates_and_roles(
    resolved_file: Path, config_file: Path, capsys
) -> None:
    assert main([str(resolved_file), "--config", str(config_file)]) == EXIT_RESOLVED
    summary = json.loads(capsys.readouterr().out)
    assert summary["isResolved"] is True
    assert summary["side"] == NEAR.value
    assert summary["setterTrack"] == 1
    assert summary["window"] == [FIRST, LAST]
    assert summary["candidates"] == [
        {"trackId": 1, "distance": MARGIN / 2, "seen": WINDOW_FRAME_COUNT},
        {"trackId": 2, "distance": FAR_AWAY, "seen": WINDOW_FRAME_COUNT},
        {"trackId": 3, "distance": FAR_AWAY + MARGIN, "seen": WINDOW_FRAME_COUNT},
    ]
    assert summary["roles"] == {
        "1": PlayerRole.SETTER.value, "2": PlayerRole.UNKNOWN.value,
        "3": PlayerRole.UNKNOWN.value, "5": PlayerRole.UNKNOWN.value,
    }
    assert summary["confidence"] == 1.0
    assert summary["notes"][0].startswith("track 1 stays nearest the setting zone")
    assert "rotation" not in summary


def test_the_cli_exits_two_when_the_setter_cannot_be_named(
    unresolved_file: Path, config_file: Path, capsys
) -> None:
    assert main([str(unresolved_file), "--config", str(config_file)]) == EXIT_UNRESOLVED
    summary = json.loads(capsys.readouterr().out)
    assert summary["isResolved"] is False
    assert summary["setterTrack"] is None
    assert summary["confidence"] == 0.0
    assert [c["trackId"] for c in summary["candidates"]] == [1, 2]
    assert "under the" in summary["notes"][0]


def test_the_cli_exits_two_on_a_dataset_with_no_serve_contact(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    path = write_dataset(two(0.0, FAR_AWAY, contact=None), tmp_path / "unserved.json")
    assert main([str(path), "--config", str(config_file)]) == EXIT_UNRESOLVED
    summary = json.loads(capsys.readouterr().out)
    assert summary["window"] is None
    assert summary["notes"][0].startswith("no serve contact")


def test_the_cli_exits_one_on_a_dataset_with_no_analysed_team(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    path = write_dataset(two(0.0, FAR_AWAY, analysed=None), tmp_path / "unmarked.json")
    assert main([str(path), "--config", str(config_file)]) == EXIT_FAILED
    assert "no team marked as analysed" in capsys.readouterr().err


def test_the_cli_exits_one_on_a_missing_file(tmp_path: Path, config_file: Path, capsys) -> None:
    assert main([str(tmp_path / "absent.json"), "--config", str(config_file)]) == EXIT_FAILED
    assert capsys.readouterr().err.startswith("error:")


def test_the_cli_exits_one_on_a_file_that_is_not_json(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json")
    assert main([str(path), "--config", str(config_file)]) == EXIT_FAILED
    assert "is not valid JSON" in capsys.readouterr().err


def test_the_cli_exits_one_on_a_config_file_that_does_not_exist(
    tmp_path: Path, resolved_file: Path, capsys
) -> None:
    absent = tmp_path / "absent.yaml"
    assert main([str(resolved_file), "--config", str(absent)]) == EXIT_FAILED
    assert capsys.readouterr().err.startswith("error:")


@pytest.mark.parametrize("key", ALL_KEYS)
def test_the_cli_exits_one_when_the_config_lacks_a_key(
    tmp_path: Path, resolved_file: Path, key: str, capsys
) -> None:
    config = write_config(tmp_path / "partial.yaml", {k: v for k, v in SETTINGS.items() if k != key})
    assert main([str(resolved_file), "--config", str(config)]) == EXIT_FAILED
    assert key in capsys.readouterr().err


def test_the_cli_exits_one_when_a_threshold_is_out_of_range(
    tmp_path: Path, resolved_file: Path, capsys
) -> None:
    config = write_config(tmp_path / "bad.yaml", {**SETTINGS, CONFIG_KEY_AMBIGUITY_MARGIN: 0})
    assert main([str(resolved_file), "--config", str(config)]) == EXIT_FAILED
    assert f"{CONFIG_KEY_AMBIGUITY_MARGIN} must be a positive number, got 0" in (
        capsys.readouterr().err
    )


def test_the_cli_exits_one_when_the_seen_fraction_is_above_one(
    tmp_path: Path, resolved_file: Path, capsys
) -> None:
    config = write_config(tmp_path / "bad.yaml", {**SETTINGS, CONFIG_KEY_MIN_SEEN_FRACTION: 2})
    assert main([str(resolved_file), "--config", str(config)]) == EXIT_FAILED
    assert f"{CONFIG_KEY_MIN_SEEN_FRACTION} must be at most 1" in capsys.readouterr().err


def test_the_cli_writes_the_same_summary_to_an_output_file(
    tmp_path: Path, resolved_file: Path, config_file: Path, capsys
) -> None:
    output = tmp_path / "nested" / "summary.json"
    main([str(resolved_file), "--config", str(config_file), "--output", str(output)])
    assert output.read_text(encoding="utf-8") == capsys.readouterr().out


def test_the_cli_writes_the_roles_back(
    tmp_path: Path, resolved_file: Path, config_file: Path
) -> None:
    target = tmp_path / "nested" / "roles.json"
    assert main(
        [str(resolved_file), "--config", str(config_file), "--write", str(target)]
    ) == EXIT_RESOLVED
    assert roles_of(read_dataset(target)) == roles_of(
        apply_roles(resolved_scene(), stage().identify(resolved_scene()))
    )
    assert roles_of(read_dataset(target))[1] is PlayerRole.SETTER


def test_the_cli_writes_an_unresolved_run_as_unknown_roles(
    tmp_path: Path, unresolved_file: Path, config_file: Path
) -> None:
    target = tmp_path / "roles.json"
    assert main(
        [str(unresolved_file), "--config", str(config_file), "--write", str(target)]
    ) == EXIT_UNRESOLVED
    roles = roles_of(read_dataset(target))
    assert PlayerRole.SETTER not in roles.values()
    assert roles == {
        1: PlayerRole.UNKNOWN, 2: PlayerRole.UNKNOWN, 4: PlayerRole.LIBERO,
        5: PlayerRole.UNKNOWN, 6: None,
    }


def test_the_cli_writes_nothing_without_write(
    tmp_path: Path, resolved_file: Path, config_file: Path
) -> None:
    before = sorted(tmp_path.rglob("*"))
    main([str(resolved_file), "--config", str(config_file)])
    assert sorted(tmp_path.rglob("*")) == before


def test_the_cli_reads_the_shipped_config_by_default(
    tmp_path: Path, resolved_file: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    assert main([str(resolved_file)]) == EXIT_RESOLVED
    assert json.loads(capsys.readouterr().out)["setterTrack"] == 1


def test_describe_reports_an_unresolved_result_without_inventing_anything() -> None:
    result = SetterResult(side=None, is_resolved=False, confidence=0.0, notes=("why",))
    assert describe(result) == {
        "side": None, "isResolved": False, "setterTrack": None, "window": None,
        "candidates": [], "roles": {}, "confidence": 0.0, "notes": ["why"],
    }


def test_describe_lists_roles_by_track_id_in_order() -> None:
    result = SetterResult(
        side=NEAR, is_resolved=True, confidence=1.0, notes=(), setter_track=10,
        roles={10: PlayerRole.SETTER, 2: PlayerRole.UNKNOWN},
    )
    assert list(describe(result)["roles"]) == ["2", "10"]


def test_the_parser_names_the_module_it_runs_as() -> None:
    assert build_parser().prog == "python -m src.setter"


def test_python_dash_m_runs_the_cli(tmp_path: Path) -> None:
    path = write_dataset(resolved_scene(), tmp_path / "resolved.json")
    completed = subprocess.run(
        [sys.executable, "-m", "src.setter", str(path)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == EXIT_RESOLVED, completed.stderr
    assert json.loads(completed.stdout)["setterTrack"] == 1
