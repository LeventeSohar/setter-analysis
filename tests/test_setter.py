"""
Tests for FR-10, SetterIdentifier: the setter from the libero's two candidates
(stage E) and all six roles from the setter's slot (stage F).

No video, no model, no config file and no other stage (NFR-R8). Datasets are
built in memory, or read from the committed serve-receive fixture files, and the
config is a stub keyed on the module's exported constants. The CLI tests at the
bottom do load a config file, because the CLI is the composition root and
loading one is its job.

The synthetic scenes are built in units of the stub's own thresholds, so every
claim reads as a multiple of one of them:

* positions are placed at a stated distance from the setting zone centre, which
  ``CourtModel.setting_zone_centre`` supplies, along the line towards the near
  baseline, so a distance is exact;
* a mover stands at one distance for the first half of the convergence window
  and at another for the second, so its fall is the difference, exactly;
* falls are stated in units of ``MARGIN`` and starts in units of ``RADIUS``.

Two windows are tested. ``build`` writes no serve contact, so every scene built
with it exercises the fallback, halves of a window from the formation's first
frame; ``anchored`` sets ``Dataset.serve_contact`` and exercises the window split
at contact. The committed fixture files carry a serve contact, so the fixture
tests run the anchored path unless a test takes the contact out.

The test thresholds are round numbers, not the shipped ones, so a boundary case
lands exactly on the boundary in floating point. The fixture tests use the
shipped values instead, named below with where they come from.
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
from src.courtmodel.model import BACK_ROW_SLOTS, FRONT_ROW_SLOTS, SLOT_COUNT, CourtModel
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
    CONFIG_KEY_MIN_RUNNER_CLOSE,
    CONFIG_KEY_SETTING_ZONE_RADIUS,
    Candidate,
    Route,
    SetterError,
    SetterIdentifier,
    SetterResult,
    apply_roles,
)
from tests.fixtures import serve_receive_5_1

REPO_ROOT = Path(__file__).resolve().parent.parent

NEAR = CourtSide.NEAR
FAR = CourtSide.FAR

ALL_KEYS = (
    CONFIG_KEY_CONVERGENCE_WINDOW,
    CONFIG_KEY_SETTING_ZONE_RADIUS,
    CONFIG_KEY_AMBIGUITY_MARGIN,
    CONFIG_KEY_MIN_RUNNER_CLOSE,
)

# Test thresholds: round, so "exactly at the threshold" is exact.
WINDOW_SECONDS = 1.0
RADIUS = 1.0
MARGIN = 0.5
# The runner check's own threshold. Deliberately not MARGIN, so a test of the
# veto cannot pass while the stage reads the ambiguity margin instead.
RUNNER_CLOSE = 2 * MARGIN
SETTINGS: dict[str, object] = {
    CONFIG_KEY_CONVERGENCE_WINDOW: WINDOW_SECONDS,
    CONFIG_KEY_SETTING_ZONE_RADIUS: RADIUS,
    CONFIG_KEY_AMBIGUITY_MARGIN: MARGIN,
    CONFIG_KEY_MIN_RUNNER_CLOSE: RUNNER_CLOSE,
}

# The shipped values in config/default.yaml, for the fixture tests. Starting
# values; the runner close must sit between rally_0001's largest non-runner
# close and the fixture runner's, which
# test_the_shipped_runner_close_sits_between_rally_0001_and_the_fixture_runner
# checks; the margin must stay under the fixture's thinnest decisive fall, which
# test_the_shipped_margin_sits_under_the_fixture_s_thinnest_decisive_gap checks
# rather than trusting this comment, and
# test_the_shipped_values_here_are_the_ones_in_the_config_file checks they have
# not drifted from the file.
SHIPPED: dict[str, object] = {
    CONFIG_KEY_CONVERGENCE_WINDOW: 1.5,
    CONFIG_KEY_SETTING_ZONE_RADIUS: 1.5,
    CONFIG_KEY_AMBIGUITY_MARGIN: 0.5,
    CONFIG_KEY_MIN_RUNNER_CLOSE: 0.5,
}

# A test frame rate, round so the window's last frame is exact.
FRAME_RATE = 10.0
# The window runs from its first frame's time to that time plus the window, both
# ends included.
WINDOW_FRAMES = int(WINDOW_SECONDS * FRAME_RATE) + 1
# The second half of a window's observations starts this many frames in.
HALF = WINDOW_FRAMES // 2
# Three windows' worth of frames, so there is always clip after the window.
CLIP = range(0, 3 * WINDOW_FRAMES)
# The serve contact of the anchored scenes: the last frame of the fallback's
# window, so the fallback sees only the formation, as the module docstring says
# happens on rally_0001, and the anchored window sees the run after it.
CONTACT = WINDOW_FRAMES - 1
# The last frame of the anchored window: contact plus the configured seconds.
AFTER_LAST = CONTACT + WINDOW_FRAMES - 1

COURT = CourtModel()
ZONE = COURT.setting_zone_centre(NEAR)
SLOTS = tuple(range(1, SLOT_COUNT + 1))

LIBERO_SLOT = 1
CANDIDATE_SLOTS = tuple(
    COURT.setter_slot(rotation)
    for rotation in COURT.candidate_rotations_for_libero_slot(LIBERO_SLOT)
)
FRONT_CANDIDATE = next(slot for slot in CANDIDATE_SLOTS if slot in FRONT_ROW_SLOTS)
BACK_CANDIDATE = next(slot for slot in CANDIDATE_SLOTS if slot in BACK_ROW_SLOTS)
# The slots FR-9 leaves empty in the disputed tests: the back-row candidate and
# one other non-libero slot, as on rally_0001.
DISPUTED_SLOTS = (BACK_CANDIDATE, next(
    slot for slot in SLOTS if slot not in CANDIDATE_SLOTS and slot != LIBERO_SLOT
))
DISPUTED_TRACKS = (101, 102)

# Far enough from the zone that no threshold reaches it.
FAR_AWAY = 4.0 * RADIUS
WILD = Point(x=ZONE.x + 50.0, y=ZONE.y - 50.0)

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


def shipped_stage() -> SetterIdentifier:
    return SetterIdentifier(StubConfig(SHIPPED))


def with_key(key: str, value: object) -> SetterIdentifier:
    return SetterIdentifier(StubConfig({**SETTINGS, key: value}))


def track_id(slot: int) -> int:
    """Track ``10 + slot``, so an answer reads as its slot."""
    return 10 + slot


# -- Paths --------------------------------------------------------------------


def at(distance: float) -> Point:
    """The point ``distance`` metres from the setting zone, towards the baseline."""
    return Point(x=ZONE.x, y=ZONE.y - distance)


def still(distance: float) -> Path_:
    return lambda _frame: at(distance)


def standing(point: Point) -> Path_:
    return lambda _frame: point


def approach(start: float, end: float, first: int = 0) -> Path_:
    """At ``start`` for the window's first half, at ``end`` from its second half on."""
    return lambda frame: at(start) if frame < first + HALF else at(end)


def runs_at_contact(start: float, end: float, contact: int = CONTACT) -> Path_:
    """At ``start`` up to and including ``contact``, at ``end`` from the frame after."""
    return lambda frame: at(start) if frame <= contact else at(end)


def seen_only(path: Path_, frames: Iterable[int]) -> Path_:
    """The same path, observed only in some frames."""
    keep = set(frames)
    return lambda frame: path(frame) if frame in keep else None


def with_wild(path: Path_, wild_frame: int) -> Path_:
    """The same path, with one reading at ``WILD``."""
    return lambda frame: WILD if frame == wild_frame else path(frame)


# -- Dataset builders ---------------------------------------------------------


def build(
    entries: Iterable[tuple[Player, Optional[Path_]]],
    frames: Iterable[int] = CLIP,
    analysed: Optional[CourtSide] = NEAR,
    frame_rate: float = FRAME_RATE,
) -> Dataset:
    """A dataset holding each player, observed wherever its path gives a point."""
    frame_list = [Frame(index=i, timestamp=i / frame_rate) for i in frames]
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
            duration=len(frame_list) / frame_rate,
            frame_rate=frame_rate,
            resolution=Size(width=1280, height=720),
        ),
        calibration=None,
        frames=frame_list,
        observations=observations,
        players=[player for player, _ in entries],
        teams=teams,
    )


def lineup_entries(
    paths: Mapping[int, Path_],
    libero_slot: int = LIBERO_SLOT,
    empty: Iterable[int] = (),
    disputed: Optional[Mapping[int, Path_]] = None,
    side: CourtSide = NEAR,
) -> list[tuple[Player, Optional[Path_]]]:
    """Six slotted tracks, as FR-9 writes them, plus any disputed tracks.

    Slot ``s`` is track ``10 + s``; a slot with no path stands still at its
    nominal position. The libero carries role LIBERO and nothing else carries a
    role. Slots in ``empty`` are held by no track; ``disputed`` tracks have no
    slot and role UNKNOWN, as ``apply_slots`` leaves them.
    """
    empty = set(empty)
    entries: list[tuple[Player, Optional[Path_]]] = []
    for slot in SLOTS:
        if slot in empty:
            continue
        role = PlayerRole.LIBERO if slot == libero_slot else None
        path = paths.get(slot, standing(COURT.nominal_position(slot, side)))
        entries.append((Player(track_id(slot), team=side, slot=slot, role=role), path))
    for tid, path in (disputed or {}).items():
        entries.append((Player(tid, team=side, slot=None, role=PlayerRole.UNKNOWN), path))
    return entries


def lineup(paths: Mapping[int, Path_], **kwargs) -> Dataset:
    return build(lineup_entries(paths, **kwargs))


def fallback_note(first: int, last: int) -> str:
    """The first note of a run with no serve contact."""
    return (
        f"convergence window frames {first}-{last} from the formation's first frame: "
        f"the dataset has no serve contact"
    )


def anchored_note(first: int, last: int, contact: int) -> str:
    """The first note of a run anchored at serve contact."""
    return (
        f"convergence window frames {first}-{last}, split at serve contact, frame {contact}"
    )


def anchored(dataset: Dataset, contact: Optional[int] = CONTACT) -> Dataset:
    """The same dataset with FR-29's serve contact written into it."""
    return replace(dataset, serve_contact=contact)


def setter_moves(slot: int, fall_in_margins: float = 4.0) -> Dataset:
    """The candidate in ``slot`` approaches the zone; the other stands far off."""
    other = next(s for s in CANDIDATE_SLOTS if s != slot)
    start = FAR_AWAY
    return lineup({
        slot: approach(start, start - fall_in_margins * MARGIN),
        other: still(FAR_AWAY),
    })


def disputed_scene(
    known: Path_, first: Path_, second: Path_
) -> Dataset:
    """The front candidate known; the back candidate's slot disputed by two tracks."""
    return lineup(
        {FRONT_CANDIDATE: known},
        empty=DISPUTED_SLOTS,
        disputed={DISPUTED_TRACKS[0]: first, DISPUTED_TRACKS[1]: second},
    )


def mirrored(dataset: Dataset) -> Dataset:
    """The same rally seen from the other half: every position turned through the
    court's centre, the analysed team moved to the far side."""
    def turn(point: Point) -> Point:
        return Point(x=COURT.width - point.x, y=COURT.length - point.y)

    return replace(
        dataset,
        observations=[
            replace(o, court_position=turn(o.court_position)) for o in dataset.observations
        ],
        players=[
            replace(p, team=FAR if p.team is NEAR else NEAR) for p in dataset.players
        ],
        teams=[Team(side=NEAR, is_analysed=False), Team(side=FAR, is_analysed=True)],
    )


def fixture_file(rotation: int) -> Dataset:
    """The committed serve-receive file, roles and all."""
    return read_dataset(serve_receive_5_1.fixture_path(rotation))


def as_fr9_writes_it(dataset: Dataset) -> Dataset:
    """The fixture with every role but the libero's taken out, as FR-9 leaves it."""
    return replace(dataset, players=[
        p if p.role is PlayerRole.LIBERO else replace(p, role=None) for p in dataset.players
    ])


# =============================================================================
# 1. Construction
# =============================================================================


def test_construction_reads_exactly_its_four_keys() -> None:
    config = StubConfig(SETTINGS)
    SetterIdentifier(config)
    assert sorted(config.requested) == sorted(ALL_KEYS)


@pytest.mark.parametrize("key", ALL_KEYS)
def test_an_unset_key_fails_at_construction_naming_it(key: str) -> None:
    values = {k: v for k, v in SETTINGS.items() if k != key}
    with pytest.raises(SetterError, match=rf"^{re.escape(key)} is not available: "):
        SetterIdentifier(StubConfig(values))


@pytest.mark.parametrize("key", ALL_KEYS)
@pytest.mark.parametrize("value", [True, False], ids=["true", "false"])
def test_a_boolean_is_refused_where_a_number_is_wanted(key: str, value: bool) -> None:
    with pytest.raises(SetterError, match=rf"^{re.escape(key)} must be a number, got {value}$"):
        with_key(key, value)


@pytest.mark.parametrize("key", ALL_KEYS)
@pytest.mark.parametrize("value", ["1.0", None, [1.0]], ids=["string", "none", "list"])
def test_a_value_that_is_not_a_number_is_refused_naming_its_key(key: str, value: object) -> None:
    with pytest.raises(SetterError, match=rf"^{re.escape(key)} must be a number, got "):
        with_key(key, value)


@pytest.mark.parametrize("key", ALL_KEYS)
@pytest.mark.parametrize(
    "value", [0, 0.0, -1.0, math.nan, math.inf, -math.inf],
    ids=["zero", "zero-float", "negative", "nan", "inf", "minus-inf"],
)
def test_a_number_that_is_not_positive_and_finite_is_refused_naming_its_key(
    key: str, value: float
) -> None:
    with pytest.raises(SetterError, match=rf"^{re.escape(key)} must be a positive number, got "):
        with_key(key, value)


@pytest.mark.parametrize("key", ALL_KEYS)
def test_a_whole_number_is_accepted_where_a_number_is_wanted(key: str) -> None:
    with_key(key, 1)


def test_the_shipped_values_here_are_the_ones_in_the_config_file() -> None:
    """The fixture tests stand for the shipped config; this keeps them honest."""
    from src.config.loader import load_config

    config = load_config(REPO_ROOT / "config" / "default.yaml")
    assert {key: config.get(key) for key in ALL_KEYS} == SHIPPED


def test_a_court_model_is_supplied_when_none_is_given() -> None:
    assert stage().court == CourtModel()


def test_a_given_court_model_supplies_the_setting_zone() -> None:
    """A candidate standing at a moved zone is "already there" only for that court."""
    moved = CourtModel(setting_zone_net_distance=COURT.setting_zone_net_distance + FAR_AWAY)
    centre = moved.setting_zone_centre(NEAR)
    dataset = lineup({FRONT_CANDIDATE: standing(centre), BACK_CANDIDATE: still(2 * FAR_AWAY)})

    custom = SetterIdentifier(StubConfig(SETTINGS), court=moved)
    assert custom.court is moved
    assert custom.identify(dataset).setter_slot == FRONT_CANDIDATE
    assert not stage().identify(dataset).is_resolved


# =============================================================================
# 2. Wiring faults raise; footage reports
# =============================================================================


def test_a_dataset_with_no_analysed_team_raises() -> None:
    dataset = build(lineup_entries({}), analysed=None)
    with pytest.raises(SetterError, match="no team marked as analysed; team separation must run"):
        stage().identify(dataset)


def test_a_dataset_with_no_teams_at_all_raises() -> None:
    dataset = replace(lineup({}), teams=[])
    with pytest.raises(SetterError, match="no team marked as analysed"):
        stage().identify(dataset)


def test_a_slot_outside_the_rotation_reports_unresolved_naming_the_track() -> None:
    entries = lineup_entries({})
    entries.append((Player(99, team=NEAR, slot=SLOT_COUNT + 1), still(FAR_AWAY)))
    result = stage().identify(build(entries))
    assert not result.is_resolved
    assert result.notes == (f"track 99 holds slot {SLOT_COUNT + 1}, not a rotation slot",)


def test_two_tracks_in_one_slot_report_unresolved_naming_both() -> None:
    entries = lineup_entries({})
    entries.append((Player(99, team=NEAR, slot=FRONT_CANDIDATE), still(FAR_AWAY)))
    result = stage().identify(build(entries))
    assert not result.is_resolved
    assert result.notes == (
        f"tracks {track_id(FRONT_CANDIDATE)} and 99 both hold slot {FRONT_CANDIDATE}",
    )


def test_no_libero_reports_unresolved_and_does_not_fall_back_to_convergence() -> None:
    """With no libero there are six candidates, and the stage does not rank six."""
    dataset = setter_moves(FRONT_CANDIDATE)
    dataset.players = [replace(p, role=None) for p in dataset.players]
    result = stage().identify(dataset)
    assert not result.is_resolved
    assert result.notes == (
        "0 slotted tracks are the libero, exactly 1 is needed to narrow the rotation",
    )
    assert result.candidates == ()


def test_two_liberos_report_unresolved() -> None:
    dataset = setter_moves(FRONT_CANDIDATE)
    other_back = next(s for s in BACK_ROW_SLOTS if s not in (LIBERO_SLOT, BACK_CANDIDATE))
    dataset.players = [
        replace(p, role=PlayerRole.LIBERO) if p.slot == other_back else p for p in dataset.players
    ]
    result = stage().identify(dataset)
    assert not result.is_resolved
    assert result.notes[0].startswith("2 slotted tracks are the libero, exactly 1 is needed")


def test_a_libero_off_the_slots_does_not_count() -> None:
    """A libero track FR-9 gave no slot, a later fragment say, narrows nothing."""
    entries = lineup_entries({})
    entries = [(replace(p, role=None) if p.role is PlayerRole.LIBERO else p, path)
               for p, path in entries]
    entries.append((Player(99, team=NEAR, role=PlayerRole.LIBERO), still(FAR_AWAY)))
    result = stage().identify(build(entries))
    assert not result.is_resolved
    assert result.notes[0].startswith("0 slotted tracks are the libero")


@pytest.mark.parametrize("slot", sorted(FRONT_ROW_SLOTS))
def test_a_libero_in_the_front_row_reports_unresolved(slot: int) -> None:
    result = stage().identify(lineup({}, libero_slot=slot))
    assert not result.is_resolved
    assert result.notes == (
        f"the libero (track {track_id(slot)}) is in slot {slot}, a front-row slot, "
        f"which no rotation allows",
    )


def test_an_empty_candidate_slot_with_no_dispute_reports_unresolved() -> None:
    result = stage().identify(lineup({}, empty=(BACK_CANDIDATE,)))
    assert not result.is_resolved
    assert result.notes == (
        f"no track holds slot(s) [{BACK_CANDIDATE}], and FR-9 marked none as disputed",
    )


def test_an_empty_slot_that_is_no_candidate_also_reports_unresolved_with_no_dispute() -> None:
    """Six players or nothing: five slotted tracks and no dispute is not a lineup,
    even when both candidate slots are held and one candidate plainly converges."""
    empty = next(s for s in SLOTS if s not in CANDIDATE_SLOTS and s != LIBERO_SLOT)
    dataset = lineup(
        {FRONT_CANDIDATE: approach(FAR_AWAY, RADIUS / 4), BACK_CANDIDATE: still(FAR_AWAY)},
        empty=(empty,),
    )
    result = stage().identify(dataset)
    assert not result.is_resolved
    assert result.notes == (
        f"no track holds slot(s) [{empty}], and FR-9 marked none as disputed",
    )


def test_every_empty_slot_is_named_in_order() -> None:
    empty = (BACK_CANDIDATE, FRONT_CANDIDATE)
    result = stage().identify(lineup({}, empty=empty))
    assert result.notes == (
        f"no track holds slot(s) {sorted(empty)}, and FR-9 marked none as disputed",
    )


def test_the_empty_slot_check_runs_before_the_libero_check() -> None:
    """With no libero and an empty slot, the note names the empty slot: the
    missing track is the more basic fault, and may be the libero itself."""
    dataset = lineup({}, empty=(LIBERO_SLOT,))
    assert not any(p.role is PlayerRole.LIBERO for p in dataset.players)
    result = stage().identify(dataset)
    assert result.notes == (
        f"no track holds slot(s) [{LIBERO_SLOT}], and FR-9 marked none as disputed",
    )


def test_an_empty_slot_with_a_dispute_goes_on_to_the_libero_check() -> None:
    dataset = lineup(
        {}, libero_slot=SLOT_COUNT + 1, empty=(BACK_CANDIDATE,),
        disputed={DISPUTED_TRACKS[0]: still(FAR_AWAY)},
    )
    result = stage().identify(dataset)
    assert result.notes[0].startswith("0 slotted tracks are the libero")


def test_a_slot_outside_the_rotation_is_reported_before_any_empty_slot() -> None:
    entries = lineup_entries({}, empty=(BACK_CANDIDATE,))
    entries.append((Player(99, team=NEAR, slot=SLOT_COUNT + 1), still(FAR_AWAY)))
    result = stage().identify(build(entries))
    assert result.notes == (f"track 99 holds slot {SLOT_COUNT + 1}, not a rotation slot",)


def test_tracks_never_seen_together_leave_no_window() -> None:
    dataset = lineup({
        FRONT_CANDIDATE: seen_only(still(FAR_AWAY), range(0, HALF)),
        BACK_CANDIDATE: seen_only(still(FAR_AWAY), range(HALF, len(CLIP))),
    })
    result = stage().identify(dataset)
    assert not result.is_resolved
    assert result.notes == (
        "no frame holds every slotted and disputed track, so the convergence window "
        "has no start",
    )
    assert [c.slot for c in result.candidates] == sorted(CANDIDATE_SLOTS)
    assert result.window is None


def test_a_candidate_seen_once_in_the_window_reports_unresolved_with_the_window() -> None:
    dataset = lineup({
        FRONT_CANDIDATE: seen_only(still(FAR_AWAY), [0, *range(WINDOW_FRAMES, len(CLIP))]),
        BACK_CANDIDATE: still(FAR_AWAY),
    })
    result = stage().identify(dataset)
    assert not result.is_resolved
    assert result.notes == (
        f"track(s) [{track_id(FRONT_CANDIDATE)}] in slot {FRONT_CANDIDATE} have fewer than "
        f"two observations in the convergence window",
    )
    assert result.window == (0, WINDOW_FRAMES - 1)


def test_an_unresolved_result_carries_nothing_a_later_stage_could_use() -> None:
    result = stage().identify(lineup({}, empty=(BACK_CANDIDATE,)))
    assert result.setter_track is None
    assert result.setter_slot is None
    assert result.rotation is None
    assert result.route is None
    assert result.roles == {}
    assert result.confidence == 0.0
    assert result.side is NEAR


def test_a_dataset_with_no_players_reports_rather_than_raises() -> None:
    result = stage().identify(build([]))
    assert not result.is_resolved
    assert result.notes == (
        f"no track holds slot(s) {list(SLOTS)}, and FR-9 marked none as disputed",
    )


# =============================================================================
# 3. The ordinary case
# =============================================================================


@pytest.mark.parametrize("slot", CANDIDATE_SLOTS)
def test_the_candidate_that_approaches_is_named_the_setter(slot: int) -> None:
    result = stage().identify(setter_moves(slot))
    assert result.is_resolved
    assert result.setter_track == track_id(slot)
    assert result.setter_slot == slot
    assert result.route is Route.CONVERGENCE


@pytest.mark.parametrize("slot", CANDIDATE_SLOTS)
def test_the_rotation_is_the_setter_s_slot(slot: int) -> None:
    result = stage().identify(setter_moves(slot))
    assert result.rotation == result.setter_slot == slot


@pytest.mark.parametrize("slot", CANDIDATE_SLOTS)
def test_every_slotted_track_gets_the_role_its_slot_has_in_that_rotation(slot: int) -> None:
    result = stage().identify(setter_moves(slot))
    expected = COURT.roles_by_slot(slot)
    assert result.roles == {track_id(s): expected[s] for s in SLOTS}
    assert result.role_of(track_id(slot)) is PlayerRole.SETTER
    assert result.role_of(track_id(LIBERO_SLOT)) is PlayerRole.LIBERO


@pytest.mark.parametrize("libero_slot", sorted(BACK_ROW_SLOTS))
def test_every_back_row_libero_slot_narrows_to_its_own_two_candidates(libero_slot: int) -> None:
    rotations = COURT.candidate_rotations_for_libero_slot(libero_slot)
    candidates = sorted(COURT.setter_slot(r) for r in rotations)
    mover, other = candidates
    dataset = lineup(
        {mover: approach(FAR_AWAY, RADIUS / 4), other: still(FAR_AWAY)},
        libero_slot=libero_slot,
    )
    result = stage().identify(dataset)
    assert [c.slot for c in result.candidates] == candidates
    assert result.setter_slot == mover


@pytest.mark.parametrize("rotation", SLOTS)
def test_every_fixture_file_names_the_setter_the_file_records(rotation: int) -> None:
    dataset = fixture_file(rotation)
    setter = next(p for p in dataset.players if p.role is PlayerRole.SETTER)
    result = shipped_stage().identify(as_fr9_writes_it(dataset))
    assert result.is_resolved
    assert result.setter_track == setter.track_id
    assert result.rotation == dataset.rotation() == rotation


@pytest.mark.parametrize("rotation", SLOTS)
def test_every_fixture_file_s_roles_are_derived_exactly(rotation: int) -> None:
    dataset = fixture_file(rotation)
    result = shipped_stage().identify(as_fr9_writes_it(dataset))
    assert result.roles == {p.track_id: p.role for p in dataset.players}


@pytest.mark.parametrize("rotation", SLOTS)
def test_the_far_side_is_read_against_its_own_setting_zone(rotation: int) -> None:
    near = as_fr9_writes_it(fixture_file(rotation))
    expected = shipped_stage().identify(near)
    result = shipped_stage().identify(mirrored(near))
    assert result.side is FAR
    assert result.setter_track == expected.setter_track
    assert result.roles == expected.roles
    assert result.route is expected.route
    for got, want in zip(result.candidates, expected.candidates):
        assert got.start == pytest.approx(want.start)
        assert got.fall == pytest.approx(want.fall)


# =============================================================================
# 4. The claims in the docstrings
# =============================================================================

# -- "ranking by how far a player travelled, never by where it ends up" -------


def test_the_candidate_that_travelled_is_named_not_the_one_that_ends_nearer() -> None:
    dataset = lineup({
        FRONT_CANDIDATE: still(RADIUS / 4),
        BACK_CANDIDATE: approach(FAR_AWAY, 2 * RADIUS),
    })
    result = stage().identify(dataset)
    ends = {c.slot: c.start - c.fall for c in result.candidates}
    assert ends[FRONT_CANDIDATE] < ends[BACK_CANDIDATE]  # the still one ends nearer
    assert result.setter_slot == BACK_CANDIDATE
    assert result.route is Route.CONVERGENCE


def test_on_the_fixture_ranking_by_arrival_would_pick_the_wrong_candidate_somewhere() -> None:
    """The fixture's decoy is one of the two candidates in some state, and there it
    ends nearer the zone than the setter does; the stage still names the setter."""
    tested = 0
    for rotation in SLOTS:
        dataset = as_fr9_writes_it(fixture_file(rotation))
        result = shipped_stage().identify(dataset)
        ends = {c.slot: c.start - c.fall for c in result.candidates}
        other = next(slot for slot in ends if slot != rotation)
        if ends[other] < ends[rotation]:
            tested += 1
            assert result.setter_slot == rotation
    assert tested >= 1


@pytest.mark.parametrize("rotation", SLOTS)
def test_the_fixture_s_route_is_the_setting_position_only_where_nothing_converges(
    rotation: int,
) -> None:
    result = shipped_stage().identify(as_fr9_writes_it(fixture_file(rotation)))
    decisive = serve_receive_5_1.convergence_is_decisive(COURT, rotation)
    assert result.route is (Route.CONVERGENCE if decisive else Route.SETTING_POSITION)


def test_the_shipped_margin_sits_under_the_fixture_s_thinnest_decisive_gap() -> None:
    gaps = []
    for rotation in SLOTS:
        if not serve_receive_5_1.convergence_is_decisive(COURT, rotation):
            continue
        result = shipped_stage().identify(as_fr9_writes_it(fixture_file(rotation)))
        first, second = result.candidates
        gaps.append(abs(first.fall - second.fall))
    assert min(gaps) > SHIPPED[CONFIG_KEY_AMBIGUITY_MARGIN]


# -- the fixture carries a serve contact -------------------------------------


@pytest.mark.parametrize("rotation", SLOTS)
def test_every_fixture_file_is_read_through_the_window_anchored_at_its_contact(
    rotation: int,
) -> None:
    dataset = as_fr9_writes_it(fixture_file(rotation))
    contact = serve_receive_5_1.SERVE_WINDOW_LAST_FRAME
    assert dataset.serve_contact == contact
    result = shipped_stage().identify(dataset)
    assert result.notes[0] == anchored_note(*result.window, contact)
    window = SHIPPED[CONFIG_KEY_CONVERGENCE_WINDOW]
    rate = serve_receive_5_1.FRAME_RATE
    assert result.window[1] == max(
        i for i in serve_receive_5_1.FRAME_INDICES if 0 < (i - contact) / rate <= window
    )


@pytest.mark.parametrize("rotation", SLOTS)
@pytest.mark.parametrize("scale", [1.0, 2.0], ids=["shipped-window", "twice-the-window"])
def test_anchored_at_contact_each_fixture_candidate_starts_at_its_formation_position(
    rotation: int, scale: float,
) -> None:
    """The fixture holds its formation up to contact, so the start is the formation
    position's distance to the zone however long the window: a fact the fixture
    states, not one the stage computes. A window from the formation's first frame,
    split in halves, mixes the run into the start once it is long enough."""
    window = scale * SHIPPED[CONFIG_KEY_CONVERGENCE_WINDOW]
    result = SetterIdentifier(
        StubConfig({**SHIPPED, CONFIG_KEY_CONVERGENCE_WINDOW: window})
    ).identify(as_fr9_writes_it(fixture_file(rotation)))
    for candidate in result.candidates:
        position = serve_receive_5_1.formation_position(COURT, candidate.slot)
        assert candidate.start == pytest.approx(
            math.hypot(position.x - ZONE.x, position.y - ZONE.y)
        )


@pytest.mark.parametrize("rotation", SLOTS)
def test_every_fixture_file_still_resolves_with_its_contact_taken_out(rotation: int) -> None:
    """The fallback path on the same footage: the window from the formation's
    first frame, which the shipped window makes long enough to see each run."""
    dataset = replace(as_fr9_writes_it(fixture_file(rotation)), serve_contact=None)
    result = shipped_stage().identify(dataset)
    assert result.is_resolved
    assert result.rotation == rotation
    assert result.notes[0] == fallback_note(*result.window)


# -- "its fall is the first minus the second ... One wild frame moves neither" --


def test_the_fall_is_the_start_distance_minus_the_end_distance() -> None:
    start, end = FAR_AWAY, RADIUS / 4
    result = stage().identify(lineup({
        FRONT_CANDIDATE: approach(start, end), BACK_CANDIDATE: still(FAR_AWAY),
    }))
    measured = {c.slot: c for c in result.candidates}[FRONT_CANDIDATE]
    assert measured.start == pytest.approx(start)
    assert measured.fall == pytest.approx(start - end)


@pytest.mark.parametrize(
    "wild_frame", [0, HALF // 2, HALF, WINDOW_FRAMES - 1],
    ids=["window-first", "first-half", "second-half-first", "window-last"],
)
def test_one_wild_reading_moves_neither_the_start_nor_the_fall(wild_frame: int) -> None:
    start, end = FAR_AWAY, RADIUS / 4
    clean = lineup({FRONT_CANDIDATE: approach(start, end), BACK_CANDIDATE: still(FAR_AWAY)})
    wild = lineup({
        FRONT_CANDIDATE: with_wild(approach(start, end), wild_frame),
        BACK_CANDIDATE: still(FAR_AWAY),
    })
    want = {c.slot: c for c in stage().identify(clean).candidates}[FRONT_CANDIDATE]
    got = {c.slot: c for c in stage().identify(wild).candidates}[FRONT_CANDIDATE]
    assert got.start == pytest.approx(want.start)
    assert got.fall == pytest.approx(want.fall)


def test_a_candidate_that_moves_away_has_a_negative_fall() -> None:
    result = stage().identify(lineup({
        FRONT_CANDIDATE: approach(RADIUS * 2, FAR_AWAY), BACK_CANDIDATE: still(FAR_AWAY),
    }))
    measured = {c.slot: c for c in result.candidates}[FRONT_CANDIDATE]
    assert measured.fall == pytest.approx(RADIUS * 2 - FAR_AWAY)


# -- the convergence window --------------------------------------------------


def test_the_window_spans_the_configured_seconds_from_its_first_frame() -> None:
    result = stage().identify(setter_moves(FRONT_CANDIDATE))
    assert result.window == (0, WINDOW_FRAMES - 1)


@pytest.mark.parametrize("frame_rate", [FRAME_RATE, 2 * FRAME_RATE], ids=["base", "double"])
def test_the_window_is_measured_in_seconds_from_the_timestamps(frame_rate: float) -> None:
    dataset = build(
        lineup_entries({FRONT_CANDIDATE: still(FAR_AWAY), BACK_CANDIDATE: still(FAR_AWAY)}),
        frames=range(0, 4 * int(frame_rate)), frame_rate=frame_rate,
    )
    result = stage().identify(dataset)
    assert result.window == (0, int(WINDOW_SECONDS * frame_rate))


def test_the_window_starts_at_the_first_frame_holding_every_slotted_track() -> None:
    late = 3
    dataset = lineup({
        FRONT_CANDIDATE: approach(FAR_AWAY, RADIUS / 4, first=late),
        BACK_CANDIDATE: still(FAR_AWAY),
        LIBERO_SLOT: seen_only(
            standing(COURT.nominal_position(LIBERO_SLOT, NEAR)), range(late, len(CLIP))
        ),
    })
    result = stage().identify(dataset)
    assert result.window == (late, late + WINDOW_FRAMES - 1)
    assert result.notes[0] == fallback_note(late, late + WINDOW_FRAMES - 1)
    measured = {c.slot: c for c in result.candidates}[FRONT_CANDIDATE]
    assert measured.fall == pytest.approx(FAR_AWAY - RADIUS / 4)


def test_a_disputed_track_seen_late_delays_the_window() -> None:
    late = 4
    dataset = disputed_scene(
        known=still(FAR_AWAY),
        first=still(FAR_AWAY),
        second=seen_only(still(FAR_AWAY), range(late, len(CLIP))),
    )
    assert stage().identify(dataset).window == (late, late + WINDOW_FRAMES - 1)


def test_tracks_outside_the_formation_do_not_delay_the_window() -> None:
    late = 4
    entries = lineup_entries({FRONT_CANDIDATE: still(FAR_AWAY), BACK_CANDIDATE: still(FAR_AWAY)})
    late_path = seen_only(still(FAR_AWAY), range(late, len(CLIP)))
    entries.append((Player(98, team=NEAR), late_path))                   # no slot, no dispute
    entries.append((Player(97, team=FAR, slot=1, role=PlayerRole.UNKNOWN), late_path))
    assert stage().identify(build(entries)).window == (0, WINDOW_FRAMES - 1)


def test_movement_after_the_window_is_not_counted() -> None:
    after = WINDOW_FRAMES
    dataset = lineup({
        FRONT_CANDIDATE: approach(FAR_AWAY, FAR_AWAY - 4 * MARGIN),
        BACK_CANDIDATE: lambda f: at(FAR_AWAY) if f < after else at(0.0),
    })
    result = stage().identify(dataset)
    assert result.setter_slot == FRONT_CANDIDATE
    measured = {c.slot: c for c in result.candidates}[BACK_CANDIDATE]
    assert measured.fall == pytest.approx(0.0)


def test_movement_before_the_window_is_not_counted() -> None:
    """The libero arrives a whole window late; a candidate's walk-in before then
    is not an approach."""
    late = WINDOW_FRAMES
    dataset = lineup({
        FRONT_CANDIDATE: lambda f: at(FAR_AWAY) if f < late else at(RADIUS / 4),
        BACK_CANDIDATE: still(FAR_AWAY),
        LIBERO_SLOT: seen_only(
            standing(COURT.nominal_position(LIBERO_SLOT, NEAR)), range(late, len(CLIP))
        ),
    })
    result = stage().identify(dataset)
    measured = {c.slot: c for c in result.candidates}[FRONT_CANDIDATE]
    assert measured.fall == pytest.approx(0.0)
    assert result.route is Route.SETTING_POSITION


def test_frames_the_dataset_does_not_list_are_ignored() -> None:
    dataset = setter_moves(FRONT_CANDIDATE)
    dataset.observations.append(PlayerObservation(
        frame_index=-1, track_id=track_id(BACK_CANDIDATE),
        bounding_box=Rect(x=0.0, y=0.0, width=1.0, height=1.0), court_position=at(0.0),
    ))
    result = stage().identify(dataset)
    assert result.window == (0, WINDOW_FRAMES - 1)
    assert result.setter_slot == FRONT_CANDIDATE


# -- the window anchored at serve contact -------------------------------------
#
# "With Dataset.serve_contact set, before is every observation from the
# formation's first frame up to and including contact, and after is every
# observation in the setter.convergence_window_seconds after it."


def a_run_after_contact() -> Dataset:
    """The front candidate stands far off through contact and arrives after it;
    the back candidate stands far off throughout."""
    return lineup({
        FRONT_CANDIDATE: runs_at_contact(FAR_AWAY, RADIUS / 4),
        BACK_CANDIDATE: still(FAR_AWAY),
    })


def test_with_serve_contact_the_fall_runs_from_before_contact_to_after_it() -> None:
    result = stage().identify(anchored(a_run_after_contact()))
    measured = {c.slot: c for c in result.candidates}[FRONT_CANDIDATE]
    assert measured.start == pytest.approx(FAR_AWAY)
    assert measured.fall == pytest.approx(FAR_AWAY - RADIUS / 4)
    assert result.is_resolved
    assert result.setter_slot == FRONT_CANDIDATE
    assert result.route is Route.CONVERGENCE


def test_the_same_run_without_serve_contact_is_not_seen_by_the_fallback_window() -> None:
    """The docstring's rally_0001 case: the fallback window ends at the serve, so
    the run after it is invisible and nobody falls. This is what the anchor fixes."""
    result = stage().identify(a_run_after_contact())
    assert all(c.fall == pytest.approx(0.0) for c in result.candidates)
    assert not result.is_resolved
    assert result.notes[0] == fallback_note(0, WINDOW_FRAMES - 1)


def test_with_serve_contact_the_window_runs_the_configured_seconds_past_contact() -> None:
    result = stage().identify(anchored(a_run_after_contact()))
    assert result.window == (0, AFTER_LAST)
    assert result.notes[0] == anchored_note(0, AFTER_LAST, CONTACT)


@pytest.mark.parametrize("frame_rate", [FRAME_RATE, 2 * FRAME_RATE], ids=["base", "double"])
def test_the_anchored_window_is_measured_in_seconds_from_the_timestamps(
    frame_rate: float,
) -> None:
    contact = round(CONTACT / FRAME_RATE * frame_rate)
    dataset = build(
        lineup_entries({FRONT_CANDIDATE: still(FAR_AWAY), BACK_CANDIDATE: still(FAR_AWAY)}),
        frames=range(0, 4 * int(frame_rate)), frame_rate=frame_rate,
    )
    result = stage().identify(anchored(dataset, contact))
    assert result.window == (0, contact + int(WINDOW_SECONDS * frame_rate))


def test_the_before_stretch_runs_from_the_formation_however_long_before_contact() -> None:
    """Not just the configured seconds before contact: the start is the median of
    everything since the formation's first frame. Here a candidate stands far off
    for most of that stretch and steps in for the last window's worth of it."""
    contact = 2 * WINDOW_FRAMES
    steps_in = contact - WINDOW_FRAMES + 1   # the last window's worth of frames, up to contact
    near = 2 * RADIUS
    assert contact - steps_in + 1 < (contact + 1) / 2   # a minority of the whole stretch
    dataset = lineup({
        FRONT_CANDIDATE: lambda f: at(FAR_AWAY) if f < steps_in else at(near),
        BACK_CANDIDATE: still(FAR_AWAY),
    })
    result = stage().identify(anchored(dataset, contact))
    measured = {c.slot: c for c in result.candidates}[FRONT_CANDIDATE]
    assert measured.start == pytest.approx(FAR_AWAY)
    assert measured.fall == pytest.approx(FAR_AWAY - near)


def test_the_contact_frame_does_not_belong_to_after() -> None:
    """A candidate last seen at the contact frame is not seen after contact."""
    dataset = lineup({
        FRONT_CANDIDATE: still(RADIUS / 4),
        BACK_CANDIDATE: seen_only(still(FAR_AWAY), range(0, CONTACT + 1)),
    })
    result = stage().identify(anchored(dataset))
    assert {c.slot: c for c in result.candidates}[BACK_CANDIDATE].fall is None


def test_one_observation_either_side_of_contact_is_enough() -> None:
    """The anchored window needs no two halves; the fallback, on the same scene,
    has one observation in its window and reports it."""
    dataset = lineup({
        FRONT_CANDIDATE: seen_only(runs_at_contact(FAR_AWAY, RADIUS / 4), [0, CONTACT + HALF]),
        BACK_CANDIDATE: still(FAR_AWAY),
    })
    result = stage().identify(anchored(dataset))
    assert result.setter_slot == FRONT_CANDIDATE
    measured = {c.slot: c for c in result.candidates}[FRONT_CANDIDATE]
    assert measured.fall == pytest.approx(FAR_AWAY - RADIUS / 4)
    assert stage().identify(dataset).notes[0].endswith(
        "have fewer than two observations in the convergence window"
    )


def test_movement_after_the_anchored_window_is_not_counted() -> None:
    dataset = lineup({
        FRONT_CANDIDATE: runs_at_contact(FAR_AWAY, RADIUS / 4),
        BACK_CANDIDATE: lambda f: at(FAR_AWAY) if f <= AFTER_LAST else at(0.0),
    })
    result = stage().identify(anchored(dataset))
    assert {c.slot: c for c in result.candidates}[BACK_CANDIDATE].fall == pytest.approx(0.0)
    assert result.setter_slot == FRONT_CANDIDATE


@pytest.mark.parametrize(
    "wild_frame", [0, CONTACT, CONTACT + 1, AFTER_LAST],
    ids=["formation-first", "contact", "after-first", "after-last"],
)
def test_one_wild_reading_moves_neither_the_anchored_start_nor_the_fall(wild_frame: int) -> None:
    clean = anchored(a_run_after_contact())
    wild = anchored(lineup({
        FRONT_CANDIDATE: with_wild(runs_at_contact(FAR_AWAY, RADIUS / 4), wild_frame),
        BACK_CANDIDATE: still(FAR_AWAY),
    }))
    want = {c.slot: c for c in stage().identify(clean).candidates}[FRONT_CANDIDATE]
    got = {c.slot: c for c in stage().identify(wild).candidates}[FRONT_CANDIDATE]
    assert got.start == pytest.approx(want.start)
    assert got.fall == pytest.approx(want.fall)


def test_a_serve_contact_that_is_not_a_frame_reports_unresolved() -> None:
    missing = len(CLIP) + WINDOW_FRAMES
    result = stage().identify(anchored(a_run_after_contact(), missing))
    assert not result.is_resolved
    assert result.notes == (
        f"serve contact is frame {missing}, which is not a frame of this dataset",
    )
    assert [c.slot for c in result.candidates] == sorted(CANDIDATE_SLOTS)
    assert result.window is None


def formation_complete_from(first: int) -> Dataset:
    """Both candidates seen throughout; the libero, so the formation, from ``first``."""
    return lineup({
        FRONT_CANDIDATE: runs_at_contact(FAR_AWAY, RADIUS / 4),
        BACK_CANDIDATE: still(FAR_AWAY),
        LIBERO_SLOT: seen_only(
            standing(COURT.nominal_position(LIBERO_SLOT, NEAR)), range(first, len(CLIP))
        ),
    })


def formation_after_contact_note(first: int, contact: int) -> str:
    return (
        f"the formation is first complete at frame {first}, after serve contact at "
        f"frame {contact}, so there is nothing to measure a fall from"
    )


@pytest.mark.parametrize("late", [CONTACT + 1, CONTACT + 2], ids=["one-after", "two-after"])
def test_a_formation_first_complete_after_contact_reports_unresolved_before_measuring(
    late: int,
) -> None:
    result = stage().identify(anchored(formation_complete_from(late)))
    assert not result.is_resolved
    assert result.notes == (formation_after_contact_note(late, CONTACT),)
    assert [c.slot for c in result.candidates] == sorted(CANDIDATE_SLOTS)
    assert all(c.start is None and c.fall is None for c in result.candidates)
    assert result.window is None


def test_a_formation_first_complete_exactly_at_contact_is_still_measured() -> None:
    """The boundary: the formation's first frame and contact are the same frame,
    which belongs to before, so there is a before and the run after it decides."""
    result = stage().identify(anchored(formation_complete_from(CONTACT)))
    assert result.is_resolved
    assert result.window == (CONTACT, AFTER_LAST)
    assert result.notes[0] == anchored_note(CONTACT, AFTER_LAST, CONTACT)
    measured = {c.slot: c for c in result.candidates}[FRONT_CANDIDATE]
    assert measured.start == pytest.approx(FAR_AWAY)
    assert measured.fall == pytest.approx(FAR_AWAY - RADIUS / 4)


def test_the_same_late_formation_without_contact_is_measured_by_the_fallback() -> None:
    """The new refusal is about the anchor, not about a late formation."""
    late = CONTACT + 1
    result = stage().identify(formation_complete_from(late))
    assert result.window == (late, late + WINDOW_FRAMES - 1)
    assert result.notes[0] == fallback_note(late, late + WINDOW_FRAMES - 1)


def test_sparse_frames_with_the_formation_after_contact_report_rather_than_raise() -> None:
    """Footage, not wiring: stills sampled far apart, contact on the first, the
    formation complete only later and no listed frame in the window after
    contact. Used to raise ValueError from an empty window span."""
    later = 2 * WINDOW_FRAMES
    dataset = build(
        lineup_entries({
            LIBERO_SLOT: seen_only(
                standing(COURT.nominal_position(LIBERO_SLOT, NEAR)), range(later, len(CLIP))
            ),
        }),
        frames=[0, *range(later, len(CLIP))],
    )
    result = stage().identify(anchored(dataset, 0))
    assert not result.is_resolved
    assert result.notes == (formation_after_contact_note(later, 0),)


# -- "A candidate seen before contact and never after has no fall" -------------


def lost_after_contact(other: Path_) -> Dataset:
    """The back candidate is last seen at contact; the front one follows ``other``."""
    return anchored(lineup({
        FRONT_CANDIDATE: other,
        BACK_CANDIDATE: seen_only(still(FAR_AWAY), range(0, CONTACT + 1)),
    }))


def test_a_candidate_lost_at_contact_has_a_start_and_no_fall() -> None:
    result = stage().identify(lost_after_contact(still(RADIUS / 4)))
    lost = {c.slot: c for c in result.candidates}[BACK_CANDIDATE]
    assert lost.start == pytest.approx(FAR_AWAY)
    assert lost.fall is None


def test_with_one_fall_unmeasured_the_setting_position_decides_and_says_why() -> None:
    result = stage().identify(lost_after_contact(still(RADIUS / 4)))
    assert result.is_resolved
    assert result.route is Route.SETTING_POSITION
    assert result.setter_slot == FRONT_CANDIDATE
    assert (
        f"slot {BACK_CANDIDATE}, track {track_id(BACK_CANDIDATE)}: starts {FAR_AWAY:.2f} m "
        f"from the setting zone, not seen after serve contact"
    ) in result.notes
    assert result.notes[-1] == (
        f"slot(s) [{BACK_CANDIDATE}] are not seen after serve contact, so the falls are "
        f"not compared; only slot {FRONT_CANDIDATE} starts within {RADIUS:g} m of the "
        f"setting zone, so its player was already there"
    )


def test_with_one_fall_unmeasured_even_a_long_run_by_the_other_does_not_decide() -> None:
    result = stage().identify(lost_after_contact(runs_at_contact(FAR_AWAY, RADIUS / 4)))
    assert {c.slot: c for c in result.candidates}[FRONT_CANDIDATE].fall == pytest.approx(
        FAR_AWAY - RADIUS / 4
    )
    assert not result.is_resolved
    assert result.route is None
    assert result.notes[-1] == (
        f"slot(s) [{BACK_CANDIDATE}] are not seen after serve contact, so the falls are "
        f"not compared, and 0 candidates start within {RADIUS:g} m of the setting zone"
    )


def test_a_disputed_slot_with_one_track_lost_at_contact_has_no_fall() -> None:
    """At their worst: the lost track might have run, so the slot is unmeasured
    and the known candidate's run cannot beat it."""
    dataset = anchored(disputed_scene(
        known=runs_at_contact(FAR_AWAY, RADIUS / 4),
        first=still(FAR_AWAY),
        second=seen_only(still(FAR_AWAY), range(0, CONTACT + 1)),
    ))
    result = stage().identify(dataset)
    disputed = {c.slot: c for c in result.candidates}[BACK_CANDIDATE]
    assert disputed.fall is None
    assert not result.is_resolved


# -- the runner check on the setting-position route ---------------------------
#
# "So when the setting position decides with a serve contact, every other track
# of the analysed side is checked, whatever its id: one that starts behind the
# attack line after contact and closes on the net by more than
# setter.min_runner_close_metres vetoes the answer ... It never names anyone."

RUNNER = 99
# Behind the attack line by a clear stretch, on the near side.
RUNNER_START = COURT.attack_line_distance + FAR_AWAY
# The anchored window's frames after contact, split as the check splits them.
AFTER_FRAMES = range(CONTACT + 1, AFTER_LAST + 1)
AFTER_HALF = len(AFTER_FRAMES) // 2


def off_net(distance: float) -> Point:
    """A near-side point ``distance`` metres from the net, in the zone's band."""
    return Point(x=ZONE.x, y=COURT.net_y - distance)


def closes(start: float, fall: float, frames: Iterable[int] = AFTER_FRAMES) -> Path_:
    """Seen only in ``frames``: ``start`` off the net for the first half of them,
    ``start - fall`` for the rest."""
    frames = list(frames)
    split = frames[len(frames) // 2] if frames else 0
    keep = set(frames)
    return lambda f: (off_net(start) if f < split else off_net(start - fall)) if f in keep else None


def named_by_position(*extra: tuple[Player, Optional[Path_]], contact: Optional[int] = CONTACT
                      ) -> Dataset:
    """The front candidate stands at the zone; the back one is lost at contact, so
    the setting position names the front one, unless something vetoes it."""
    entries = lineup_entries({
        FRONT_CANDIDATE: still(RADIUS / 4),
        BACK_CANDIDATE: seen_only(still(FAR_AWAY), range(0, CONTACT + 1)),
    })
    return anchored(build([*entries, *extra]), contact)


def runner(path: Path_, track: int = RUNNER, team: Optional[CourtSide] = NEAR
           ) -> tuple[Player, Path_]:
    """An untracked-for-FR-9 track: no slot, no role, as a later fragment is."""
    return Player(track, team=team), path


def runner_note(*runners: tuple[int, float, float]) -> str:
    return (
        "but someone ran in from the back row after serve contact, who may be a "
        "back-row setter whose own track was lost: "
        + "; ".join(
            f"track {t} from {start:.2f} m off the net, closing {fall:.2f} m"
            for t, start, fall in runners
        )
    )


def test_with_no_runner_the_setting_position_names_the_candidate_at_the_zone() -> None:
    """The baseline every runner test below changes one thing in."""
    result = stage().identify(named_by_position())
    assert result.is_resolved
    assert result.route is Route.SETTING_POSITION
    assert result.setter_slot == FRONT_CANDIDATE


def test_a_back_row_track_closing_on_the_net_vetoes_the_setting_position() -> None:
    fall = 2 * RUNNER_CLOSE
    result = stage().identify(named_by_position(runner(closes(RUNNER_START, fall))))
    assert not result.is_resolved
    assert result.setter_track is None
    assert result.route is None
    assert result.roles == {}
    assert result.confidence == 0.0
    assert result.window == (0, AFTER_LAST)
    assert [c.slot for c in result.candidates] == sorted(CANDIDATE_SLOTS)
    assert result.notes[-2].endswith("so its player was already there")
    assert result.notes[-1] == runner_note((RUNNER, RUNNER_START, fall))


def test_every_runner_is_named_in_the_veto() -> None:
    second, other_start = RUNNER + 1, RUNNER_START - RADIUS
    result = stage().identify(named_by_position(
        runner(closes(RUNNER_START, 2 * RUNNER_CLOSE)),
        runner(closes(other_start, 3 * RUNNER_CLOSE), track=second),
    ))
    assert result.notes[-1] == runner_note(
        (RUNNER, RUNNER_START, 2 * RUNNER_CLOSE), (second, other_start, 3 * RUNNER_CLOSE)
    )


def test_a_slotted_track_that_is_no_candidate_vetoes_too() -> None:
    """Whatever its id: here a back-row player FR-9 slotted, not a fragment."""
    other = next(s for s in BACK_ROW_SLOTS if s not in (LIBERO_SLOT, BACK_CANDIDATE))
    entries = lineup_entries({
        FRONT_CANDIDATE: still(RADIUS / 4),
        BACK_CANDIDATE: seen_only(still(FAR_AWAY), range(0, CONTACT + 1)),
        other: lambda f: (
            off_net(RUNNER_START) if f < AFTER_FRAMES[AFTER_HALF]
            else off_net(RUNNER_START - 2 * RUNNER_CLOSE)
        ),
    })
    result = stage().identify(anchored(build(entries)))
    assert not result.is_resolved
    assert result.notes[-1] == runner_note((track_id(other), RUNNER_START, 2 * RUNNER_CLOSE))


def test_closing_by_exactly_the_runner_close_does_not_veto() -> None:
    result = stage().identify(named_by_position(runner(closes(RUNNER_START, RUNNER_CLOSE))))
    assert result.is_resolved
    assert result.setter_slot == FRONT_CANDIDATE


@pytest.mark.parametrize(
    "start", [COURT.attack_line_distance, COURT.attack_line_distance / 2],
    ids=["on-the-attack-line", "in-the-front-row"],
)
def test_a_track_starting_in_the_front_row_does_not_veto_however_far_it_closes(
    start: float,
) -> None:
    fall = 3 * start / 4
    assert fall > RUNNER_CLOSE
    result = stage().identify(named_by_position(runner(closes(start, fall))))
    assert result.is_resolved
    assert result.setter_slot == FRONT_CANDIDATE


def test_a_track_starting_just_behind_the_attack_line_does_veto() -> None:
    start = COURT.attack_line_distance + RADIUS / 4
    result = stage().identify(named_by_position(runner(closes(start, start / 2))))
    assert not result.is_resolved
    assert result.notes[-1] == runner_note((RUNNER, start, start / 2))


def test_a_track_seen_once_after_contact_does_not_veto() -> None:
    """One reading has no two halves. Its run before contact is not looked at."""
    path = lambda f: off_net(RUNNER_START) if f <= CONTACT else (
        off_net(RUNNER_START - 4 * RUNNER_CLOSE) if f == CONTACT + 1 else None
    )
    result = stage().identify(named_by_position(runner(path)))
    assert result.is_resolved
    assert result.setter_slot == FRONT_CANDIDATE


def test_a_track_seen_exactly_twice_after_contact_does_veto() -> None:
    frames = (CONTACT + 1, AFTER_LAST)
    result = stage().identify(named_by_position(runner(closes(RUNNER_START, 2 * RUNNER_CLOSE, frames))))
    assert not result.is_resolved
    assert result.notes[-1] == runner_note((RUNNER, RUNNER_START, 2 * RUNNER_CLOSE))


def test_a_run_after_the_anchored_window_does_not_veto() -> None:
    later = range(AFTER_LAST + 1, len(CLIP))
    result = stage().identify(named_by_position(runner(closes(RUNNER_START, 2 * RUNNER_CLOSE, later))))
    assert result.is_resolved


def closes_from_contact(start: float, fall: float) -> Path_:
    """Seen throughout: ``start`` off the net up to the middle of the anchored
    window after contact, ``start - fall`` from there on."""
    return lambda f: off_net(start) if f < AFTER_FRAMES[AFTER_HALF] else off_net(start - fall)


@pytest.mark.parametrize("slotted", [True, False], ids=["the-slotted-libero", "a-libero-fragment"])
def test_a_libero_closing_on_the_net_from_the_back_row_does_not_veto(slotted: bool) -> None:
    """The libero is never the setter, so its run is no evidence of one."""
    run = closes_from_contact(RUNNER_START, 2 * RUNNER_CLOSE)
    if slotted:
        entries = lineup_entries({
            FRONT_CANDIDATE: still(RADIUS / 4),
            BACK_CANDIDATE: seen_only(still(FAR_AWAY), range(0, CONTACT + 1)),
            LIBERO_SLOT: run,
        })
        dataset = anchored(build(entries))
    else:
        dataset = named_by_position((Player(RUNNER, team=NEAR, role=PlayerRole.LIBERO), run))
    result = stage().identify(dataset)
    assert result.is_resolved
    assert result.setter_slot == FRONT_CANDIDATE


@pytest.mark.parametrize(
    "role", [None, PlayerRole.UNKNOWN, PlayerRole.OTHER, PlayerRole.OUTSIDE],
    ids=["no-role", "unknown", "other", "outside"],
)
def test_a_runner_with_any_role_but_libero_still_vetoes(role: Optional[PlayerRole]) -> None:
    """The skip is the libero's alone. Seen from the first frame, so a track
    marked UNKNOWN, which FR-9's dispute makes part of the formation, does not
    move the formation's first frame past contact."""
    result = stage().identify(named_by_position(
        (Player(RUNNER, team=NEAR, role=role), closes_from_contact(RUNNER_START, 2 * RUNNER_CLOSE))
    ))
    assert not result.is_resolved
    assert result.notes[-1] == runner_note((RUNNER, RUNNER_START, 2 * RUNNER_CLOSE))


def test_the_losing_candidate_closing_from_the_back_row_vetoes() -> None:
    """Only the track about to be named is exempt. The losing candidate here
    moves round the setting zone at a constant distance from it, so its fall
    towards the zone is too small to decide by convergence, while it closes on
    the net from behind the attack line."""
    to_zone = FAR_AWAY
    depth = COURT.attack_line_distance + RADIUS
    nearer = depth - 2 * RUNNER_CLOSE
    assert nearer > COURT.setting_zone_net_distance

    def on_circle(net_distance: float) -> Point:
        across = math.sqrt(to_zone ** 2 - (net_distance - COURT.setting_zone_net_distance) ** 2)
        return Point(x=ZONE.x - across, y=COURT.net_y - net_distance)

    entries = lineup_entries({
        FRONT_CANDIDATE: still(RADIUS / 4),
        BACK_CANDIDATE: lambda f: (
            on_circle(depth) if f < AFTER_FRAMES[AFTER_HALF] else on_circle(nearer)
        ),
    })
    result = stage().identify(anchored(build(entries)))
    losing = {c.slot: c for c in result.candidates}[BACK_CANDIDATE]
    assert losing.start == pytest.approx(to_zone)
    assert abs(losing.fall) < MARGIN                         # convergence cannot decide
    assert not result.is_resolved
    assert result.notes[-2].endswith(f"only slot {FRONT_CANDIDATE} starts within "
                                     f"{RADIUS:g} m of the setting zone, so its player "
                                     f"was already there")
    assert result.notes[-1] == runner_note((track_id(BACK_CANDIDATE), depth, depth - nearer))


def test_the_named_track_itself_cannot_veto() -> None:
    """The candidate at the zone is named on where it started; running in from
    the back row after contact is not held against it."""
    named = lambda f: at(RADIUS / 4) if f <= CONTACT else closes(RUNNER_START, 2 * RUNNER_CLOSE)(f)
    entries = lineup_entries({
        FRONT_CANDIDATE: named,
        BACK_CANDIDATE: seen_only(still(FAR_AWAY), range(0, CONTACT + 1)),
    })
    result = stage().identify(anchored(build(entries)))
    assert result.is_resolved
    assert result.setter_track == track_id(FRONT_CANDIDATE)
    assert result.route is Route.SETTING_POSITION


@pytest.mark.parametrize("team", [FAR, None], ids=["far-team", "no-team"])
def test_a_runner_off_the_analysed_side_does_not_veto(team: Optional[CourtSide]) -> None:
    result = stage().identify(named_by_position(runner(closes(RUNNER_START, 2 * RUNNER_CLOSE), team=team)))
    assert result.is_resolved
    assert result.setter_slot == FRONT_CANDIDATE


def test_without_serve_contact_a_runner_does_not_veto() -> None:
    """It never runs without a contact. Here the fallback window holds the
    formation, both candidates are measured, and the setting position decides."""
    result = stage().identify(named_by_position(runner(closes(RUNNER_START, 2 * RUNNER_CLOSE)), contact=None))
    assert result.is_resolved
    assert result.route is Route.SETTING_POSITION
    assert result.notes[0].endswith("the dataset has no serve contact")


def test_a_runner_does_not_veto_the_convergence_route() -> None:
    dataset = anchored(build([
        *lineup_entries({
            FRONT_CANDIDATE: runs_at_contact(FAR_AWAY, RADIUS / 4),
            BACK_CANDIDATE: still(FAR_AWAY),
        }),
        runner(closes(RUNNER_START, 2 * RUNNER_CLOSE)),
    ]))
    result = stage().identify(dataset)
    assert result.is_resolved
    assert result.route is Route.CONVERGENCE


def test_a_runner_vetoes_and_never_names() -> None:
    """Even the hardest runner is not given the setter's role, or any role."""
    to_the_zone = RUNNER_START - COURT.setting_zone_net_distance
    result = stage().identify(named_by_position(runner(closes(RUNNER_START, to_the_zone))))
    assert not result.is_resolved
    assert result.setter_track is None
    assert RUNNER not in result.roles
    assert all(RUNNER not in c.track_ids for c in result.candidates)


# The case the check exists for: a back-row setter whose track FR-5 lost at the
# serve and restarted under a new id. Fixture state 5 has a back-row setter and
# the slot-2 decoy standing at the setting zone.
LOST_SETTER_STATE = 5
NEW_TRACK = 99


def fixture_with_setter_lost_at_contact(rotation: int, keep_new_track: bool) -> Dataset:
    """The fixture with the setter's observations after contact moved to a new
    track, as FR-5 restarts one, or dropped altogether."""
    recorded = fixture_file(rotation)
    setter = next(p for p in recorded.players if p.role is PlayerRole.SETTER)
    dataset = as_fr9_writes_it(recorded)
    contact = dataset.serve_contact
    observations = []
    for o in dataset.observations:
        if o.track_id == setter.track_id and o.frame_index > contact:
            if keep_new_track:
                observations.append(replace(o, track_id=NEW_TRACK))
        else:
            observations.append(o)
    players = [*dataset.players, *([Player(NEW_TRACK, team=NEAR)] if keep_new_track else [])]
    return replace(dataset, observations=observations, players=players)


def test_the_fixture_state_used_is_a_back_row_setter_with_the_decoy_at_the_zone() -> None:
    assert COURT.setter_slot(LOST_SETTER_STATE) in BACK_ROW_SLOTS
    decoy = serve_receive_5_1.formation_position(COURT, serve_receive_5_1.DECOY_SLOT)
    assert math.hypot(decoy.x - ZONE.x, decoy.y - ZONE.y) <= SHIPPED[CONFIG_KEY_SETTING_ZONE_RADIUS]


def test_a_setter_lost_at_contact_with_no_new_track_lets_the_decoy_be_named() -> None:
    """What the check guards against: the setting position names the decoy,
    which is wrong, because nothing else in the clip contradicts it."""
    result = shipped_stage().identify(
        fixture_with_setter_lost_at_contact(LOST_SETTER_STATE, keep_new_track=False)
    )
    assert result.is_resolved
    assert result.setter_slot == serve_receive_5_1.DECOY_SLOT != LOST_SETTER_STATE


def test_a_setter_whose_run_continues_on_a_new_track_vetoes_the_decoy() -> None:
    result = shipped_stage().identify(
        fixture_with_setter_lost_at_contact(LOST_SETTER_STATE, keep_new_track=True)
    )
    assert not result.is_resolved
    assert result.setter_slot is None
    assert result.notes[-1].startswith(runner_note())
    assert f"track {NEW_TRACK} from " in result.notes[-1]


# -- the runner's close has its own key ---------------------------------------
#
# "The runner's close has its own key, apart from setter.ambiguity_margin: one
# compares two candidates' falls, the other judges one track's run."
#
# The shipped file sets both to 0.5, so only the test thresholds, where
# RUNNER_CLOSE is not MARGIN, can tell which one the stage reads.

# From config/default.yaml's comment on setter.min_runner_close_metres, measured
# on rally_0001: the largest close on the net by a back-row track after serve
# contact, #17, who is no runner. The shipped key must sit above it.
RALLY_0001_LARGEST_NON_RUNNER_CLOSE = 0.22
# From the same comment: the fixture's state-5 setter, his run moved to a new
# track id, closes this far, to the note's two decimals. The shipped key must sit
# below it. test_the_fixture_runner_closes_what_the_config_file_says checks it.
FIXTURE_RUNNER_CLOSE = 3.90
# Half the last decimal the note prints, so a threshold this far either side of
# FIXTURE_RUNNER_CLOSE is on a known side of the true close.
NOTE_ROUNDING = 0.005


def test_a_close_past_the_margin_but_short_of_the_runner_close_does_not_veto() -> None:
    close = (MARGIN + RUNNER_CLOSE) / 2
    assert MARGIN < close < RUNNER_CLOSE
    result = stage().identify(named_by_position(runner(closes(RUNNER_START, close))))
    assert result.is_resolved
    assert result.setter_slot == FRONT_CANDIDATE


def test_a_close_past_a_runner_close_set_under_the_margin_vetoes() -> None:
    low = MARGIN / 2
    close = (low + MARGIN) / 2
    assert low < close < MARGIN
    result = stage(**{CONFIG_KEY_MIN_RUNNER_CLOSE: low}).identify(
        named_by_position(runner(closes(RUNNER_START, close)))
    )
    assert not result.is_resolved
    assert result.notes[-1] == runner_note((RUNNER, RUNNER_START, close))


@pytest.mark.parametrize(
    "margin", [MARGIN / 4, MARGIN, 4 * MARGIN], ids=["small-margin", "test-margin", "large-margin"]
)
@pytest.mark.parametrize(
    "close", [RUNNER_CLOSE, 2 * RUNNER_CLOSE], ids=["exactly-the-runner-close", "past-it"]
)
def test_changing_the_ambiguity_margin_does_not_move_the_veto(margin: float, close: float) -> None:
    result = stage(**{CONFIG_KEY_AMBIGUITY_MARGIN: margin}).identify(
        named_by_position(runner(closes(RUNNER_START, close)))
    )
    assert result.is_resolved is (close <= RUNNER_CLOSE)


@pytest.mark.parametrize(
    "runner_close", [MARGIN / 4, MARGIN, 4 * MARGIN], ids=["small", "equal-to-margin", "large"]
)
@pytest.mark.parametrize(
    "gap_in_margins, decides", [(1.0, True), (0.5, False), (1.5, True)],
    ids=["exactly-the-margin", "under-it", "past-it"],
)
def test_changing_the_runner_close_does_not_move_the_fall_comparison(
    runner_close: float, gap_in_margins: float, decides: bool
) -> None:
    result = stage(**{CONFIG_KEY_MIN_RUNNER_CLOSE: runner_close}).identify(lineup({
        FRONT_CANDIDATE: approach(FAR_AWAY, FAR_AWAY - gap_in_margins * MARGIN),
        BACK_CANDIDATE: still(FAR_AWAY),
    }))
    assert (result.route is Route.CONVERGENCE) is decides
    if decides:
        assert result.confidence == pytest.approx(gap_in_margins - 1.0)
        assert result.notes[-1].endswith(f"against a margin of {MARGIN:g} m")


def test_the_shipped_runner_close_sits_between_rally_0001_and_the_fixture_runner() -> None:
    shipped = SHIPPED[CONFIG_KEY_MIN_RUNNER_CLOSE]
    assert RALLY_0001_LARGEST_NON_RUNNER_CLOSE < shipped < FIXTURE_RUNNER_CLOSE


def test_the_fixture_runner_closes_what_the_config_file_says() -> None:
    result = shipped_stage().identify(
        fixture_with_setter_lost_at_contact(LOST_SETTER_STATE, keep_new_track=True)
    )
    assert not result.is_resolved
    assert re.search(
        rf"track {NEW_TRACK} from [0-9.]+ m off the net, closing "
        rf"{re.escape(f'{FIXTURE_RUNNER_CLOSE:.2f}')} m$",
        result.notes[-1],
    )


@pytest.mark.parametrize("vetoes", [True, False], ids=["key-under-the-close", "key-over-the-close"])
def test_the_runner_close_alone_decides_whether_the_fixture_runner_vetoes(vetoes: bool) -> None:
    """The margin stays at its shipped value; only the runner key moves, to
    either side of the run the fixture makes."""
    sign = -1 if vetoes else 1
    threshold = FIXTURE_RUNNER_CLOSE + sign * 2 * NOTE_ROUNDING
    identifier = SetterIdentifier(StubConfig({**SHIPPED, CONFIG_KEY_MIN_RUNNER_CLOSE: threshold}))
    result = identifier.identify(
        fixture_with_setter_lost_at_contact(LOST_SETTER_STATE, keep_new_track=True)
    )
    assert result.is_resolved is not vetoes
    if not vetoes:
        assert result.setter_slot == serve_receive_5_1.DECOY_SLOT


# -- rule 1: the fall beats the other's by the margin -------------------------


def test_a_gap_of_exactly_the_margin_decides() -> None:
    result = stage().identify(lineup({
        FRONT_CANDIDATE: approach(FAR_AWAY, FAR_AWAY - MARGIN),
        BACK_CANDIDATE: still(FAR_AWAY),
    }))
    assert result.is_resolved
    assert result.route is Route.CONVERGENCE
    assert result.setter_slot == FRONT_CANDIDATE


def test_a_gap_under_the_margin_does_not_decide() -> None:
    result = stage().identify(lineup({
        FRONT_CANDIDATE: approach(FAR_AWAY, FAR_AWAY - MARGIN / 2),
        BACK_CANDIDATE: still(FAR_AWAY),
    }))
    assert not result.is_resolved
    assert result.route is None
    assert result.notes[-1] == (
        f"the falls differ by {MARGIN / 2:.2f} m, under the {MARGIN:g} m margin, and 0 "
        f"candidates start within {RADIUS:g} m of the setting zone"
    )


def test_convergence_decides_before_the_setting_position_is_consulted() -> None:
    """The other candidate already stands in the zone, yet the mover wins on its fall."""
    result = stage().identify(lineup({
        FRONT_CANDIDATE: still(RADIUS / 4),
        BACK_CANDIDATE: approach(FAR_AWAY, FAR_AWAY - 2 * MARGIN),
    }))
    assert result.route is Route.CONVERGENCE
    assert result.setter_slot == BACK_CANDIDATE


# -- rule 2: exactly one candidate starts within the radius ------------------


@pytest.mark.parametrize("slot", CANDIDATE_SLOTS)
def test_with_no_convergence_the_one_candidate_already_at_the_zone_is_the_setter(
    slot: int,
) -> None:
    other = next(s for s in CANDIDATE_SLOTS if s != slot)
    result = stage().identify(lineup({slot: still(RADIUS / 4), other: still(FAR_AWAY)}))
    assert result.is_resolved
    assert result.route is Route.SETTING_POSITION
    assert result.setter_slot == slot


def test_a_start_of_exactly_the_radius_is_within_it() -> None:
    result = stage().identify(lineup({
        FRONT_CANDIDATE: still(RADIUS), BACK_CANDIDATE: still(FAR_AWAY),
    }))
    assert result.route is Route.SETTING_POSITION
    assert result.setter_slot == FRONT_CANDIDATE


def test_both_candidates_within_the_radius_report_unresolved_naming_both() -> None:
    result = stage().identify(lineup({
        FRONT_CANDIDATE: still(RADIUS / 4), BACK_CANDIDATE: still(RADIUS / 2),
    }))
    assert not result.is_resolved
    assert "and 2 candidates start within" in result.notes[-1]
    assert [c.slot for c in result.candidates] == sorted(CANDIDATE_SLOTS)
    assert all(c.start is not None and c.fall is not None for c in result.candidates)


# -- disputed slots -----------------------------------------------------------


def test_an_empty_candidate_slot_stands_for_its_disputed_tracks_at_their_worst() -> None:
    near_start, big_fall = 2 * RADIUS, 3 * MARGIN
    dataset = disputed_scene(
        known=still(FAR_AWAY),
        first=still(near_start),                                  # nearest start, no fall
        second=approach(FAR_AWAY + big_fall, FAR_AWAY),           # far start, largest fall
    )
    result = stage().identify(dataset)
    disputed = {c.slot: c for c in result.candidates}[BACK_CANDIDATE]
    assert disputed.is_disputed
    assert disputed.track_ids == DISPUTED_TRACKS
    assert disputed.start == pytest.approx(near_start)
    assert disputed.fall == pytest.approx(big_fall)


def test_the_known_candidate_wins_only_by_beating_every_disputed_track() -> None:
    known_fall = 4 * MARGIN
    close = known_fall - MARGIN / 2
    dataset = disputed_scene(
        known=approach(FAR_AWAY, FAR_AWAY - known_fall),
        first=still(FAR_AWAY),
        second=approach(FAR_AWAY, FAR_AWAY - close),
    )
    assert not stage().identify(dataset).is_resolved


def test_the_known_candidate_beating_every_disputed_track_is_named() -> None:
    known_fall = 4 * MARGIN
    dataset = disputed_scene(
        known=approach(FAR_AWAY, FAR_AWAY - known_fall),
        first=still(FAR_AWAY),
        second=approach(FAR_AWAY, FAR_AWAY - known_fall / 2),
    )
    result = stage().identify(dataset)
    assert result.is_resolved
    assert result.setter_track == track_id(FRONT_CANDIDATE)


def test_one_disputed_track_at_the_zone_stops_the_known_one_winning_by_position() -> None:
    dataset = disputed_scene(
        known=still(RADIUS / 4), first=still(FAR_AWAY), second=still(RADIUS / 2),
    )
    result = stage().identify(dataset)
    assert not result.is_resolved
    assert "and 2 candidates start within" in result.notes[-1]


@pytest.mark.parametrize("route", ["convergence", "setting-position"])
def test_an_empty_slot_never_names_a_setter(route: str) -> None:
    if route == "convergence":
        dataset = disputed_scene(
            known=still(FAR_AWAY), first=still(FAR_AWAY),
            second=approach(FAR_AWAY, FAR_AWAY - 4 * MARGIN),
        )
    else:
        dataset = disputed_scene(
            known=still(FAR_AWAY), first=still(FAR_AWAY), second=still(RADIUS / 4),
        )
    result = stage().identify(dataset)
    assert not result.is_resolved
    assert result.setter_track is None
    assert result.roles == {}
    assert result.notes[-1] == (
        f"the setter is in slot {BACK_CANDIDATE}, which FR-9 left empty: "
        f"tracks {list(DISPUTED_TRACKS)} dispute it"
    )


def test_a_setter_named_beside_a_dispute_leaves_the_disputed_tracks_unknown() -> None:
    dataset = disputed_scene(
        known=approach(FAR_AWAY, RADIUS / 4), first=still(FAR_AWAY), second=still(FAR_AWAY),
    )
    result = stage().identify(dataset)
    roles = COURT.roles_by_slot(FRONT_CANDIDATE)
    assert result.is_resolved
    assert {t: result.role_of(t) for t in DISPUTED_TRACKS} == {
        t: PlayerRole.UNKNOWN for t in DISPUTED_TRACKS
    }
    held = [s for s in SLOTS if s not in DISPUTED_SLOTS]
    assert {track_id(s): result.role_of(track_id(s)) for s in held} == {
        track_id(s): roles[s] for s in held
    }
    empty = sorted(DISPUTED_SLOTS)
    assert result.notes[-1] == (
        "slots " + ", ".join(f"{s} ({roles[s].value})" for s in empty)
        + f" are held by tracks {list(DISPUTED_TRACKS)} in an order FR-9 could not fix"
    )


# =============================================================================
# 5. What the stage says it does not do
# =============================================================================


def test_convergence_is_not_run_over_all_six_players() -> None:
    """A non-candidate converging hardest, and another standing in the zone, are
    neither of them named: only the libero's two candidates are compared."""
    others = [s for s in SLOTS if s not in CANDIDATE_SLOTS and s != LIBERO_SLOT]
    dataset = lineup({
        FRONT_CANDIDATE: still(RADIUS / 4),
        BACK_CANDIDATE: still(FAR_AWAY),
        others[0]: approach(2 * FAR_AWAY, 0.0),
        others[1]: still(0.0),
    })
    result = stage().identify(dataset)
    assert result.setter_slot == FRONT_CANDIDATE
    assert result.route is Route.SETTING_POSITION
    assert {c.slot for c in result.candidates} == set(CANDIDATE_SLOTS)


def test_roles_already_in_the_dataset_are_not_evidence() -> None:
    dataset = setter_moves(FRONT_CANDIDATE)
    expected = stage().identify(dataset)
    dataset.players = [
        replace(p, role=PlayerRole.SETTER) if p.slot == BACK_CANDIDATE else p
        for p in dataset.players
    ]
    result = stage().identify(dataset)
    assert result.setter_slot == expected.setter_slot == FRONT_CANDIDATE
    assert result.roles == expected.roles


def test_identifying_does_not_write_roles_into_the_dataset() -> None:
    dataset = setter_moves(FRONT_CANDIDATE)
    before = dataset.to_dict()
    stage().identify(dataset)
    assert dataset.to_dict() == before
    assert dataset.rotation() is None


def test_tracks_outside_the_formation_are_given_no_role() -> None:
    entries = lineup_entries({
        FRONT_CANDIDATE: approach(FAR_AWAY, RADIUS / 4), BACK_CANDIDATE: still(FAR_AWAY),
    })
    entries.append((Player(98, team=NEAR), still(FAR_AWAY)))
    result = stage().identify(build(entries))
    assert result.is_resolved
    assert 98 not in result.roles
    assert result.role_of(98) is None


def test_the_other_team_s_slots_and_liberos_are_not_read() -> None:
    entries = lineup_entries({
        FRONT_CANDIDATE: approach(FAR_AWAY, RADIUS / 4), BACK_CANDIDATE: still(FAR_AWAY),
    })
    for tid, slot in ((201, FRONT_CANDIDATE), (202, FRONT_CANDIDATE), (203, 1)):
        entries.append((Player(tid, team=FAR, slot=slot, role=PlayerRole.LIBERO), None))
    entries.append((Player(204, team=None, slot=SLOT_COUNT + 1), None))
    result = stage().identify(build(entries))
    assert result.is_resolved
    assert result.setter_slot == FRONT_CANDIDATE
    assert set(result.roles) == {track_id(s) for s in SLOTS}


# =============================================================================
# 6. The reporting
# =============================================================================


@pytest.mark.parametrize("gap_in_margins", [1.0, 1.5, 1.75])
def test_convergence_confidence_is_how_far_the_gap_cleared_the_margin(
    gap_in_margins: float,
) -> None:
    result = stage().identify(setter_moves(FRONT_CANDIDATE, fall_in_margins=gap_in_margins))
    assert result.confidence == pytest.approx(gap_in_margins - 1.0)


def test_convergence_confidence_is_capped_at_one() -> None:
    assert stage().identify(setter_moves(FRONT_CANDIDATE, fall_in_margins=5.0)).confidence == 1.0


def setting_position_scene(winner_start: float, loser_start: float) -> SetterResult:
    return stage().identify(lineup({
        FRONT_CANDIDATE: still(winner_start), BACK_CANDIDATE: still(loser_start),
    }))


def setting_position_parts(winner_start: float, loser_start: float) -> tuple[float, float]:
    """The two parts the docstring names, each a fraction of the radius."""
    def clip01(value: float) -> float:
        return min(1.0, max(0.0, value))
    return clip01(1.0 - winner_start / RADIUS), clip01(loser_start / RADIUS - 1.0)


@pytest.mark.parametrize(
    "winner_start, loser_start",
    [(RADIUS / 4, 1.5 * RADIUS), (0.75 * RADIUS, FAR_AWAY)],
    ids=["the-other-candidate-caps", "the-setter-caps"],
)
def test_setting_position_confidence_is_the_smaller_part_never_the_average(
    winner_start: float, loser_start: float,
) -> None:
    result = setting_position_scene(winner_start, loser_start)
    parts = setting_position_parts(winner_start, loser_start)
    assert result.route is Route.SETTING_POSITION
    assert parts[0] != pytest.approx(parts[1])
    assert result.confidence == pytest.approx(min(parts))
    assert result.confidence != pytest.approx(sum(parts) / len(parts))


@pytest.mark.parametrize("gap_in_margins", [1.0, 1.5, 1.75])
def test_anchored_convergence_confidence_is_how_far_the_gap_cleared_the_margin(
    gap_in_margins: float,
) -> None:
    dataset = anchored(lineup({
        FRONT_CANDIDATE: runs_at_contact(FAR_AWAY, FAR_AWAY - gap_in_margins * MARGIN),
        BACK_CANDIDATE: still(FAR_AWAY),
    }))
    result = stage().identify(dataset)
    assert result.route is Route.CONVERGENCE
    assert result.confidence == pytest.approx(gap_in_margins - 1.0)


@pytest.mark.parametrize(
    "winner_start, loser_start",
    [(RADIUS / 4, 1.5 * RADIUS), (0.75 * RADIUS, FAR_AWAY)],
    ids=["the-other-candidate-caps", "the-setter-caps"],
)
def test_with_a_fall_unmeasured_confidence_is_the_smaller_part_never_the_average(
    winner_start: float, loser_start: float,
) -> None:
    dataset = anchored(lineup({
        FRONT_CANDIDATE: still(winner_start),
        BACK_CANDIDATE: seen_only(still(loser_start), range(0, CONTACT + 1)),
    }))
    result = stage().identify(dataset)
    parts = setting_position_parts(winner_start, loser_start)
    assert result.route is Route.SETTING_POSITION
    assert result.confidence == pytest.approx(min(parts))
    assert result.confidence != pytest.approx(sum(parts) / len(parts))


@pytest.mark.parametrize("rotation", SLOTS)
def test_confidence_stays_within_zero_and_one_on_every_fixture_state(rotation: int) -> None:
    result = shipped_stage().identify(as_fr9_writes_it(fixture_file(rotation)))
    assert 0.0 <= result.confidence <= 1.0


def test_the_notes_name_the_window_both_candidates_and_the_deciding_rule() -> None:
    start, end = FAR_AWAY, RADIUS / 4
    result = stage().identify(lineup({
        FRONT_CANDIDATE: approach(start, end), BACK_CANDIDATE: still(FAR_AWAY),
    }))
    first, second = sorted(CANDIDATE_SLOTS)
    describe_slot = {
        FRONT_CANDIDATE: f"slot {FRONT_CANDIDATE}, track {track_id(FRONT_CANDIDATE)}: starts "
                         f"{start:.2f} m from the setting zone, falls {start - end:.2f} m",
        BACK_CANDIDATE: f"slot {BACK_CANDIDATE}, track {track_id(BACK_CANDIDATE)}: starts "
                        f"{FAR_AWAY:.2f} m from the setting zone, falls 0.00 m",
    }
    assert result.notes == (
        fallback_note(0, WINDOW_FRAMES - 1),
        describe_slot[first],
        describe_slot[second],
        f"slot {FRONT_CANDIDATE}'s fall beats slot {BACK_CANDIDATE}'s by "
        f"{start - end:.2f} m against a margin of {MARGIN:g} m",
    )


def test_the_setting_position_note_says_why_convergence_did_not_decide() -> None:
    result = setting_position_scene(RADIUS / 4, FAR_AWAY)
    assert result.notes[-1] == (
        f"the falls differ by 0.00 m, under the {MARGIN:g} m margin; only slot "
        f"{FRONT_CANDIDATE} starts within {RADIUS:g} m of the setting zone, so its player "
        f"was already there"
    )


def test_a_disputed_candidate_is_described_as_its_tracks_at_their_worst() -> None:
    dataset = disputed_scene(
        known=approach(FAR_AWAY, RADIUS / 4), first=still(FAR_AWAY), second=still(FAR_AWAY),
    )
    notes = stage().identify(dataset).notes
    assert (
        f"slot {BACK_CANDIDATE}, disputed tracks {list(DISPUTED_TRACKS)}, at their nearest "
        f"and fastest: starts {FAR_AWAY:.2f} m from the setting zone, falls 0.00 m"
    ) in notes


def test_the_candidates_are_reported_with_their_measurements() -> None:
    result = stage().identify(setter_moves(FRONT_CANDIDATE))
    assert all(isinstance(c, Candidate) for c in result.candidates)
    assert [c.slot for c in result.candidates] == sorted(CANDIDATE_SLOTS)
    assert all(not c.is_disputed and len(c.track_ids) == 1 for c in result.candidates)
    assert all(c.start is not None and c.fall is not None for c in result.candidates)


def test_the_result_is_frozen() -> None:
    result = stage().identify(setter_moves(FRONT_CANDIDATE))
    with pytest.raises(AttributeError):
        result.setter_slot = 3  # type: ignore[misc]


# =============================================================================
# apply_roles
# =============================================================================


def test_applying_a_resolved_result_writes_every_role_and_the_rotation_reads_back() -> None:
    dataset = setter_moves(FRONT_CANDIDATE)
    result = stage().identify(dataset)
    written = apply_roles(dataset, result)
    assert {p.track_id: p.role for p in written.players} == result.roles
    assert written.rotation() == result.rotation == FRONT_CANDIDATE


def test_applying_does_not_change_the_dataset_it_was_given() -> None:
    dataset = setter_moves(FRONT_CANDIDATE)
    before = dataset.to_dict()
    apply_roles(dataset, stage().identify(dataset))
    assert dataset.to_dict() == before


def test_applying_an_unresolved_result_marks_slotted_tracks_unknown_but_the_libero() -> None:
    entries = lineup_entries({FRONT_CANDIDATE: still(FAR_AWAY), BACK_CANDIDATE: still(FAR_AWAY)})
    entries.append((Player(98, team=NEAR, role=PlayerRole.OTHER), still(FAR_AWAY)))
    entries.append((Player(97, team=NEAR), still(FAR_AWAY)))
    dataset = build(entries)
    result = stage().identify(dataset)
    assert not result.is_resolved
    roles = {p.track_id: p.role for p in apply_roles(dataset, result).players}
    for slot in SLOTS:
        expected = PlayerRole.LIBERO if slot == LIBERO_SLOT else PlayerRole.UNKNOWN
        assert roles[track_id(slot)] is expected
    assert roles[98] is PlayerRole.OTHER
    assert roles[97] is None


def test_applying_leaves_the_other_team_untouched() -> None:
    entries = lineup_entries({
        FRONT_CANDIDATE: approach(FAR_AWAY, RADIUS / 4), BACK_CANDIDATE: still(FAR_AWAY),
    })
    far = [Player(201, team=FAR, slot=FRONT_CANDIDATE, role=None),
           Player(202, team=FAR, slot=3, role=PlayerRole.OUTSIDE)]
    dataset = build(entries + [(p, None) for p in far])
    for result in (stage().identify(dataset), stage().identify(lineup({}, empty=(1,)))):
        written = apply_roles(dataset, result)
        assert [p for p in written.players if p.team is FAR] == far


# =============================================================================
# The package and the CLI
# =============================================================================


def test_the_package_exports_the_stage_and_not_its_composition_root() -> None:
    assert set(package.__all__) == {
        "Candidate", "ConfigLike", "Route", "SetterError", "SetterIdentifier",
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
    return write_dataset(setter_moves(FRONT_CANDIDATE), tmp_path / "resolved.json")


@pytest.fixture(name="unresolved_file")
def unresolved_file_fixture(tmp_path: Path) -> Path:
    dataset = lineup({FRONT_CANDIDATE: still(FAR_AWAY), BACK_CANDIDATE: still(FAR_AWAY)})
    return write_dataset(dataset, tmp_path / "unresolved.json")


def test_the_cli_prints_the_setter_its_slot_and_every_role(
    resolved_file: Path, config_file: Path, capsys
) -> None:
    assert main([str(resolved_file), "--config", str(config_file)]) == EXIT_RESOLVED
    summary = json.loads(capsys.readouterr().out)
    roles = COURT.roles_by_slot(FRONT_CANDIDATE)
    assert summary["isResolved"] is True
    assert summary["side"] == NEAR.value
    assert summary["setterTrack"] == track_id(FRONT_CANDIDATE)
    assert summary["setterSlot"] == summary["rotation"] == FRONT_CANDIDATE
    assert summary["route"] == Route.CONVERGENCE.value
    assert summary["window"] == [0, WINDOW_FRAMES - 1]
    assert summary["roles"] == {str(track_id(s)): roles[s].value for s in SLOTS}
    assert [c["slot"] for c in summary["candidates"]] == sorted(CANDIDATE_SLOTS)
    assert summary["confidence"] == 1.0


def test_the_cli_reads_the_serve_contact_from_the_file_and_anchors_the_window(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    path = write_dataset(anchored(a_run_after_contact()), tmp_path / "anchored.json")
    assert main([str(path), "--config", str(config_file)]) == EXIT_RESOLVED
    summary = json.loads(capsys.readouterr().out)
    assert summary["window"] == [0, AFTER_LAST]
    assert summary["notes"][0] == anchored_note(0, AFTER_LAST, CONTACT)
    assert summary["setterSlot"] == FRONT_CANDIDATE


def test_the_cli_exits_two_when_the_setter_cannot_be_named(
    unresolved_file: Path, config_file: Path, capsys
) -> None:
    assert main([str(unresolved_file), "--config", str(config_file)]) == EXIT_UNRESOLVED
    summary = json.loads(capsys.readouterr().out)
    assert summary["isResolved"] is False
    assert summary["setterTrack"] is None
    assert summary["rotation"] is None
    assert summary["route"] is None
    assert summary["roles"] == {}
    assert "candidates start within" in summary["notes"][-1]


def test_the_cli_exits_one_on_a_dataset_with_no_analysed_team(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    path = write_dataset(build(lineup_entries({}), analysed=None), tmp_path / "unmarked.json")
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


def test_the_cli_writes_the_same_summary_to_an_output_file(
    tmp_path: Path, resolved_file: Path, config_file: Path, capsys
) -> None:
    output = tmp_path / "nested" / "summary.json"
    main([str(resolved_file), "--config", str(config_file), "--output", str(output)])
    assert output.read_text(encoding="utf-8") == capsys.readouterr().out


def test_the_cli_writes_the_roles_back_so_the_rotation_answers(
    tmp_path: Path, resolved_file: Path, config_file: Path
) -> None:
    target = tmp_path / "nested" / "roles.json"
    main([str(resolved_file), "--config", str(config_file), "--write", str(target)])
    written = read_dataset(target)
    roles = COURT.roles_by_slot(FRONT_CANDIDATE)
    assert written.rotation() == FRONT_CANDIDATE
    assert {p.track_id: p.role for p in written.players} == {
        track_id(s): roles[s] for s in SLOTS
    }


def test_the_cli_writes_an_unresolved_run_as_unknown_roles(
    tmp_path: Path, unresolved_file: Path, config_file: Path
) -> None:
    target = tmp_path / "roles.json"
    assert main(
        [str(unresolved_file), "--config", str(config_file), "--write", str(target)]
    ) == EXIT_UNRESOLVED
    written = read_dataset(target)
    assert written.rotation() is None
    for player in written.players:
        expected = PlayerRole.LIBERO if player.slot == LIBERO_SLOT else PlayerRole.UNKNOWN
        assert player.role is expected


def test_the_cli_writes_nothing_without_write(
    tmp_path: Path, resolved_file: Path, config_file: Path
) -> None:
    before = sorted(tmp_path.rglob("*"))
    main([str(resolved_file), "--config", str(config_file)])
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("rotation", SLOTS)
def test_the_cli_reads_the_shipped_config_by_default_and_names_every_fixture_setter(
    tmp_path: Path, rotation: int, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    path = write_dataset(as_fr9_writes_it(fixture_file(rotation)), tmp_path / "slotted.json")
    monkeypatch.chdir(REPO_ROOT)
    assert main([str(path)]) == EXIT_RESOLVED
    assert json.loads(capsys.readouterr().out)["rotation"] == rotation


def test_describe_reports_an_unresolved_result_without_inventing_anything() -> None:
    result = SetterResult(side=None, is_resolved=False, confidence=0.0, notes=("why",))
    summary = describe(result)
    assert summary == {
        "side": None, "isResolved": False, "setterTrack": None, "setterSlot": None,
        "rotation": None, "route": None, "window": None, "candidates": [], "roles": {},
        "confidence": 0.0, "notes": ["why"],
    }


def test_describe_lists_a_disputed_candidate_with_all_its_tracks() -> None:
    dataset = disputed_scene(
        known=approach(FAR_AWAY, RADIUS / 4), first=still(FAR_AWAY), second=still(FAR_AWAY),
    )
    summary = describe(stage().identify(dataset))
    disputed = next(c for c in summary["candidates"] if c["isDisputed"])
    assert disputed["slot"] == BACK_CANDIDATE
    assert disputed["trackIds"] == list(DISPUTED_TRACKS)
    assert summary["roles"][str(DISPUTED_TRACKS[0])] == PlayerRole.UNKNOWN.value


def test_the_parser_names_the_module_it_runs_as() -> None:
    assert build_parser().prog == "python -m src.setter"


def test_python_dash_m_runs_the_cli() -> None:
    path = serve_receive_5_1.fixture_path(1)
    completed = subprocess.run(
        [sys.executable, "-m", "src.setter", str(path)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == EXIT_RESOLVED, completed.stderr
    assert json.loads(completed.stdout)["rotation"] == 1
