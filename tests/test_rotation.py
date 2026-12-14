"""
Tests for FR-9, RotationClassifier: the serve-receive window (stage C) and slots
from the overlap rule (stage D).

No video, no model, no config file and no other stage (NFR-R8). Datasets are
built in memory from CourtModel positions or from the two committed fixtures,
and the config is a stub keyed on the module's exported constants. The CLI
tests at the bottom do load a config file, because the CLI is the composition
root and loading one is its job.

Two facts the tests below lean on, derived here rather than taken from the code:

* Any six positions admit a labelling that keeps the overlap rule with a margin
  of at least zero. Sort the six by ``x`` and pair them off into three columns,
  left to right; put the deeper of each pair in the back row. Both rows are
  then in left-to-right order and every back-row player is at least as deep as
  the front-row player of his column. So the best score is never negative.
* The serve-receive fixture holds its formation only until
  ``SERVE_WINDOW_LAST_FRAME``; the setter moves after that. A window longer than
  that still spell straddles the movement, so the stage C tests on that fixture
  use a window exactly as long as the still spell.
"""

from __future__ import annotations

import json
import math
import random
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable, Mapping

import pytest

import src.rotation as package
from src.courtmodel.model import FRONT_ROW_SLOTS, SLOT_COUNT, CourtModel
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
from src.rotation.classifier import (
    CONFIG_KEY_MAX_STATIONARY_SPEED,
    CONFIG_KEY_MIN_ROW_MARGIN,
    CONFIG_KEY_MIN_SLOT_MARGIN,
    CONFIG_KEY_MIN_TRACK_OBSERVATIONS,
    CONFIG_KEY_REFERENCE_WINDOW,
    FULL_MARGIN,
    RotationClassifier,
    RotationError,
    RotationResult,
    ServeReceiveWindow,
    apply_slots,
)
from src.rotation.cli import (
    EXIT_FAILED,
    EXIT_RESOLVED,
    EXIT_UNRESOLVED,
    build_parser,
    describe,
    main,
)
from tests.fixtures import rotation_5_1, serve_receive_5_1

REPO_ROOT = Path(__file__).resolve().parent.parent

ALL_KEYS = (
    CONFIG_KEY_REFERENCE_WINDOW,
    CONFIG_KEY_MIN_TRACK_OBSERVATIONS,
    CONFIG_KEY_MIN_ROW_MARGIN,
    CONFIG_KEY_MIN_SLOT_MARGIN,
    CONFIG_KEY_MAX_STATIONARY_SPEED,
)

# The shipped values in config/default.yaml. Starting values tuned on
# rally_0001; the tests below derive every expectation from these names rather
# than restating them.
SETTINGS: dict[str, object] = {
    CONFIG_KEY_REFERENCE_WINDOW: 30,
    CONFIG_KEY_MIN_TRACK_OBSERVATIONS: 1,
    CONFIG_KEY_MIN_ROW_MARGIN: 1.0,
    CONFIG_KEY_MIN_SLOT_MARGIN: 0.75,
    CONFIG_KEY_MAX_STATIONARY_SPEED: 0.5,
}

# rally_0001 is 30 fps (CONTEXT.md section 1, measured by `python -m src.clip`).
FRAME_RATE = 30.0

WINDOW = int(SETTINGS[CONFIG_KEY_REFERENCE_WINDOW])
STILL_SPEED = float(SETTINGS[CONFIG_KEY_MAX_STATIONARY_SPEED])

COURT = CourtModel()
SLOTS = tuple(range(1, SLOT_COUNT + 1))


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


def make(**overrides: object) -> RotationClassifier:
    """Build the stage from the shipped settings with some keys overridden."""
    values = dict(SETTINGS)
    for name, value in overrides.items():
        values[name] = value
    return RotationClassifier(StubConfig(values))


def with_key(key: str, value: object) -> RotationClassifier:
    """Build the stage with one dotted key set to ``value``."""
    return RotationClassifier(StubConfig({**SETTINGS, key: value}))


@pytest.fixture(name="stage")
def stage_fixture() -> RotationClassifier:
    return RotationClassifier(StubConfig(SETTINGS))


# -- Dataset builders ---------------------------------------------------------


def build(
    paths: Mapping[int, Callable[[int], Point]],
    frames: Iterable[int],
    side: CourtSide = CourtSide.NEAR,
    extra_players: Iterable[Player] = (),
) -> Dataset:
    """A dataset where track ``t`` stands at ``paths[t](frame)`` in every frame."""
    frame_list = [Frame(index=i, timestamp=i / FRAME_RATE) for i in frames]
    other = CourtSide.FAR if side is CourtSide.NEAR else CourtSide.NEAR
    observations = [
        PlayerObservation(
            frame_index=frame.index,
            track_id=track_id,
            bounding_box=Rect(x=0.0, y=0.0, width=1.0, height=1.0),
            court_position=path(frame.index),
        )
        for track_id, path in paths.items()
        for frame in frame_list
    ]
    return Dataset(
        clip=ClipMetadata(
            id="synthetic",
            source_file="synthetic:test_rotation",
            duration=(frame_list[-1].index + 1) / FRAME_RATE if frame_list else 0.0,
            frame_rate=FRAME_RATE,
            resolution=Size(width=1280, height=720),
        ),
        calibration=None,
        frames=frame_list,
        observations=observations,
        players=[Player(track_id=t, team=side) for t in paths] + list(extra_players),
        teams=[Team(side=side, is_analysed=True), Team(side=other, is_analysed=False)],
    )


def standing(positions: Mapping[int, Point], frames: Iterable[int], **kwargs) -> Dataset:
    """A dataset where every track holds one position throughout."""
    return build({t: (lambda _f, p=p: p) for t, p in positions.items()}, frames, **kwargs)


def nominal(side: CourtSide = CourtSide.NEAR, offset: int = 10) -> dict[int, Point]:
    """Track ``offset + slot`` at slot's nominal position, so the answer is readable."""
    return {offset + slot: COURT.nominal_position(slot, side) for slot in SLOTS}


def expected_nominal(offset: int = 10) -> dict[int, int]:
    return {offset + slot: slot for slot in SLOTS}


def one_window(step: int = 1) -> range:
    """Frames covering exactly one shipped-length window from frame 0."""
    return range(0, WINDOW, step)


def formation(
    front_x: tuple[float, float, float],
    back_x: tuple[float, float, float],
    front_net: tuple[float, float, float],
    back_net: tuple[float, float, float],
) -> dict[int, Point]:
    """Track ``10 + slot`` placed by distance from the net, near side.

    Front row is slots 4, 3, 2 and back row 5, 6, 1, each listed from the
    team's left; the order is read from ``CourtModel.slot_grid``.
    """
    front, back = COURT.slot_grid()
    positions = {}
    for row, xs, depths in ((front, front_x, front_net), (back, back_x, back_net)):
        for slot, x, depth in zip(row, xs, depths):
            positions[10 + slot] = Point(x=x, y=COURT.net_y - depth)
    return positions


def serve_receive_stage() -> RotationClassifier:
    """The stage with a window as long as the fixture's still spell."""
    spell = serve_receive_5_1.SERVE_WINDOW_LAST_FRAME - serve_receive_5_1.FRAME_INDICES[0] + 1
    return make(**{CONFIG_KEY_REFERENCE_WINDOW: spell})


def expected_serve_receive(rotation: int) -> dict[int, int]:
    return {
        serve_receive_5_1.expected_track_id_of_slot(COURT, rotation, slot): slot
        for slot in SLOTS
    }


def clip01(value: float) -> float:
    return min(1.0, max(0.0, value))


# A formation in which the best labelling is tight and its runner-up breaks the
# rule: the front row stands 4.0 m off the net, the back row half a metre
# behind it, and the left pair's swap is the runner-up. Found by a grid search
# over formations for best < 1 with runner-up < 0, the one case in which the
# score's own term, not the lead, sets the confidence.
TIGHT_BUT_UNIQUE = formation(
    front_x=(0.5, 3.5, 6.0), back_x=(2.0, 3.0, 7.5),
    front_net=(4.0, 4.0, 4.0), back_net=(4.5, 4.5, 5.0),
)

# A formation with comfortable margins everywhere but two legal labellings: the
# middle-front and left-back players stand 4 cm apart in depth and can swap
# between slots 3 and 5 — the shape the README reports on rally_0001.
AMBIGUOUS_PAIR = {
    14: Point(x=0.5, y=COURT.net_y - 5.0),
    13: Point(x=3.5, y=COURT.net_y - 6.5),
    15: Point(x=3.0, y=COURT.net_y - 6.54),
    16: Point(x=6.0, y=COURT.net_y - 8.0),
    12: Point(x=8.0, y=COURT.net_y - 1.0),
    11: Point(x=8.5, y=COURT.net_y - 3.0),
}


# =============================================================================
# 1. Construction
# =============================================================================


def test_construction_reads_exactly_its_five_keys() -> None:
    config = StubConfig(SETTINGS)
    RotationClassifier(config)
    assert set(config.requested) == set(ALL_KEYS)


COUNT_KEYS = (CONFIG_KEY_REFERENCE_WINDOW, CONFIG_KEY_MIN_TRACK_OBSERVATIONS)
NUMBER_KEYS = (CONFIG_KEY_MIN_ROW_MARGIN, CONFIG_KEY_MIN_SLOT_MARGIN, CONFIG_KEY_MAX_STATIONARY_SPEED)


def refused(key: str, value: object, message: str) -> None:
    """Assert that building the stage with ``key = value`` fails with ``message``."""
    with pytest.raises(RotationError, match=re.escape(message)):
        with_key(key, value)


@pytest.mark.parametrize("key", ALL_KEYS)
def test_an_unset_key_fails_at_construction_as_this_stage_s_error(key: str) -> None:
    values = {k: v for k, v in SETTINGS.items() if k != key}
    with pytest.raises(RotationError, match=re.escape(f"{key} is not available: ")) as error:
        RotationClassifier(StubConfig(values))
    assert f"{key} is not set" in str(error.value)  # the config's own reason is kept
    assert isinstance(error.value.__cause__, KeyError)


def test_the_first_unset_key_is_named_not_a_later_one() -> None:
    """The key read first and missing is the one reported."""
    with pytest.raises(RotationError, match=re.escape(CONFIG_KEY_REFERENCE_WINDOW)):
        RotationClassifier(StubConfig({}))


@pytest.mark.parametrize("value", (0, -1))
@pytest.mark.parametrize("key", COUNT_KEYS)
def test_a_count_below_one_is_refused_naming_its_key(key: str, value: int) -> None:
    refused(key, value, f"{key} must be at least 1, got {value!r}")


def test_a_count_of_exactly_one_is_accepted() -> None:
    for key in COUNT_KEYS:
        with_key(key, 1)


@pytest.mark.parametrize("value", (2.5, 30.0, "30", None, True, False))
@pytest.mark.parametrize("key", COUNT_KEYS)
def test_a_count_that_is_not_a_whole_number_is_refused(key: str, value: object) -> None:
    """``True`` included: it is an int in Python and would pass as a window of 1.

    ``30.0`` included: a count read from YAML as a float is a typing mistake in
    the config, and silently truncating ``30.9`` to 30 is what this replaced.
    """
    refused(key, value, f"{key} must be a whole number, got {value!r}")


@pytest.mark.parametrize("value", (0.0, -0.5, 0, math.inf, -math.inf, math.nan))
@pytest.mark.parametrize("key", NUMBER_KEYS)
def test_a_number_that_is_not_positive_and_finite_is_refused_naming_its_own_key(
    key: str, value: float
) -> None:
    """Each margin names itself: the old message said "rotation margins" for both."""
    refused(key, value, f"{key} must be a positive number, got {value!r}")
    others = [k for k in NUMBER_KEYS if k != key]
    with pytest.raises(RotationError) as error:
        with_key(key, value)
    assert not any(other in str(error.value) for other in others)


@pytest.mark.parametrize("value", ("0.5", None, True, False, [1.0]))
@pytest.mark.parametrize("key", NUMBER_KEYS)
def test_a_number_that_is_not_a_number_is_refused(key: str, value: object) -> None:
    """``True`` included: it is 1 in Python and would pass as a one-metre margin."""
    refused(key, value, f"{key} must be a number, got {value!r}")


@pytest.mark.parametrize("key", NUMBER_KEYS)
def test_a_whole_number_is_accepted_where_a_number_is_wanted(key: str) -> None:
    with_key(key, 1)


def test_a_court_model_is_supplied_when_none_is_given(stage: RotationClassifier) -> None:
    assert stage.court == CourtModel()


def test_a_given_court_model_is_the_one_used() -> None:
    court = CourtModel(width=12.0)
    assert RotationClassifier(StubConfig(SETTINGS), court=court).court is court


# =============================================================================
# 2. Wiring faults raise; footage reports
# =============================================================================


def test_a_dataset_with_no_analysed_team_raises(stage: RotationClassifier) -> None:
    dataset = rotation_5_1.build_rotation_dataset(1)
    dataset.teams = [replace(team, is_analysed=False) for team in dataset.teams]
    with pytest.raises(RotationError, match="no team marked as analysed"):
        stage.classify(dataset)


def test_a_dataset_with_no_teams_at_all_raises(stage: RotationClassifier) -> None:
    dataset = rotation_5_1.build_rotation_dataset(1)
    dataset.teams = []
    with pytest.raises(RotationError, match="team separation must run before"):
        stage.classify(dataset)


def test_five_tracks_report_unresolved_and_say_how_many_are_needed(
    stage: RotationClassifier,
) -> None:
    positions = nominal()
    dropped = max(positions)
    del positions[dropped]
    result = stage.classify(standing(positions, one_window()))
    assert not result.is_resolved
    assert result.notes == (
        f"{SLOT_COUNT - 1} tracks on the {CourtSide.NEAR.value} side, "
        f"at least {SLOT_COUNT} are needed",
    )


def test_an_unresolved_result_carries_nothing_a_later_stage_could_use(
    stage: RotationClassifier,
) -> None:
    positions = nominal()
    del positions[max(positions)]
    result = stage.classify(standing(positions, one_window()))
    assert result.slots == {}
    assert result.confidence == 0.0
    assert result.window is None
    assert result.runner_up == {}
    assert result.disputed_slots() == ()
    assert result.side is CourtSide.NEAR


def test_a_dataset_with_no_frames_reports_no_window(stage: RotationClassifier) -> None:
    dataset = standing(nominal(), one_window())
    dataset.frames = []
    result = stage.classify(dataset)
    assert not result.is_resolved
    assert result.notes[0].startswith(f"no window of {WINDOW} frames")


def test_the_no_window_note_names_the_threshold_it_applied(stage: RotationClassifier) -> None:
    dataset = standing(nominal(), one_window())
    dataset.frames = []
    note = stage.classify(dataset).notes[0]
    assert f"exactly {SLOT_COUNT} of the {SLOT_COUNT} analysed tracks" in note
    assert f"slower than {STILL_SPEED:g} m/s" in note


# =============================================================================
# 3. The ordinary case, smallest first
# =============================================================================


def test_six_players_at_their_nominal_positions_get_their_slots(
    stage: RotationClassifier,
) -> None:
    result = stage.classify(standing(nominal(), one_window()))
    assert result.is_resolved
    assert result.slots == expected_nominal()
    assert result.side is CourtSide.NEAR


@pytest.mark.parametrize("rotation", SLOTS)
def test_every_nominal_rotation_of_the_fixture_is_recovered(
    stage: RotationClassifier, rotation: int
) -> None:
    result = stage.classify(rotation_5_1.build_rotation_dataset(rotation))
    expected = {
        track_id: rotation_5_1.slot_of_lineup_index(COURT, rotation, index)
        for index, track_id in enumerate(rotation_5_1.LINEUP_TRACK_IDS)
    }
    assert result.is_resolved
    assert result.slots == expected


@pytest.mark.parametrize("rotation", SLOTS)
def test_every_slot_is_filled_exactly_once(stage: RotationClassifier, rotation: int) -> None:
    result = stage.classify(rotation_5_1.build_rotation_dataset(rotation))
    assert sorted(result.slots.values()) == list(SLOTS)


def test_an_off_convention_lineup_is_not_assumed(stage: RotationClassifier) -> None:
    """Nothing depends on track 1 being the setter."""
    setter_index = 3
    dataset = rotation_5_1.build_rotation_dataset(1, setter_lineup_index=setter_index)
    expected = {
        track_id: rotation_5_1.slot_of_lineup_index(COURT, 1, index, setter_index)
        for index, track_id in enumerate(rotation_5_1.LINEUP_TRACK_IDS)
    }
    assert stage.classify(dataset).slots == expected


def test_the_far_side_is_read_from_the_far_team_s_own_left(
    stage: RotationClassifier,
) -> None:
    dataset = standing(nominal(CourtSide.FAR, offset=20), one_window(), side=CourtSide.FAR)
    result = stage.classify(dataset)
    assert result.side is CourtSide.FAR
    assert result.slots == expected_nominal(offset=20)


def test_tracks_on_the_other_side_or_with_no_team_are_not_counted(
    stage: RotationClassifier,
) -> None:
    dataset = standing(
        nominal(),
        one_window(),
        extra_players=(Player(track_id=77, team=CourtSide.FAR), Player(track_id=78)),
    )
    result = stage.classify(dataset)
    assert result.is_resolved
    assert set(result.slots) == set(expected_nominal())


def test_result_lookups_agree_with_the_slot_map(stage: RotationClassifier) -> None:
    result = stage.classify(rotation_5_1.build_rotation_dataset(4))
    for track_id, slot in result.slots.items():
        assert result.slot_of(track_id) == slot
        assert result.track_in_slot(slot) == track_id
    assert result.slot_of(max(result.slots) + 1) is None
    assert result.track_in_slot(SLOT_COUNT + 1) is None


def test_assigned_tracks_are_ordered_by_slot_not_by_track_id(
    stage: RotationClassifier,
) -> None:
    result = stage.classify(rotation_5_1.build_rotation_dataset(2))
    ordered = result.assigned_tracks()
    assert [result.slots[t] for t in ordered] == list(SLOTS)
    assert list(ordered) != sorted(ordered)


def test_the_result_is_frozen(stage: RotationClassifier) -> None:
    result = stage.classify(rotation_5_1.build_rotation_dataset(1))
    with pytest.raises(AttributeError, match="cannot assign"):
        result.confidence = 0.5  # type: ignore[misc]


# =============================================================================
# 4. The docstrings' claims
# =============================================================================

# -- Stage C: the window --------------------------------------------------------


def test_the_window_spans_its_configured_length_from_a_sampled_frame(
    stage: RotationClassifier,
) -> None:
    result = stage.classify(rotation_5_1.build_rotation_dataset(1))
    first = rotation_5_1.FRAME_INDICES[0]
    assert result.window == (first, first + WINDOW - 1)


def test_the_earliest_still_window_is_taken_not_a_later_one(
    stage: RotationClassifier,
) -> None:
    """Still, then everyone moves, then still somewhere else: the first spell wins."""
    before = nominal()
    shift = 2.0 * STILL_SPEED * WINDOW / FRAME_RATE  # a move no window could call still
    after = {t: Point(x=p.x, y=p.y - shift) for t, p in before.items()}

    def path(t: int) -> Callable[[int], Point]:
        def at(frame: int) -> Point:
            if frame < WINDOW:
                return before[t]
            if frame >= 2 * WINDOW:
                return after[t]
            fraction = (frame - WINDOW) / WINDOW
            return Point(x=before[t].x, y=before[t].y - shift * fraction)
        return at

    dataset = build({t: path(t) for t in before}, range(0, 4 * WINDOW))
    window = stage.serve_receive_window(dataset, list(before))
    assert window is not None
    assert (window.first, window.last) == (0, WINDOW - 1)
    assert window.positions == before


def test_a_clip_that_starts_with_players_walking_in_is_not_read_at_frame_zero(
    stage: RotationClassifier,
) -> None:
    """The reason a window anchored at the clip start was replaced."""
    target = nominal()
    walk = WINDOW + WINDOW // 2
    speed = 4.0 * STILL_SPEED
    distance = speed * walk / FRAME_RATE

    def path(t: int) -> Callable[[int], Point]:
        def at(frame: int) -> Point:
            remaining = max(0, walk - frame) / walk * distance
            return Point(x=target[t].x, y=target[t].y - remaining)
        return at

    dataset = build({t: path(t) for t in target}, range(0, walk + 3 * WINDOW))
    result = stage.classify(dataset)
    assert result.is_resolved
    assert result.window[0] > 0
    assert result.window[0] < walk  # the earliest still window, not one well after
    assert result.slots == expected_nominal()


def test_a_track_s_speed_is_measured_in_metres_per_second_from_the_timestamps(
    stage: RotationClassifier,
) -> None:
    drift = 0.5 * STILL_SPEED
    start = nominal()
    dataset = build(
        {
            t: (lambda f, p=p, d=(drift if t == min(start) else 0.0): Point(
                x=p.x + d * f / FRAME_RATE, y=p.y))
            for t, p in start.items()
        },
        one_window(),
    )
    window = stage.serve_receive_window(dataset, list(start))
    assert window is not None
    assert window.fastest == pytest.approx(drift)


@pytest.mark.parametrize("fraction, still", ((0.9, True), (1.1, False)))
def test_a_track_faster_than_the_stationary_speed_breaks_the_window(
    fraction: float, still: bool, stage: RotationClassifier
) -> None:
    speed = fraction * STILL_SPEED
    start = nominal()
    mover = min(start)
    dataset = build(
        {
            t: (lambda f, p=p, v=(speed if t == mover else 0.0): Point(
                x=p.x + v * f / FRAME_RATE, y=p.y))
            for t, p in start.items()
        },
        one_window(),
    )
    assert stage.classify(dataset).is_resolved is still


def test_one_wild_frame_does_not_make_a_still_player_move_or_move_his_position(
    stage: RotationClassifier,
) -> None:
    positions = nominal()
    victim = min(positions)
    wild_frame = WINDOW - 2  # in the second half, where the speed's late median is
    dataset = standing(positions, one_window())
    dataset.observations = [
        replace(o, court_position=Point(x=COURT.width, y=0.0))
        if o.track_id == victim and o.frame_index == wild_frame
        else o
        for o in dataset.observations
    ]
    window = stage.serve_receive_window(dataset, list(positions))
    assert window is not None
    assert window.positions[victim] == positions[victim]
    assert window.fastest == 0.0


def test_a_track_at_exactly_the_stationary_speed_is_still_holding_formation() -> None:
    """Only a track FASTER than the threshold has left its formation (README, config).

    Two frames one second apart and a move of exactly the threshold in metres,
    so the speed is the threshold with no rounding: 1.5 + 0.5 and 2.0 - 1.5 are
    exact in binary floating point, and so is the division by 1.0.
    """
    elapsed = 1.0
    stage = make(**{CONFIG_KEY_REFERENCE_WINDOW: 2})
    start = nominal()
    mover = min(start)
    moved = Point(x=start[mover].x + STILL_SPEED * elapsed, y=start[mover].y)
    assert (moved.x - start[mover].x) / elapsed == STILL_SPEED  # exact, not approximate
    paths = {t: (lambda _f, p=p: p) for t, p in start.items()}
    paths[mover] = lambda f: start[mover] if f == 0 else moved
    dataset = build(paths, (0, 1))
    dataset.frames = [replace(frame, timestamp=frame.index * elapsed) for frame in dataset.frames]
    window = stage.serve_receive_window(dataset, list(start))
    assert window is not None
    assert window.fastest == STILL_SPEED
    assert (window.first, window.last) == (0, 1)


@pytest.mark.parametrize("wild_frame", (0, WINDOW - 1), ids=("first", "last"))
def test_one_wild_reading_at_either_end_of_the_window_does_not_make_a_still_player_move(
    stage: RotationClassifier, wild_frame: int
) -> None:
    """The speed compares halves of the window, so its end readings carry no extra weight."""
    positions = nominal()
    victim = min(positions)
    dataset = standing(positions, one_window())
    dataset.observations = [
        replace(o, court_position=Point(x=COURT.width, y=0.0))
        if o.track_id == victim and o.frame_index == wild_frame
        else o
        for o in dataset.observations
    ]
    window = stage.serve_receive_window(dataset, list(positions))
    assert window is not None
    assert (window.first, window.last) == (0, WINDOW - 1)
    assert window.fastest == 0.0
    assert window.positions[victim] == positions[victim]


def test_a_track_s_position_is_the_per_axis_median_not_any_one_observation(
    stage: RotationClassifier,
) -> None:
    centre = nominal()
    track = min(centre)
    base = centre[track]
    # Three readings in rotation; their per-axis median (+1 cm, +1 cm) is none of them.
    cycle = (
        Point(x=base.x + 0.00, y=base.y + 0.02),
        Point(x=base.x + 0.01, y=base.y + 0.00),
        Point(x=base.x + 0.02, y=base.y + 0.01),
    )
    paths = {t: (lambda _f, p=p: p) for t, p in centre.items()}
    paths[track] = lambda f: cycle[f % len(cycle)]
    window = stage.serve_receive_window(build(paths, one_window()), list(centre))
    assert window is not None
    assert window.positions[track].x == pytest.approx(base.x + 0.01)
    assert window.positions[track].y == pytest.approx(base.y + 0.01)
    assert window.positions[track] not in cycle


def test_a_track_with_exactly_the_minimum_observations_is_present() -> None:
    dataset = rotation_5_1.build_rotation_dataset(1)
    per_window = sum(1 for f in rotation_5_1.FRAME_INDICES if f < WINDOW)
    assert make(**{CONFIG_KEY_MIN_TRACK_OBSERVATIONS: per_window}).classify(dataset).is_resolved


def test_a_track_with_one_fewer_than_the_minimum_is_absent() -> None:
    dataset = rotation_5_1.build_rotation_dataset(1)
    per_window = sum(1 for f in rotation_5_1.FRAME_INDICES if f < WINDOW)
    result = make(**{CONFIG_KEY_MIN_TRACK_OBSERVATIONS: per_window + 1}).classify(dataset)
    assert not result.is_resolved
    assert f"at least {per_window + 1} observation(s)" in result.notes[0]


def test_one_observation_in_a_window_is_not_evidence_of_standing_still() -> None:
    """Every window of the rotation fixture's spacing holds one sample per track."""
    step = rotation_5_1.FRAME_INDICES[1] - rotation_5_1.FRAME_INDICES[0]
    stage = make(**{CONFIG_KEY_REFERENCE_WINDOW: step})
    assert stage.serve_receive_window(
        rotation_5_1.build_rotation_dataset(1), list(rotation_5_1.LINEUP_TRACK_IDS)
    ) is None


def test_a_window_must_fit_inside_the_clip() -> None:
    frames = rotation_5_1.FRAME_INDICES
    span = frames[-1] - frames[0] + 1
    dataset = rotation_5_1.build_rotation_dataset(1)
    assert make(**{CONFIG_KEY_REFERENCE_WINDOW: span}).classify(dataset).window == (
        frames[0], frames[-1])
    assert not make(**{CONFIG_KEY_REFERENCE_WINDOW: span + 1}).classify(dataset).is_resolved


def test_observations_in_frames_the_dataset_does_not_list_are_ignored(
    stage: RotationClassifier,
) -> None:
    dataset = rotation_5_1.build_rotation_dataset(1)
    second = rotation_5_1.FRAME_INDICES[1]
    dataset.frames = [f for f in dataset.frames if f.index != second]
    result = stage.classify(dataset)
    assert result.is_resolved
    assert result.window[0] > second


def test_a_seventh_still_track_in_every_window_leaves_no_window(
    stage: RotationClassifier,
) -> None:
    positions = nominal()
    positions[99] = Point(x=COURT.width / 2.0, y=COURT.net_y / 2.0)
    result = stage.classify(standing(positions, range(0, 2 * WINDOW)))
    assert not result.is_resolved
    assert f"exactly {SLOT_COUNT} of the {SLOT_COUNT + 1} analysed tracks" in result.notes[0]


def test_a_seventh_track_that_arrives_later_does_not_block_the_earlier_window(
    stage: RotationClassifier,
) -> None:
    positions = nominal()
    late = 99
    dataset = standing(positions, range(0, 2 * WINDOW))
    dataset.players.append(Player(track_id=late, team=CourtSide.NEAR))
    dataset.observations.extend(
        PlayerObservation(
            frame_index=f, track_id=late,
            bounding_box=Rect(x=0.0, y=0.0, width=1.0, height=1.0),
            court_position=Point(x=COURT.width / 2.0, y=COURT.net_y / 2.0),
        )
        for f in range(WINDOW, 2 * WINDOW)
    )
    result = stage.classify(dataset)
    assert result.window == (0, WINDOW - 1)
    assert late not in result.slots
    assert result.slots == expected_nominal()


def test_the_window_is_reported_as_its_own_type(stage: RotationClassifier) -> None:
    window = stage.serve_receive_window(
        rotation_5_1.build_rotation_dataset(1), list(rotation_5_1.LINEUP_TRACK_IDS)
    )
    assert isinstance(window, ServeReceiveWindow)
    assert set(window.positions) == set(rotation_5_1.LINEUP_TRACK_IDS)


# -- Stage D: slots from the overlap rule ---------------------------------------


@pytest.mark.parametrize("rotation", SLOTS)
def test_every_serve_receive_state_is_assigned_by_the_overlap_rule(rotation: int) -> None:
    result = serve_receive_stage().classify(
        serve_receive_5_1.build_serve_receive_dataset(rotation)
    )
    assert result.is_resolved
    assert result.slots == expected_serve_receive(rotation)


@pytest.mark.parametrize("rotation", SLOTS)
def test_the_front_row_is_not_the_three_players_nearest_the_net(rotation: int) -> None:
    """The rank split this extension replaced misplaces two of six on this fixture."""
    assert serve_receive_5_1.rank_split_front_row(COURT) != FRONT_ROW_SLOTS
    result = serve_receive_stage().classify(
        serve_receive_5_1.build_serve_receive_dataset(rotation)
    )
    window = serve_receive_stage().serve_receive_window(
        serve_receive_5_1.build_serve_receive_dataset(rotation),
        list(serve_receive_5_1.LINEUP_TRACK_IDS),
    )
    nearest = sorted(window.positions, key=lambda t: COURT.distance_to_net(window.positions[t]))
    front = {t for t, slot in result.slots.items() if slot in FRONT_ROW_SLOTS}
    assert front != set(nearest[: len(FRONT_ROW_SLOTS)])


@pytest.mark.parametrize("rotation", SLOTS)
def test_the_libero_is_one_of_the_six_and_holds_the_back_row_middle_s_slot(
    rotation: int,
) -> None:
    dataset = serve_receive_5_1.build_serve_receive_dataset(rotation)
    libero = next(p.track_id for p in dataset.players if p.role is PlayerRole.LIBERO)
    result = serve_receive_stage().classify(dataset)
    assert result.slot_of(libero) == serve_receive_5_1.libero_slot(COURT, rotation)


@pytest.mark.parametrize("seed", range(5))
def test_any_six_positions_admit_a_labelling_that_keeps_the_rule(
    stage: RotationClassifier, seed: int
) -> None:
    """See the module docstring: pairing by x into columns is always legal."""
    rng = random.Random(seed)
    positions = {
        t: Point(x=rng.uniform(0.0, COURT.width), y=rng.uniform(0.0, COURT.net_y))
        for t in range(1, SLOT_COUNT + 1)
    }
    result = stage.classify(standing(positions, one_window()))
    assert result.score >= 0.0


def test_the_runner_up_and_the_disputed_slots_are_reported(
    stage: RotationClassifier,
) -> None:
    result = stage.classify(standing(AMBIGUOUS_PAIR, one_window()))
    assert result.slots == expected_nominal()
    assert result.disputed_slots() == (3, 5)
    assert result.runner_up == {**result.slots, 13: 5, 15: 3}
    assert result.runner_up_score <= result.score


def differing(result: RotationResult) -> tuple[int, ...]:
    """The slots the best and the runner-up fill differently, however far apart."""
    return tuple(sorted(s for t, s in result.slots.items() if result.runner_up[t] != s))


def test_a_close_runner_up_disputes_the_slots_the_two_labellings_fill_differently(
    stage: RotationClassifier,
) -> None:
    result = stage.classify(standing(AMBIGUOUS_PAIR, one_window()))
    assert result.score - result.runner_up_score < FULL_MARGIN
    assert result.disputed_slots() == differing(result) == (3, 5)


def test_a_distant_runner_up_disputes_nothing_though_it_differs(
    stage: RotationClassifier,
) -> None:
    result = stage.classify(rotation_5_1.build_rotation_dataset(1))
    assert result.score - result.runner_up_score >= FULL_MARGIN
    assert differing(result)  # the runner-up does differ
    assert result.disputed_slots() == ()


def test_the_runner_up_is_kept_whole_when_it_disputes_nothing(
    stage: RotationClassifier,
) -> None:
    result = stage.classify(rotation_5_1.build_rotation_dataset(1))
    assert result.disputed_slots() == ()
    assert set(result.runner_up) == set(result.slots)
    assert sorted(result.runner_up.values()) == list(SLOTS)
    assert result.runner_up != result.slots


def lead_result(lead: float) -> RotationResult:
    """Two labellings swapping slots 1 and 2 of tracks 1 and 2, ``lead`` apart.
    The best scores zero so the lead is exact even one ulp under."""
    return RotationResult(
        side=CourtSide.NEAR, slots={1: 1, 2: 2, 3: 3}, confidence=0.0, is_resolved=True,
        score=0.0, runner_up={1: 2, 2: 1, 3: 3}, runner_up_score=-lead,
    )


@pytest.mark.parametrize(
    "lead, expected",
    [(FULL_MARGIN / 2, (1, 2)), (math.nextafter(FULL_MARGIN, 0.0), (1, 2)),
     (FULL_MARGIN, ()), (2 * FULL_MARGIN, ())],
    ids=["half", "just-under", "exactly-full", "two"],
)
def test_disputed_slots_need_a_lead_under_one_full_margin(
    lead: float, expected: tuple[int, ...],
) -> None:
    assert lead_result(lead).disputed_slots() == expected


def test_the_full_margin_is_where_classify_starts_noting_the_runner_up(
    stage: RotationClassifier,
) -> None:
    for positions in (AMBIGUOUS_PAIR, TIGHT_BUT_UNIQUE):
        result = stage.classify(standing(positions, one_window()))
        noted = any("runner-up" in note for note in result.notes)
        assert noted is (result.score - result.runner_up_score < FULL_MARGIN)
        assert bool(result.disputed_slots()) is noted


def test_with_no_runner_up_nothing_is_disputed() -> None:
    result = RotationResult(
        side=CourtSide.NEAR, slots=expected_nominal(), confidence=1.0, is_resolved=True
    )
    assert result.disputed_slots() == ()


def test_a_wider_row_margin_lowers_the_score_of_the_same_formation() -> None:
    """Each depth margin is divided by its threshold."""
    dataset = standing(TIGHT_BUT_UNIQUE, one_window())
    base = make().classify(dataset).score
    row = float(SETTINGS[CONFIG_KEY_MIN_ROW_MARGIN])
    doubled = make(**{CONFIG_KEY_MIN_ROW_MARGIN: 2.0 * row}).classify(dataset).score
    assert doubled == pytest.approx(base / 2.0)


def test_a_wider_slot_margin_lowers_the_score_when_lateral_order_is_tightest() -> None:
    """Each lateral margin is divided by its own threshold, not the row's."""
    positions = nominal()
    # Squeeze the front row together laterally until its gap is the tightest constraint.
    squeeze = 0.1
    front = COURT.slot_grid()[0]
    centre = COURT.nominal_position(front[1], CourtSide.NEAR).x
    for i, slot in enumerate(front):
        p = positions[10 + slot]
        positions[10 + slot] = Point(x=centre + (i - 1) * squeeze, y=p.y)
    dataset = standing(positions, one_window())
    slot_margin = float(SETTINGS[CONFIG_KEY_MIN_SLOT_MARGIN])
    base = make().classify(dataset)
    assert base.slots == expected_nominal()
    assert base.score == pytest.approx(squeeze / slot_margin)
    doubled = make(**{CONFIG_KEY_MIN_SLOT_MARGIN: 2.0 * slot_margin}).classify(dataset)
    assert doubled.score == pytest.approx(squeeze / (2.0 * slot_margin))


# =============================================================================
# 5. What the stage says it does not do
# =============================================================================


@pytest.mark.parametrize("rotation", SLOTS)
def test_roles_in_the_dataset_do_not_change_the_slots(rotation: int) -> None:
    """FR-9 assigns slots; naming the setter is FR-10's, so roles are not read."""
    labelled = serve_receive_5_1.build_serve_receive_dataset(rotation)
    blank = serve_receive_5_1.build_serve_receive_dataset(rotation)
    blank.players = [replace(p, role=None, slot=None) for p in blank.players]
    stage = serve_receive_stage()
    assert stage.classify(blank).slots == stage.classify(labelled).slots


def test_slots_already_written_in_the_dataset_are_not_trusted(
    stage: RotationClassifier,
) -> None:
    dataset = rotation_5_1.build_rotation_dataset(1)
    clean = stage.classify(dataset).slots
    dataset.players = [
        replace(p, slot=COURT.rotate(p.slot, 1), role=PlayerRole.SETTER)
        for p in dataset.players
    ]
    assert stage.classify(dataset).slots == clean


def test_classifying_does_not_write_slots_or_roles_into_the_dataset(
    stage: RotationClassifier,
) -> None:
    dataset = serve_receive_5_1.build_serve_receive_dataset(3)
    dataset.players = [replace(p, role=None, slot=None) for p in dataset.players]
    before = dataset.to_dict()
    serve_receive_stage().classify(dataset)
    assert dataset.to_dict() == before
    assert all(p.slot is None and p.role is None for p in dataset.players)


def test_a_disputed_pair_is_reported_not_resolved_by_a_tie_break(
    stage: RotationClassifier,
) -> None:
    """The stage keeps the best labelling and names the dispute; it does not hide it."""
    result = stage.classify(standing(AMBIGUOUS_PAIR, one_window()))
    assert result.is_resolved
    assert any("fills slots [3, 5] differently" in note for note in result.notes)


# =============================================================================
# 6. The reporting
# =============================================================================


@pytest.mark.parametrize("rotation", SLOTS)
def test_nominal_formations_are_fully_confident(stage: RotationClassifier, rotation: int) -> None:
    assert stage.classify(rotation_5_1.build_rotation_dataset(rotation)).confidence == 1.0


def test_a_close_runner_up_caps_confidence_however_clean_the_best_is(
    stage: RotationClassifier,
) -> None:
    result = stage.classify(standing(AMBIGUOUS_PAIR, one_window()))
    lead = result.score - result.runner_up_score
    assert result.score >= 1.0  # the best labelling alone would earn full confidence
    assert lead < 1.0
    assert result.confidence == pytest.approx(lead)


def test_a_tight_best_caps_confidence_however_far_ahead_it_is(
    stage: RotationClassifier,
) -> None:
    result = stage.classify(standing(TIGHT_BUT_UNIQUE, one_window()))
    lead = result.score - result.runner_up_score
    assert result.slots == expected_nominal()
    assert result.score < 1.0
    assert lead > result.score  # the lead alone would report more than the score
    assert result.confidence == pytest.approx(result.score)


@pytest.mark.parametrize("positions", (AMBIGUOUS_PAIR, TIGHT_BUT_UNIQUE), ids=("lead", "score"))
def test_confidence_is_the_smaller_part_never_the_average(
    stage: RotationClassifier, positions: dict[int, Point]
) -> None:
    result = stage.classify(standing(positions, one_window()))
    parts = (clip01(result.score), clip01(result.score - result.runner_up_score))
    assert parts[0] != pytest.approx(parts[1])  # the two parts genuinely differ here
    assert result.confidence == pytest.approx(min(parts))
    assert result.confidence != pytest.approx(sum(parts) / len(parts))


@pytest.mark.parametrize("rotation", SLOTS)
def test_confidence_stays_within_zero_and_one(rotation: int) -> None:
    result = serve_receive_stage().classify(
        serve_receive_5_1.build_serve_receive_dataset(rotation)
    )
    assert 0.0 <= result.confidence <= 1.0


def test_the_first_note_names_the_window_and_its_fastest_track(
    stage: RotationClassifier,
) -> None:
    result = stage.classify(rotation_5_1.build_rotation_dataset(1))
    first, last = result.window
    assert result.notes[0] == f"serve-receive window frames {first}-{last}, fastest track 0.00 m/s"


def test_a_clean_formation_has_only_the_window_note(stage: RotationClassifier) -> None:
    assert len(stage.classify(rotation_5_1.build_rotation_dataset(1)).notes) == 1


def test_a_tight_constraint_is_named_in_the_notes(stage: RotationClassifier) -> None:
    result = stage.classify(standing(TIGHT_BUT_UNIQUE, one_window()))
    assert f"tightest constraint is {result.score:.2f} of its margin" in " ".join(result.notes)


def test_a_close_runner_up_is_named_in_the_notes_with_both_scores(
    stage: RotationClassifier,
) -> None:
    result = stage.classify(standing(AMBIGUOUS_PAIR, one_window()))
    assert (
        f"the runner-up assignment scores {result.runner_up_score:.2f} against "
        f"{result.score:.2f}" in " ".join(result.notes)
    )


def test_a_clear_runner_up_is_not_mentioned(stage: RotationClassifier) -> None:
    result = stage.classify(standing(TIGHT_BUT_UNIQUE, one_window()))
    assert result.score - result.runner_up_score >= 1.0
    assert not any("runner-up" in note for note in result.notes)


# =============================================================================
# apply_slots: what FR-10 reads
# =============================================================================

# Track ids off the formation, for the players apply_slots must not slot.
STRAY = 90
OPPONENT = 91


def ambiguous_with(*extra: Player, libero: int | None = None) -> Dataset:
    """AMBIGUOUS_PAIR, with extra players and optionally one track marked LIBERO."""
    dataset = standing(AMBIGUOUS_PAIR, one_window(), extra_players=extra)
    if libero is not None:
        dataset.players = [
            replace(p, role=PlayerRole.LIBERO) if p.track_id == libero else p
            for p in dataset.players
        ]
    return dataset


def slots_and_roles(dataset: Dataset) -> dict[int, tuple[int | None, PlayerRole | None]]:
    return {p.track_id: (p.slot, p.role) for p in dataset.players}


def test_applying_a_clean_result_writes_every_slot(stage: RotationClassifier) -> None:
    dataset = rotation_5_1.build_rotation_dataset(3)
    dataset.players = [replace(p, slot=None) for p in dataset.players]
    result = stage.classify(dataset)
    written = apply_slots(dataset, result)
    assert {p.track_id: p.slot for p in written.players} == result.slots
    assert set(written.players_by_slot()) == set(SLOTS)


def test_applying_leaves_disputed_tracks_unslotted_and_unknown(stage: RotationClassifier) -> None:
    dataset = ambiguous_with()
    result = stage.classify(dataset)
    disputed = set(result.disputed_slots())
    assert disputed  # the formation is built to have a disputed pair
    written = slots_and_roles(apply_slots(dataset, result))
    for track_id, slot in result.slots.items():
        if slot in disputed:
            assert written[track_id] == (None, PlayerRole.UNKNOWN)
        else:
            assert written[track_id] == (slot, None)


def test_a_libero_in_a_disputed_slot_keeps_its_role(stage: RotationClassifier) -> None:
    probe = stage.classify(ambiguous_with())
    disputed_track = next(t for t, s in probe.slots.items() if s in probe.disputed_slots())
    dataset = ambiguous_with(libero=disputed_track)
    written = slots_and_roles(apply_slots(dataset, stage.classify(dataset)))
    assert written[disputed_track] == (None, PlayerRole.LIBERO)


def test_a_libero_in_a_settled_slot_keeps_its_role_and_gets_its_slot(
    stage: RotationClassifier,
) -> None:
    probe = stage.classify(ambiguous_with())
    settled = next(t for t, s in probe.slots.items() if s not in probe.disputed_slots())
    dataset = ambiguous_with(libero=settled)
    written = slots_and_roles(apply_slots(dataset, stage.classify(dataset)))
    assert written[settled] == (probe.slots[settled], PlayerRole.LIBERO)


@pytest.mark.parametrize(
    "role", [PlayerRole.UNKNOWN, PlayerRole.OTHER, PlayerRole.SETTER, None],
    ids=["unknown", "other", "setter", "none"],
)
def test_a_stale_slot_and_role_off_the_formation_are_both_cleared(
    stage: RotationClassifier, role: PlayerRole | None,
) -> None:
    dataset = ambiguous_with(Player(track_id=STRAY, team=CourtSide.NEAR, slot=2, role=role))
    written = slots_and_roles(apply_slots(dataset, stage.classify(dataset)))
    assert written[STRAY] == (None, None)


def test_a_libero_off_the_formation_keeps_its_role(stage: RotationClassifier) -> None:
    dataset = ambiguous_with(
        Player(track_id=STRAY, team=CourtSide.NEAR, slot=2, role=PlayerRole.LIBERO)
    )
    written = slots_and_roles(apply_slots(dataset, stage.classify(dataset)))
    assert written[STRAY] == (None, PlayerRole.LIBERO)


@pytest.mark.parametrize(
    "role", [PlayerRole.SETTER, PlayerRole.OUTSIDE, PlayerRole.UNKNOWN],
    ids=["setter", "outside", "unknown"],
)
def test_new_slots_clear_the_roles_a_slotted_track_had(
    stage: RotationClassifier, role: PlayerRole,
) -> None:
    """Roles are FR-10's and follow from the slots, so new slots make them stale."""
    dataset = rotation_5_1.build_rotation_dataset(3)
    dataset.players = [replace(p, role=role) for p in dataset.players]
    result = stage.classify(dataset)
    written = apply_slots(dataset, result)
    assert {p.track_id: p.slot for p in written.players} == result.slots
    assert all(p.role is None for p in written.players)
    assert written.rotation() is None


def test_rewriting_a_file_fr_10_has_filled_leaves_no_setter_behind() -> None:
    """The serve-receive files carry all six roles, as FR-10 writes them."""
    dataset = serve_receive_5_1.build_serve_receive_dataset(4)
    assert dataset.rotation() == 4
    written = apply_slots(dataset, serve_receive_stage().classify(dataset))
    assert written.rotation() is None
    assert {p.role for p in written.players} == {PlayerRole.LIBERO, None}


def test_applying_leaves_the_other_team_untouched(stage: RotationClassifier) -> None:
    opponent = Player(track_id=OPPONENT, team=CourtSide.FAR, slot=3, role=PlayerRole.UNKNOWN)
    unassigned = Player(track_id=OPPONENT + 1, team=None, slot=5, role=PlayerRole.UNKNOWN)
    dataset = ambiguous_with(opponent, unassigned)
    written = apply_slots(dataset, stage.classify(dataset))
    by_id = {p.track_id: p for p in written.players}
    assert by_id[OPPONENT] == opponent
    assert by_id[OPPONENT + 1] == unassigned


def test_applying_an_unresolved_result_clears_every_analysed_slot(
    stage: RotationClassifier,
) -> None:
    positions = nominal()
    del positions[max(positions)]
    dataset = standing(positions, one_window())
    dataset.players = [replace(p, slot=1) for p in dataset.players]
    result = stage.classify(dataset)
    assert not result.is_resolved
    assert all(p.slot is None for p in apply_slots(dataset, result).players)


def two_tracks() -> Dataset:
    return standing({t: COURT.nominal_position(t, CourtSide.NEAR) for t in (1, 2, 3)}, [0])


@pytest.mark.parametrize(
    "lead, disputed",
    [(FULL_MARGIN / 2, True), (math.nextafter(FULL_MARGIN, 0.0), True),
     (FULL_MARGIN, False), (2 * FULL_MARGIN, False)],
    ids=["half", "just-under", "exactly-one", "two"],
)
def test_a_runner_up_disputes_slots_only_within_one_full_margin(
    lead: float, disputed: bool,
) -> None:
    written = slots_and_roles(apply_slots(two_tracks(), lead_result(lead)))
    if disputed:
        assert written[1] == written[2] == (None, PlayerRole.UNKNOWN)
    else:
        assert written[1] == (1, None) and written[2] == (2, None)
    assert written[3] == (3, None)  # filled the same by both, never disputed


@pytest.mark.parametrize(
    "positions", [AMBIGUOUS_PAIR, TIGHT_BUT_UNIQUE], ids=["noted", "not-noted"],
)
def test_slots_are_disputed_exactly_when_classify_notes_the_runner_up(
    stage: RotationClassifier, positions: dict[int, Point],
) -> None:
    dataset = standing(positions, one_window())
    result = stage.classify(dataset)
    noted = any("runner-up" in note for note in result.notes)
    unslotted = {p.track_id for p in apply_slots(dataset, result).players if p.slot is None}
    assert bool(unslotted) is noted
    if noted:
        assert {result.slots[t] for t in unslotted} == set(result.disputed_slots())


@pytest.mark.parametrize("rotation", SLOTS)
def test_every_serve_receive_state_is_written_with_all_six_slots(rotation: int) -> None:
    """Each has a runner-up differing on several slots and more than a margin behind."""
    dataset = serve_receive_5_1.build_serve_receive_dataset(rotation)
    result = serve_receive_stage().classify(dataset)
    assert differing(result)  # there is a runner-up, and it differs
    assert result.disputed_slots() == ()  # but it is more than a full margin behind
    written = apply_slots(dataset, result)
    assert {p.track_id: p.slot for p in written.players} == expected_serve_receive(rotation)


def test_applying_does_not_change_the_dataset_it_was_given(stage: RotationClassifier) -> None:
    dataset = ambiguous_with()
    before = dataset.to_dict()
    apply_slots(dataset, stage.classify(dataset))
    assert dataset.to_dict() == before


def test_the_cli_writes_the_slots_back_for_fr_10(
    tmp_path: Path, config_file: Path
) -> None:
    path = write_dataset(standing(AMBIGUOUS_PAIR, one_window()), tmp_path / "a.json")
    target = tmp_path / "nested" / "slotted.json"
    assert main([str(path), "--config", str(config_file), "--write", str(target)]) == EXIT_RESOLVED
    written = read_dataset(target)
    expected = apply_slots(read_dataset(path), make().classify(read_dataset(path)))
    assert written.to_dict() == expected.to_dict()
    assert {p.track_id: p.role for p in written.players if p.slot is None} == {
        13: PlayerRole.UNKNOWN, 15: PlayerRole.UNKNOWN,
    }


def test_the_cli_writes_an_unresolved_run_with_no_slots(
    tmp_path: Path, config_file: Path
) -> None:
    positions = nominal()
    del positions[max(positions)]
    path = write_dataset(standing(positions, one_window()), tmp_path / "five.json")
    target = tmp_path / "slotted.json"
    assert main([str(path), "--config", str(config_file), "--write", str(target)]) == (
        EXIT_UNRESOLVED
    )
    assert read_dataset(target).players_by_slot() == {}


def test_the_cli_writes_no_dataset_without_write(
    tmp_path: Path, resolved_file: Path, config_file: Path
) -> None:
    before = sorted(tmp_path.rglob("*"))
    main([str(resolved_file), "--config", str(config_file)])
    assert sorted(tmp_path.rglob("*")) == before


# =============================================================================
# The package and the CLI
# =============================================================================


def test_the_package_exports_the_stage_and_not_its_composition_root() -> None:
    assert set(package.__all__) == {
        "ConfigLike", "RotationClassifier", "RotationError", "RotationResult",
        "ServeReceiveWindow", "apply_slots",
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
    return write_dataset(rotation_5_1.build_rotation_dataset(2), tmp_path / "resolved.json")


def test_the_cli_prints_the_slots_in_slot_order_with_their_row(
    resolved_file: Path, config_file: Path, capsys
) -> None:
    assert main([str(resolved_file), "--config", str(config_file)]) == EXIT_RESOLVED
    summary = json.loads(capsys.readouterr().out)
    assert summary["isResolved"] is True
    assert summary["side"] == CourtSide.NEAR.value
    assert [entry["slot"] for entry in summary["slots"]] == list(SLOTS)
    for entry in summary["slots"]:
        assert entry["row"] == ("front" if entry["slot"] in FRONT_ROW_SLOTS else "back")
    expected = {
        track_id: rotation_5_1.slot_of_lineup_index(COURT, 2, index)
        for index, track_id in enumerate(rotation_5_1.LINEUP_TRACK_IDS)
    }
    assert {e["trackId"]: e["slot"] for e in summary["slots"]} == expected
    assert summary["window"] == [0, WINDOW - 1]
    assert summary["confidence"] == 1.0


def test_the_cli_summary_carries_the_runner_up_and_its_dispute(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    path = write_dataset(standing(AMBIGUOUS_PAIR, one_window()), tmp_path / "a.json")
    assert main([str(path), "--config", str(config_file)]) == EXIT_RESOLVED
    summary = json.loads(capsys.readouterr().out)
    assert summary["disputedSlots"] == [3, 5]
    assert summary["runnerUp"]["13"] == 5 and summary["runnerUp"]["15"] == 3
    assert summary["runnerUpScore"] < summary["score"]


def test_the_cli_summary_disputes_nothing_on_a_clean_result_but_keeps_the_runner_up(
    resolved_file: Path, config_file: Path, capsys
) -> None:
    assert main([str(resolved_file), "--config", str(config_file)]) == EXIT_RESOLVED
    summary = json.loads(capsys.readouterr().out)
    assert summary["disputedSlots"] == []
    assert sorted(summary["runnerUp"].values()) == list(SLOTS)
    slots = {str(e["trackId"]): e["slot"] for e in summary["slots"]}
    assert summary["runnerUp"] != slots
    assert summary["score"] - summary["runnerUpScore"] >= FULL_MARGIN


def test_the_cli_exits_two_when_the_slots_cannot_be_assigned(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    positions = nominal()
    del positions[max(positions)]
    path = write_dataset(standing(positions, one_window()), tmp_path / "five.json")
    assert main([str(path), "--config", str(config_file)]) == EXIT_UNRESOLVED
    summary = json.loads(capsys.readouterr().out)
    assert summary["isResolved"] is False
    assert summary["slots"] == []
    assert summary["window"] is None
    assert "at least 6 are needed" in summary["notes"][0]


def test_the_cli_exits_one_on_a_dataset_with_no_analysed_team(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    dataset = rotation_5_1.build_rotation_dataset(1)
    dataset.teams = [replace(team, is_analysed=False) for team in dataset.teams]
    path = write_dataset(dataset, tmp_path / "unmarked.json")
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


def test_the_cli_exits_one_when_the_config_lacks_a_key(
    tmp_path: Path, resolved_file: Path, capsys
) -> None:
    partial = {k: v for k, v in SETTINGS.items() if k != CONFIG_KEY_MAX_STATIONARY_SPEED}
    config = write_config(tmp_path / "partial.yaml", partial)
    assert main([str(resolved_file), "--config", str(config)]) == EXIT_FAILED
    assert CONFIG_KEY_MAX_STATIONARY_SPEED in capsys.readouterr().err


def test_the_cli_exits_one_when_a_threshold_is_out_of_range(
    tmp_path: Path, resolved_file: Path, capsys
) -> None:
    config = write_config(
        tmp_path / "bad.yaml", {**SETTINGS, CONFIG_KEY_REFERENCE_WINDOW: 0}
    )
    assert main([str(resolved_file), "--config", str(config)]) == EXIT_FAILED
    assert f"{CONFIG_KEY_REFERENCE_WINDOW} must be at least 1, got 0" in capsys.readouterr().err


def test_the_cli_writes_the_same_summary_to_an_output_file(
    tmp_path: Path, resolved_file: Path, config_file: Path, capsys
) -> None:
    output = tmp_path / "nested" / "summary.json"
    main([str(resolved_file), "--config", str(config_file), "--output", str(output)])
    printed = capsys.readouterr().out
    assert output.read_text(encoding="utf-8") == printed


def test_the_cli_reads_the_shipped_config_by_default(
    resolved_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    assert main([str(resolved_file)]) == EXIT_RESOLVED


def test_describe_reports_an_unresolved_result_without_inventing_a_window() -> None:
    result = RotationResult(
        side=None, slots={}, confidence=0.0, is_resolved=False, notes=("why",)
    )
    summary = describe(result)
    assert summary["side"] is None
    assert summary["window"] is None
    assert summary["slots"] == []
    assert summary["disputedSlots"] == []
    assert summary["notes"] == ["why"]


def test_the_parser_names_the_module_it_runs_as() -> None:
    assert build_parser().prog == "python -m src.rotation"


def test_python_dash_m_runs_the_cli(resolved_file: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "src.rotation", str(resolved_file)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == EXIT_RESOLVED, completed.stderr
    assert json.loads(completed.stdout)["isResolved"] is True
