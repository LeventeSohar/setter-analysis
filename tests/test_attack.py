"""
Tests for FR-31, the attack after the set: who the set reaches, and his zone.

The stage reads a dataset carrying FR-30's set contact and verdict, FR-10's
SETTER role, FR-8's teams and libero and FR-3's ball path, and says in which
frame the ball reached an attacker's hands, which track he is, and his attack
zone. Every dataset here is built by hand: no video, no model, no config file
and no other stage (NFR-R8).

Units are the stage's own. The ball path is in image pixels, rows growing
downwards, so the ball's *highest* point is its smallest row. The default set
rises ``STEP`` px a frame to its apex at ``APEX`` and falls ``STEP`` px a frame
after it. A player's box is ``BOX_WIDTH`` by ``BOX_HEIGHT``; ``box_around(ball,
across, below)`` places a box so the ball lies ``across`` box widths from its
centre line and ``below`` box heights below its top, which are the quantities
the thresholds are stated in.

The frame rate and every threshold are powers of two (or sums of them), so
timestamps, windows, falls and ratios are exact in binary and the boundary
tests test the comparison, not the rounding. None is the shipped value.

Court positions come from ``CourtModel``: the net at ``net_y``, the zones
``zone_width`` wide, and low x the near team's left (CONTEXT.md section 6,
confirmed on rally_0001), so the near team's LEFT zone is the band nearest x 0.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from pathlib import Path
from typing import Iterable, Optional

import pytest

from src.attack.cli import EXIT_FAILED, EXIT_RESOLVED, EXIT_UNRESOLVED, describe, main
from src.attack.detector import (
    CONFIG_KEY_MAX_ABOVE,
    CONFIG_KEY_MAX_BALL_GAP,
    CONFIG_KEY_MAX_BELOW,
    CONFIG_KEY_MAX_FALL,
    CONFIG_KEY_MAX_REACH,
    CONFIG_KEY_MAX_SHORT_OF_NET,
    CONFIG_KEY_MIN_APEX_DROP,
    CONFIG_KEY_WINDOW,
    AttackDetector,
    AttackError,
    AttackResult,
    apply_attack,
)
from src.courtmodel.model import AttackZone, CourtModel
from src.dataset.io import read_dataset, write_dataset
from src.dataset.schema import (
    SCHEMA_VERSION,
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

REPO_ROOT = Path(__file__).resolve().parent.parent

NEAR = CourtSide.NEAR
FAR = CourtSide.FAR
LEFT = AttackZone.LEFT.value
MIDDLE = AttackZone.MIDDLE.value
RIGHT = AttackZone.RIGHT.value

# -- The test's own settings --------------------------------------------------

FPS = 32.0
WINDOW = 1.0
MAX_BALL_GAP = 0.125
GAP_FRAMES = int(MAX_BALL_GAP * FPS)
MIN_APEX_DROP = 32.0
MAX_FALL = 128.0
MAX_REACH = 0.5
MAX_ABOVE = 0.5
MAX_BELOW = 0.25
MAX_SHORT = 1.0

SETTINGS = {
    CONFIG_KEY_WINDOW: WINDOW,
    CONFIG_KEY_MAX_BALL_GAP: MAX_BALL_GAP,
    CONFIG_KEY_MIN_APEX_DROP: MIN_APEX_DROP,
    CONFIG_KEY_MAX_FALL: MAX_FALL,
    CONFIG_KEY_MAX_REACH: MAX_REACH,
    CONFIG_KEY_MAX_ABOVE: MAX_ABOVE,
    CONFIG_KEY_MAX_BELOW: MAX_BELOW,
    CONFIG_KEY_MAX_SHORT_OF_NET: MAX_SHORT,
}
KEYS = tuple(SETTINGS)

# -- The scene ----------------------------------------------------------------

FRAMES = 128
SET = 40
RISE_FRAMES = 8
APEX = SET + RISE_FRAMES
STEP = 8.0
"""Pixels the default set rises, then falls, per frame."""
APEX_Y = 200.0
BALL_X = 640.0
CONFIRM = APEX + int(MIN_APEX_DROP / STEP)
"""The first frame the default set has fallen the apex drop below its apex."""
ATTACK = APEX + 6
"""Where the default attacker meets the ball: past the confirming drop, inside the fall limit."""
LAST_IN_FALL = APEX + int(MAX_FALL / STEP)
"""The last frame of the default set still within the fall limit (exactly on it)."""
WINDOW_END = SET + int(WINDOW * FPS)

SETTER = 11
LIBERO = 22
ATTACKER = 5
SECOND = 6
TEAMLESS = 9
BLOCKER = 20

BOX_WIDTH = 64.0
BOX_HEIGHT = 128.0

COURT = CourtModel()
NET = COURT.net_y
ZONE_WIDTH = COURT.zone_width
NEAR_BAND_X = {LEFT: ZONE_WIDTH / 2, MIDDLE: 3 * ZONE_WIDTH / 2, RIGHT: 5 * ZONE_WIDTH / 2}
"""The middle of each zone across the court, for the near team (low x is its left)."""


def near_floor(zone: str = LEFT, short: float = 0.5) -> Point:
    """A near-side court position ``short`` metres short of the net in ``zone``."""
    return Point(x=NEAR_BAND_X[zone], y=NET - short)


AT_NET = near_floor()
"""Half a metre short of the net, in the near team's LEFT zone."""
AIRBORNE = Point(x=NEAR_BAND_X[LEFT], y=NET + 0.5)
"""An airborne attacker's feet, projected half a metre past the net."""


class StubConfig:
    """A config object with no loader behind it and no defaults."""

    def __init__(self, values: dict[str, object]) -> None:
        self._values = dict(values)

    def get(self, key: str) -> object:
        if key not in self._values:
            raise KeyError(f"{key} is not set")
        return self._values[key]


def with_settings(changes: dict[str, object]) -> StubConfig:
    return StubConfig({**SETTINGS, **changes})


@pytest.fixture(name="stage")
def stage_fixture() -> AttackDetector:
    return AttackDetector(StubConfig(SETTINGS))


# -- Builders ------------------------------------------------------------------


def ball_y(frame: int, apex: int = APEX, fall_step: float = STEP) -> float:
    """The default set's row: rising ``STEP`` a frame into the apex, falling after it."""
    if frame <= apex:
        return APEX_Y + STEP * (apex - frame)
    return APEX_Y + fall_step * (frame - apex)


def set_flight(
    last: int = SET + int(WINDOW * FPS) + 8, apex: int = APEX, fall_step: float = STEP
) -> dict[int, Point]:
    """The default set from the frame after contact to ``last``."""
    return {
        frame: Point(x=BALL_X, y=ball_y(frame, apex, fall_step))
        for frame in range(SET + 1, last + 1)
    }


def box_around(ball: Point, across: float = 0.0, below: float = 0.0) -> Rect:
    """A box with ``ball`` ``across`` box widths off its centre line and ``below`` its top."""
    return Rect(
        x=ball.x - BOX_WIDTH / 2 - across * BOX_WIDTH,
        y=ball.y - below * BOX_HEIGHT,
        width=BOX_WIDTH,
        height=BOX_HEIGHT,
    )


def seen(
    track: int,
    frame: int,
    ball: dict[int, Point],
    *,
    across: float = 0.0,
    below: float = 0.0,
    position: Point = AT_NET,
) -> PlayerObservation:
    """``track`` seen at ``frame`` with the ball there placed against his box."""
    return PlayerObservation(
        frame_index=frame,
        track_id=track,
        bounding_box=box_around(ball[frame], across, below),
        court_position=position,
    )


def away(track: int, frame: int, position: Point = AT_NET) -> PlayerObservation:
    """``track`` seen at ``frame`` far from any ball position used here."""
    return PlayerObservation(
        frame_index=frame,
        track_id=track,
        bounding_box=Rect(x=0.0, y=600.0, width=BOX_WIDTH, height=BOX_HEIGHT),
        court_position=position,
    )


def default_players(analysed: CourtSide = NEAR) -> list[Player]:
    other = FAR if analysed is NEAR else NEAR
    return [
        Player(track_id=SETTER, team=analysed, role=PlayerRole.SETTER),
        Player(track_id=LIBERO, team=analysed, role=PlayerRole.LIBERO),
        Player(track_id=ATTACKER, team=analysed, role=None),
        Player(track_id=SECOND, team=analysed, role=PlayerRole.UNKNOWN),
        Player(track_id=TEAMLESS, team=None, role=None),
        Player(track_id=BLOCKER, team=other, role=None),
    ]


def clip(
    ball: dict[int, Point],
    observations: Iterable[PlayerObservation] = (),
    *,
    players: Optional[list[Player]] = None,
    analysed: Optional[CourtSide] = NEAR,
    set_contact: Optional[int] = SET,
    setter_touched: Optional[bool] = True,
    frames: int = FRAMES,
) -> Dataset:
    """A clip of ``frames`` frames at ``FPS`` with the given ball path and players."""
    return Dataset(
        clip=ClipMetadata(
            id="attack_test", source_file="attack_test.mp4", duration=frames / FPS,
            frame_rate=FPS, resolution=Size(width=1280, height=720),
        ),
        calibration=None,
        frames=[
            Frame(index=i, timestamp=i / FPS, ball_position=ball.get(i)) for i in range(frames)
        ],
        observations=list(observations),
        players=default_players(analysed or NEAR) if players is None else players,
        teams=[
            Team(side=NEAR, is_analysed=analysed is NEAR),
            Team(side=FAR, is_analysed=analysed is FAR),
        ],
        set_contact=set_contact,
        setter_touched=setter_touched,
    )


def attack_at(frame: int = ATTACK, **placement) -> Dataset:
    """The default set, with the attacker meeting it at ``frame`` and seen only there."""
    ball = set_flight()
    return clip(ball, [seen(ATTACKER, frame, ball, **placement)])


def only_note(result: AttackResult) -> str:
    [note] = result.notes
    return note


# =============================================================================
# 1. Construction
# =============================================================================


@pytest.mark.parametrize("key", KEYS)
def test_an_unset_key_fails_when_the_stage_is_built(key: str) -> None:
    values = {k: v for k, v in SETTINGS.items() if k != key}
    with pytest.raises(AttackError, match=rf"^{re.escape(key)} is not available: "):
        AttackDetector(StubConfig(values))


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("bad", [True, False, "1.0", None, [1.0]], ids=repr)
def test_a_key_that_is_not_a_number_fails_naming_the_key(key: str, bad: object) -> None:
    with pytest.raises(AttackError, match=rf"^{re.escape(key)} must be a number, got {re.escape(repr(bad))}$"):
        AttackDetector(with_settings({key: bad}))


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("bad", [0, 0.0, -1.0, math.nan, math.inf, -math.inf], ids=repr)
def test_a_key_that_is_not_positive_and_finite_fails_naming_the_key(key: str, bad: float) -> None:
    with pytest.raises(AttackError, match=rf"^{re.escape(key)} must be a positive number, got "):
        AttackDetector(with_settings({key: bad}))


@pytest.mark.parametrize("key", KEYS)
def test_a_whole_number_is_accepted_for_every_key(key: str) -> None:
    AttackDetector(with_settings({key: 1}))


def test_the_stage_reads_every_key_when_built_and_none_later() -> None:
    """A config that loses its keys after construction must not matter: all were read up front."""
    class Forgetful:
        def __init__(self) -> None:
            self.values = dict(SETTINGS)

        def get(self, key: str) -> object:
            return self.values[key]

    forgetful = Forgetful()
    stage = AttackDetector(forgetful)
    forgetful.values.clear()
    assert stage.detect(attack_at()).is_resolved


def test_the_config_error_is_chained_to_the_config_s_own() -> None:
    with pytest.raises(AttackError) as error:
        AttackDetector(StubConfig({}))
    assert isinstance(error.value.__cause__, KeyError)


# =============================================================================
# 2. Wiring faults raise; footage reports
# =============================================================================


def test_a_dataset_with_no_analysed_team_raises(stage: AttackDetector) -> None:
    with pytest.raises(AttackError, match="dataset has no team marked as analysed; team separation must run before the attack"):
        stage.detect(clip(set_flight(), analysed=None))


def test_no_analysed_team_raises_even_when_there_is_no_set_to_follow(stage: AttackDetector) -> None:
    """Wiring is checked before footage: a verdict of no setter contact does not hide it."""
    with pytest.raises(AttackError, match="no team marked as analysed"):
        stage.detect(clip({}, analysed=None, set_contact=None, setter_touched=False))


def test_no_setter_contact_reports_that_there_is_no_set_to_follow(stage: AttackDetector) -> None:
    result = stage.detect(clip(set_flight(), set_contact=None, setter_touched=False))
    assert not result.is_resolved
    assert only_note(result) == "the setter did not touch the second ball: no set to follow"


def test_a_false_verdict_wins_over_a_stray_set_contact(stage: AttackDetector) -> None:
    """``setterTouched`` false means FR-30 checked; a contact beside it is not followed."""
    ball = set_flight()
    result = stage.detect(clip(ball, [seen(ATTACKER, ATTACK, ball)], setter_touched=False))
    assert not result.is_resolved
    assert "did not touch" in only_note(result)


@pytest.mark.parametrize("touched", [None, True], ids=["not-run", "touched"])
def test_no_set_contact_reports_that_fr30_has_not_run_or_could_not_decide(
    stage: AttackDetector, touched: Optional[bool]
) -> None:
    result = stage.detect(clip(set_flight(), set_contact=None, setter_touched=touched))
    assert not result.is_resolved
    assert only_note(result) == "no set contact: FR-30 has not run or could not decide"


@pytest.mark.parametrize("count", [0, 2])
def test_anything_but_one_analysed_side_setter_reports_how_many(
    stage: AttackDetector, count: int
) -> None:
    players = [p for p in default_players() if p.role is not PlayerRole.SETTER]
    players += [Player(track_id=100 + n, team=NEAR, role=PlayerRole.SETTER) for n in range(count)]
    ball = set_flight()
    result = stage.detect(clip(ball, [seen(ATTACKER, ATTACK, ball)], players=players))
    assert not result.is_resolved
    assert only_note(result) == (
        f"{count} analysed-side tracks are marked SETTER; FR-10 names exactly one when it resolves"
    )


def test_a_setter_on_the_other_side_is_not_counted(stage: AttackDetector) -> None:
    players = default_players() + [Player(track_id=99, team=FAR, role=PlayerRole.SETTER)]
    ball = set_flight()
    result = stage.detect(clip(ball, [seen(ATTACKER, ATTACK, ball)], players=players))
    assert result.is_resolved


def test_a_set_contact_outside_the_clip_reports_rather_than_raises(stage: AttackDetector) -> None:
    result = stage.detect(clip(set_flight(), set_contact=FRAMES + 5))
    assert not result.is_resolved
    assert only_note(result) == f"set contact frame {FRAMES + 5} is not in this clip"


def test_an_empty_clip_reports_rather_than_raises(stage: AttackDetector) -> None:
    result = stage.detect(clip({}, frames=0))
    assert not result.is_resolved
    assert "is not in this clip" in only_note(result)


def test_no_ball_after_the_set_reports_the_window_and_the_set_frame(stage: AttackDetector) -> None:
    before = {frame: Point(x=BALL_X, y=APEX_Y) for frame in range(SET - 10, SET + 1)}
    result = stage.detect(clip(before))
    assert not result.is_resolved
    assert only_note(result) == (
        f"no ball position within {WINDOW:g} s after the set at frame {SET}"
    )


def test_a_ball_only_in_the_set_frame_itself_is_not_after_the_set(stage: AttackDetector) -> None:
    result = stage.detect(clip({SET: Point(x=BALL_X, y=APEX_Y)}))
    assert "no ball position" in only_note(result)


def test_a_ball_only_past_the_window_is_not_after_the_set(stage: AttackDetector) -> None:
    late = {frame: Point(x=BALL_X, y=APEX_Y + frame) for frame in range(WINDOW_END + 1, FRAMES)}
    assert "no ball position" in only_note(stage.detect(clip(late)))


def test_a_ball_that_only_rises_has_no_apex(stage: AttackDetector) -> None:
    rising = {frame: Point(x=BALL_X, y=600.0 - STEP * frame) for frame in range(SET + 1, WINDOW_END)}
    result = stage.detect(clip(rising))
    assert not result.is_resolved
    assert only_note(result) == (
        f"the ball never falls {MIN_APEX_DROP:g} px below a highest point within "
        f"{WINDOW:g} s after the set: no apex"
    )
    assert result.apex_frame is None


def test_nobody_in_reach_reports_the_apex_and_both_limits(stage: AttackDetector) -> None:
    ball = set_flight()
    result = stage.detect(clip(ball, [away(ATTACKER, ATTACK)]))
    assert not result.is_resolved
    assert result.apex_frame == APEX
    assert only_note(result) == (
        f"from the apex at frame {APEX} the ball reaches no analysed-side player but the "
        f"setter and the libero within {WINDOW:g} s of the set or {MAX_FALL:g} px of fall"
    )
    assert (result.attack_contact, result.attack_track, result.attack_zone) == (None, None, None)


# =============================================================================
# 3. The ordinary case
# =============================================================================


def test_the_attacker_the_set_reaches_is_found(stage: AttackDetector) -> None:
    result = stage.detect(attack_at())
    assert result.is_resolved
    assert result.attack_contact == ATTACK
    assert result.attack_track == ATTACKER
    assert result.attack_zone == LEFT
    assert result.apex_frame == APEX


def test_the_ball_s_place_against_his_box_is_reported(stage: AttackDetector) -> None:
    across, below = -0.25, 0.125
    result = stage.detect(attack_at(across=across, below=below))
    assert result.across == across
    assert result.below_top == below
    assert result.short_of_net == NET - AT_NET.y


def test_the_note_names_the_track_the_frame_the_apex_and_the_zone(stage: AttackDetector) -> None:
    note = only_note(stage.detect(attack_at(across=-0.25, below=0.125)))
    assert note == (
        f"the ball reaches track {ATTACKER} at frame {ATTACK}, -0.25 box widths across and "
        f"+0.12 box heights below his box's top, after the apex at frame {APEX}; his feet "
        f"project to x {AT_NET.x:.2f} m, {LEFT}"
    )


def test_a_resolved_result_has_no_set_aside_clause_when_nobody_was_set_aside(
    stage: AttackDetector,
) -> None:
    assert "set aside" not in only_note(stage.detect(attack_at()))


@pytest.mark.parametrize("zone", [LEFT, MIDDLE, RIGHT])
def test_the_zone_is_the_band_the_attacker_s_feet_project_into(
    stage: AttackDetector, zone: str
) -> None:
    assert stage.detect(attack_at(position=near_floor(zone))).attack_zone == zone


@pytest.mark.parametrize("zone, mirrored", [(LEFT, RIGHT), (MIDDLE, MIDDLE), (RIGHT, LEFT)])
def test_for_a_far_analysed_team_the_zone_is_from_its_own_view(
    stage: AttackDetector, zone: str, mirrored: str
) -> None:
    """LEFT and RIGHT are the attacking team's: the far team faces the camera."""
    ball = set_flight()
    position = Point(x=NEAR_BAND_X[zone], y=NET + 0.5)
    dataset = clip(ball, [seen(ATTACKER, ATTACK, ball, position=position)], analysed=FAR)
    assert stage.detect(dataset).attack_zone == mirrored


def test_the_zone_comes_from_the_court_model_the_stage_was_given() -> None:
    """A court twice as wide puts the near LEFT zone's far edge where MIDDLE was."""
    wide = CourtModel(width=2 * COURT.width)
    position = near_floor(MIDDLE)
    assert wide.zone_width > position.x, "the wide court's first band covers this x"
    stage = AttackDetector(StubConfig(SETTINGS), court=wide)
    assert stage.detect(attack_at(position=position)).attack_zone == LEFT
    assert AttackDetector(StubConfig(SETTINGS)).detect(attack_at(position=position)).attack_zone == MIDDLE


def test_frames_listed_out_of_order_give_the_same_answer(stage: AttackDetector) -> None:
    dataset = attack_at()
    shuffled = dataclasses.replace(dataset, frames=list(reversed(dataset.frames)))
    assert stage.detect(shuffled) == stage.detect(dataset)


# =============================================================================
# 4. The claims in the docstrings
# =============================================================================

# -- the apex --


def test_a_player_in_reach_before_the_apex_is_not_the_attacker(stage: AttackDetector) -> None:
    """Before the apex the ball passes over players near the setter, a quick middle among them."""
    ball = set_flight()
    dataset = clip(ball, [seen(SECOND, APEX - 1, ball), seen(ATTACKER, ATTACK, ball)])
    result = stage.detect(dataset)
    assert result.attack_track == ATTACKER
    assert result.attack_contact == ATTACK


def test_only_a_player_in_reach_before_the_apex_leaves_it_unresolved(stage: AttackDetector) -> None:
    ball = set_flight()
    result = stage.detect(clip(ball, [seen(SECOND, APEX - 1, ball)]))
    assert not result.is_resolved
    assert result.apex_frame == APEX


def test_a_player_in_reach_at_the_apex_itself_is_the_attacker(stage: AttackDetector) -> None:
    """On a quick set the ball is hit at its apex."""
    ball = set_flight()
    result = stage.detect(clip(ball, [seen(SECOND, APEX, ball), seen(ATTACKER, ATTACK, ball)]))
    assert result.attack_track == SECOND
    assert result.attack_contact == APEX


def test_the_apex_is_the_highest_point_of_the_set_s_flight(stage: AttackDetector) -> None:
    assert stage.detect(attack_at()).apex_frame == APEX


def test_a_tie_for_highest_goes_to_the_later_frame(stage: AttackDetector) -> None:
    ball = set_flight()
    ball[APEX + 1] = ball[APEX]
    for frame in range(APEX + 2, FRAMES):
        if frame in ball:
            ball[frame] = Point(x=BALL_X, y=ball_y(frame - 1))
    assert stage.detect(clip(ball)).apex_frame == APEX + 1


def test_the_apex_is_the_first_high_point_the_ball_falls_far_enough_below(
    stage: AttackDetector,
) -> None:
    """A later, higher point does not displace an apex already confirmed by its drop."""
    first = SET + 2
    ball = {
        SET + 1: Point(x=BALL_X, y=APEX_Y + STEP),
        first: Point(x=BALL_X, y=APEX_Y),
        SET + 3: Point(x=BALL_X, y=APEX_Y + MIN_APEX_DROP),
        SET + 4: Point(x=BALL_X, y=APEX_Y - 100.0),
        SET + 5: Point(x=BALL_X, y=APEX_Y),
    }
    assert stage.detect(clip(ball)).apex_frame == first


def test_a_drop_exactly_the_minimum_confirms_the_apex(stage: AttackDetector) -> None:
    ball = {
        SET + 1: Point(x=BALL_X, y=APEX_Y),
        SET + 2: Point(x=BALL_X, y=APEX_Y + MIN_APEX_DROP),
    }
    assert stage.detect(clip(ball)).apex_frame == SET + 1


def test_a_drop_just_short_of_the_minimum_does_not(stage: AttackDetector) -> None:
    ball = {
        SET + 1: Point(x=BALL_X, y=APEX_Y),
        SET + 2: Point(x=BALL_X, y=APEX_Y + MIN_APEX_DROP - 1.0),
    }
    assert "no apex" in only_note(stage.detect(clip(ball)))


def test_the_spike_itself_may_confirm_the_apex(stage: AttackDetector) -> None:
    """A quick set hit at its apex: the only drop after it is the spike, and it counts."""
    hit = APEX
    ball = set_flight(last=APEX)
    ball[hit + 1] = Point(x=BALL_X, y=APEX_Y + 4 * MIN_APEX_DROP)
    result = stage.detect(clip(ball, [seen(ATTACKER, hit, ball)]))
    assert result.is_resolved
    assert result.attack_contact == hit
    assert result.apex_frame == APEX


def test_a_gap_longer_than_the_flight_gap_restarts_the_apex(stage: AttackDetector) -> None:
    """Positions further apart than the gap start a new flight, and the apex restarts there."""
    second_start = SET + 3 + GAP_FRAMES + 1
    second_apex = second_start + 2
    ball = {
        SET + 1: Point(x=BALL_X, y=150.0),
        SET + 3: Point(x=BALL_X, y=100.0),
        second_start: Point(x=BALL_X, y=APEX_Y + 2 * STEP),
        second_start + 1: Point(x=BALL_X, y=APEX_Y + STEP),
        second_apex: Point(x=BALL_X, y=APEX_Y),
        second_apex + 1: Point(x=BALL_X, y=APEX_Y + MIN_APEX_DROP),
    }
    assert stage.detect(clip(ball)).apex_frame == second_apex


def test_a_gap_exactly_the_flight_gap_is_one_flight(stage: AttackDetector) -> None:
    high = SET + 1
    ball = {
        high: Point(x=BALL_X, y=100.0),
        high + GAP_FRAMES: Point(x=BALL_X, y=100.0 + 4 * MIN_APEX_DROP),
    }
    assert stage.detect(clip(ball)).apex_frame == high


def test_without_the_restart_the_attack_after_a_gap_is_still_found(stage: AttackDetector) -> None:
    """The measured case (0011, 0039): a gap in the set's flight must not lose the attack."""
    ball = {
        SET + 1: Point(x=BALL_X, y=100.0),
    }
    restart = SET + 1 + GAP_FRAMES + 1
    for offset in range(12):
        ball[restart + offset] = Point(x=BALL_X, y=APEX_Y + STEP * abs(offset - 4))
    hit = restart + 9
    result = stage.detect(clip(ball, [seen(ATTACKER, hit, ball)]))
    assert result.apex_frame == restart + 4
    assert result.attack_contact == hit


# -- reach --


@pytest.mark.parametrize("across", [MAX_REACH, -MAX_REACH])
def test_a_ball_exactly_the_reach_across_is_in_reach(stage: AttackDetector, across: float) -> None:
    assert stage.detect(attack_at(across=across)).attack_track == ATTACKER


@pytest.mark.parametrize("across", [MAX_REACH + 1 / 64, -MAX_REACH - 1 / 64])
def test_a_ball_past_the_reach_across_is_not(stage: AttackDetector, across: float) -> None:
    assert not stage.detect(attack_at(across=across)).is_resolved


@pytest.mark.parametrize("below", [-MAX_ABOVE, MAX_BELOW])
def test_a_ball_exactly_on_either_height_limit_is_in_reach(stage: AttackDetector, below: float) -> None:
    assert stage.detect(attack_at(below=below)).attack_track == ATTACKER


@pytest.mark.parametrize(
    "below", [-MAX_ABOVE - 1 / 128, MAX_BELOW + 1 / 128], ids=["too-far-above", "too-far-below"]
)
def test_a_ball_past_either_height_limit_is_not(stage: AttackDetector, below: float) -> None:
    assert not stage.detect(attack_at(below=below)).is_resolved


def test_the_two_height_limits_are_read_from_their_own_keys() -> None:
    """Above and below are separate thresholds: swapping them changes which ball is in reach."""
    above_only = AttackDetector(with_settings({CONFIG_KEY_MAX_ABOVE: MAX_ABOVE, CONFIG_KEY_MAX_BELOW: 1 / 16}))
    assert above_only.detect(attack_at(below=-MAX_ABOVE)).is_resolved
    assert not above_only.detect(attack_at(below=MAX_BELOW)).is_resolved


def test_the_ball_and_the_player_must_be_in_the_same_frame(stage: AttackDetector) -> None:
    """A box that would hold the ball counts only in a frame where the ball was seen."""
    ball = set_flight()
    observation = seen(ATTACKER, ATTACK, ball)
    del ball[ATTACK]
    assert not stage.detect(clip(ball, [observation])).is_resolved


def test_the_first_frame_in_reach_names_the_attacker(stage: AttackDetector) -> None:
    ball = set_flight()
    dataset = clip(
        ball,
        [seen(SECOND, ATTACK + 1, ball), seen(ATTACKER, ATTACK, ball, across=MAX_REACH)],
    )
    result = stage.detect(dataset)
    assert result.attack_track == ATTACKER
    assert result.attack_contact == ATTACK


def test_of_two_in_reach_in_one_frame_the_nearer_the_ball_across_is_the_attacker(
    stage: AttackDetector,
) -> None:
    ball = set_flight()
    farther = seen(SECOND, ATTACK, ball, across=MAX_REACH / 2)
    nearer = seen(ATTACKER, ATTACK, ball, across=-MAX_REACH / 4, position=near_floor(RIGHT))
    for order in ([farther, nearer], [nearer, farther]):
        result = stage.detect(clip(ball, order))
        assert result.attack_track == ATTACKER
        assert result.across == -MAX_REACH / 4
        assert result.attack_zone == RIGHT, "the zone is the chosen attacker's, not the other's"


def test_two_tracks_equally_close_across_resolve_to_the_lower_track_id(
    stage: AttackDetector,
) -> None:
    """Nearest his box's centre line, a tie to the lower track id, whatever the listing order."""
    assert ATTACKER < SECOND
    ball = set_flight()
    lower = seen(ATTACKER, ATTACK, ball, across=-MAX_REACH / 2, position=near_floor(RIGHT))
    higher = seen(SECOND, ATTACK, ball, across=MAX_REACH / 2, position=near_floor(LEFT))
    for order in ([higher, lower], [lower, higher]):
        result = stage.detect(clip(ball, order))
        assert result.attack_track == ATTACKER
        assert result.across == -MAX_REACH / 2
        assert result.attack_zone == RIGHT, "the zone is the lower id's, not the other's"


def test_one_track_seen_twice_in_a_frame_at_the_same_offset_reports_rather_than_raises(
    stage: AttackDetector,
) -> None:
    """Two equal entries must never be compared observation to observation.

    Same track, same offset across and below, same distance short of the net:
    the entries differ only in the observation (its x), which is not orderable.
    """
    ball = set_flight()
    first = seen(ATTACKER, ATTACK, ball, position=near_floor(LEFT))
    second = seen(ATTACKER, ATTACK, ball, position=near_floor(MIDDLE))
    result = stage.detect(clip(ball, [first, second]))
    assert result.is_resolved
    assert result.attack_track == ATTACKER
    assert result.attack_contact == ATTACK
    assert result.across == 0.0


# -- candidates --


@pytest.mark.parametrize(
    "track", [SETTER, LIBERO, BLOCKER, TEAMLESS], ids=["setter", "libero", "other-team", "no-team"]
)
def test_only_analysed_side_players_but_the_setter_and_libero_are_candidates(
    stage: AttackDetector, track: int
) -> None:
    ball = set_flight()
    dataset = clip(ball, [seen(track, ATTACK, ball), seen(ATTACKER, ATTACK + 1, ball)])
    result = stage.detect(dataset)
    assert result.attack_track == ATTACKER
    assert result.attack_contact == ATTACK + 1


def test_the_setter_attacking_the_second_ball_himself_is_not_followed(stage: AttackDetector) -> None:
    ball = set_flight()
    result = stage.detect(clip(ball, [seen(SETTER, ATTACK, ball)]))
    assert not result.is_resolved
    assert "but the setter and the libero" in only_note(result)


def test_a_libero_of_either_team_is_never_a_candidate(stage: AttackDetector) -> None:
    ball = set_flight()
    players = default_players() + [Player(track_id=30, team=NEAR, role=PlayerRole.LIBERO)]
    result = stage.detect(clip(ball, [seen(30, ATTACK, ball)], players=players))
    assert not result.is_resolved


def test_an_observation_with_no_track_is_never_a_candidate(stage: AttackDetector) -> None:
    ball = set_flight()
    untracked = dataclasses.replace(seen(ATTACKER, ATTACK, ball), track_id=None)
    assert not stage.detect(clip(ball, [untracked])).is_resolved


# -- short of the net --


def test_a_back_court_player_under_the_ball_is_set_aside_and_named(stage: AttackDetector) -> None:
    short = 4.0
    ball = set_flight()
    result = stage.detect(
        clip(ball, [seen(ATTACKER, ATTACK, ball, position=near_floor(short=short))])
    )
    assert not result.is_resolved
    assert only_note(result).endswith(
        f"; set aside: track {ATTACKER} at frame {ATTACK}, {short:.2f} m short of the net"
    )


def test_a_player_exactly_the_limit_short_of_the_net_is_not_set_aside(stage: AttackDetector) -> None:
    result = stage.detect(attack_at(position=near_floor(short=MAX_SHORT)))
    assert result.is_resolved
    assert result.short_of_net == MAX_SHORT


def test_a_player_just_past_the_limit_is_set_aside(stage: AttackDetector) -> None:
    result = stage.detect(attack_at(position=near_floor(short=MAX_SHORT + 1 / 64)))
    assert not result.is_resolved
    assert "set aside" in only_note(result)


def test_an_airborne_attacker_s_feet_past_the_net_count_as_negative_short(
    stage: AttackDetector,
) -> None:
    """The floor homography maps a raised point further away: past the net on his side."""
    result = stage.detect(attack_at(position=AIRBORNE))
    assert result.is_resolved
    assert result.short_of_net == -(AIRBORNE.y - NET)


def test_a_player_far_past_the_net_is_never_set_aside(stage: AttackDetector) -> None:
    """Measured: airborne attackers projected 0.38-8.6 m past the net; past it is never short."""
    far_past = Point(x=AIRBORNE.x, y=NET + 8 * MAX_SHORT)
    assert stage.detect(attack_at(position=far_past)).is_resolved


def test_for_a_far_analysed_team_short_of_the_net_is_measured_on_its_own_half(
    stage: AttackDetector,
) -> None:
    ball = set_flight()
    deep = Point(x=NEAR_BAND_X[MIDDLE], y=NET + 4.0)
    result = stage.detect(clip(ball, [seen(ATTACKER, ATTACK, ball, position=deep)], analysed=FAR))
    assert not result.is_resolved
    assert "4.00 m short of the net" in only_note(result)


def test_a_set_aside_player_does_not_stop_the_search_for_a_later_attacker(
    stage: AttackDetector,
) -> None:
    ball = set_flight()
    dataset = clip(
        ball,
        [
            seen(SECOND, ATTACK - 1, ball, position=near_floor(short=4.0)),
            seen(ATTACKER, ATTACK, ball),
        ],
    )
    result = stage.detect(dataset)
    assert result.attack_track == ATTACKER
    assert only_note(result).endswith(
        f"; set aside: track {SECOND} at frame {ATTACK - 1}, 4.00 m short of the net"
    )


def test_a_set_aside_player_beside_the_attacker_in_the_same_frame_loses_to_him(
    stage: AttackDetector,
) -> None:
    """Set aside even when nearer the ball across: back court is not a candidate at all."""
    ball = set_flight()
    dataset = clip(
        ball,
        [
            seen(SECOND, ATTACK, ball, position=near_floor(short=4.0)),
            seen(ATTACKER, ATTACK, ball, across=MAX_REACH),
        ],
    )
    assert stage.detect(dataset).attack_track == ATTACKER


def test_every_set_aside_player_is_named_in_order(stage: AttackDetector) -> None:
    ball = set_flight()
    dataset = clip(
        ball,
        [
            seen(SECOND, ATTACK, ball, position=near_floor(short=2.0)),
            seen(ATTACKER, ATTACK + 1, ball, position=near_floor(short=3.0)),
        ],
    )
    note = only_note(stage.detect(dataset))
    assert note.endswith(
        f"; set aside: track {SECOND} at frame {ATTACK}, 2.00 m short of the net, "
        f"track {ATTACKER} at frame {ATTACK + 1}, 3.00 m short of the net"
    )


# -- where the search ends --


def test_the_search_still_runs_where_the_ball_has_fallen_exactly_the_fall_limit(
    stage: AttackDetector,
) -> None:
    result = stage.detect(attack_at(LAST_IN_FALL))
    assert result.attack_contact == LAST_IN_FALL


def test_the_search_ends_once_the_ball_has_fallen_past_the_fall_limit(stage: AttackDetector) -> None:
    """0127: the only player in reach came past the fall limit, one across the net FR-8 gave our team."""
    result = stage.detect(attack_at(LAST_IN_FALL + 1))
    assert not result.is_resolved
    assert result.apex_frame == APEX


def test_the_fall_limit_ends_the_search_even_if_the_ball_comes_back_up(stage: AttackDetector) -> None:
    ball = set_flight(last=LAST_IN_FALL + 1)
    ball[LAST_IN_FALL + 2] = Point(x=BALL_X, y=APEX_Y + STEP)
    assert not stage.detect(clip(ball, [seen(ATTACKER, LAST_IN_FALL + 2, ball)])).is_resolved


GENTLE_FALL = STEP / 4
"""A fall slow enough that the window, not the fall limit, ends the search."""


def test_the_search_reaches_the_frame_exactly_the_window_after_the_set(stage: AttackDetector) -> None:
    gentle = set_flight(fall_step=GENTLE_FALL)
    assert gentle[WINDOW_END].y - APEX_Y <= MAX_FALL
    result = stage.detect(clip(gentle, [seen(ATTACKER, WINDOW_END, gentle)]))
    assert result.attack_contact == WINDOW_END


def test_the_search_ends_the_window_after_the_set(stage: AttackDetector) -> None:
    gentle = set_flight(fall_step=GENTLE_FALL)
    assert gentle[WINDOW_END + 1].y - APEX_Y <= MAX_FALL, "the fall limit is not what stops it"
    result = stage.detect(clip(gentle, [seen(ATTACKER, WINDOW_END + 1, gentle)]))
    assert not result.is_resolved
    assert result.apex_frame == APEX


# =============================================================================
# 5. What the stage says it does not do
# =============================================================================


def test_it_computes_no_confidence() -> None:
    """The decision is a containment, as FR-30's; the margins are in the notes."""
    assert "confidence" not in {f.name for f in dataclasses.fields(AttackResult)}


def test_it_does_not_take_the_zone_from_the_ball(stage: AttackDetector) -> None:
    """The ball is about 3 m up; the zone is the attacker's court x whatever the ball's image x."""
    ball = {frame: Point(x=1.0, y=point.y) for frame, point in set_flight().items()}
    for zone in (LEFT, RIGHT):
        dataset = clip(ball, [seen(ATTACKER, ATTACK, ball, position=near_floor(zone))])
        assert stage.detect(dataset).attack_zone == zone


def test_it_does_not_correct_the_airborne_attacker_s_position(stage: AttackDetector) -> None:
    """A hitter just across a zone boundary reads in the zone his feet project into."""
    just_middle = Point(x=ZONE_WIDTH + 1 / 64, y=NET + 2.0)
    assert stage.detect(attack_at(position=just_middle)).attack_zone == MIDDLE


# =============================================================================
# 6. Applying the result
# =============================================================================


def test_applying_a_resolved_result_sets_all_three_fields(stage: AttackDetector) -> None:
    dataset = attack_at()
    applied = apply_attack(dataset, stage.detect(dataset))
    assert (applied.attack_contact, applied.attack_track, applied.attack_zone) == (
        ATTACK, ATTACKER, LEFT,
    )


def test_applying_an_unresolved_result_clears_an_earlier_run(stage: AttackDetector) -> None:
    ball = set_flight()
    dataset = clip(ball)
    dataset.attack_contact, dataset.attack_track, dataset.attack_zone = ATTACK, ATTACKER, RIGHT
    applied = apply_attack(dataset, stage.detect(dataset))
    assert (applied.attack_contact, applied.attack_track, applied.attack_zone) == (None, None, None)


def test_applying_returns_a_copy_and_keeps_every_other_field(stage: AttackDetector) -> None:
    dataset = attack_at()
    applied = apply_attack(dataset, stage.detect(dataset))
    assert dataset.attack_zone is None
    assert applied is not dataset
    assert dataclasses.replace(applied, attack_contact=None, attack_track=None, attack_zone=None) == dataset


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


def test_the_cli_finds_the_attack_and_writes_it_back(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(attack_at(), tmp_path / "in.json")
    summary_path = tmp_path / "out" / "summary.json"
    written = tmp_path / "out" / "attack.json"
    code = main(
        [str(source), "--config", str(config_file), "--output", str(summary_path), "--write", str(written)]
    )
    assert code == EXIT_RESOLVED
    printed = json.loads(capsys.readouterr().out)
    assert printed["isResolved"] is True
    assert (printed["attackContact"], printed["attackTrack"], printed["attackZone"]) == (
        ATTACK, ATTACKER, LEFT,
    )
    assert printed["apexFrame"] == APEX
    assert json.loads(summary_path.read_text()) == printed
    restored = read_dataset(written)
    assert (restored.attack_contact, restored.attack_track, restored.attack_zone) == (
        ATTACK, ATTACKER, LEFT,
    )


def test_the_cli_exits_two_and_clears_the_fields_when_unresolved(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    dataset = clip(set_flight())
    dataset.attack_contact, dataset.attack_track, dataset.attack_zone = ATTACK, ATTACKER, LEFT
    source = write_dataset(dataset, tmp_path / "in.json")
    written = tmp_path / "attack.json"
    assert main([str(source), "--config", str(config_file), "--write", str(written)]) == EXIT_UNRESOLVED
    assert json.loads(capsys.readouterr().out)["isResolved"] is False
    raw = json.loads(written.read_text(encoding="utf-8"))
    assert (raw["attackContact"], raw["attackTrack"], raw["attackZone"]) == (None, None, None)


def test_the_cli_writes_nothing_back_without_write(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(attack_at(), tmp_path / "in.json")
    assert main([str(source), "--config", str(config_file)]) == EXIT_RESOLVED
    assert read_dataset(source).attack_zone is None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yaml", "in.json"]


def test_the_cli_reads_the_shipped_config_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    source = write_dataset(attack_at(), tmp_path / "in.json")
    monkeypatch.chdir(REPO_ROOT)
    assert main([str(source)]) == EXIT_RESOLVED


def test_the_cli_fails_on_a_missing_file(tmp_path: Path, config_file: Path, capsys) -> None:
    assert main([str(tmp_path / "absent.json"), "--config", str(config_file)]) == EXIT_FAILED
    assert "absent.json" in capsys.readouterr().err


def test_the_cli_fails_on_a_file_that_is_not_json(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json")
    assert main([str(path), "--config", str(config_file)]) == EXIT_FAILED
    assert "is not valid JSON" in capsys.readouterr().err


@pytest.mark.parametrize("key", KEYS)
def test_the_cli_fails_when_the_config_lacks_a_key(tmp_path: Path, capsys, key: str) -> None:
    config_path = write_config(
        tmp_path / "partial.yaml", {k: v for k, v in SETTINGS.items() if k != key}
    )
    source = write_dataset(attack_at(), tmp_path / "in.json")
    assert main([str(source), "--config", str(config_path)]) == EXIT_FAILED
    assert key in capsys.readouterr().err


def test_the_cli_fails_on_a_missing_config_file(tmp_path: Path, capsys) -> None:
    source = write_dataset(attack_at(), tmp_path / "in.json")
    assert main([str(source), "--config", str(tmp_path / "nowhere.yaml")]) == EXIT_FAILED
    assert "nowhere.yaml" in capsys.readouterr().err


def test_the_cli_fails_on_a_dataset_with_no_analysed_team_and_writes_nothing(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(clip(set_flight(), analysed=None), tmp_path / "in.json")
    written = tmp_path / "attack.json"
    summary = tmp_path / "summary.json"
    code = main(
        [str(source), "--config", str(config_file), "--write", str(written), "--output", str(summary)]
    )
    assert code == EXIT_FAILED
    assert "no team marked as analysed" in capsys.readouterr().err
    assert not written.exists()
    assert not summary.exists()


def test_the_cli_writes_a_current_version_file_from_a_0_4_0_one(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    payload = attack_at().to_dict()
    payload["schemaVersion"] = "0.4.0"
    for key in ("attackContact", "attackTrack", "attackZone"):
        del payload[key]
    source = tmp_path / "old.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    written = tmp_path / "attack.json"
    assert main([str(source), "--config", str(config_file), "--write", str(written)]) == EXIT_RESOLVED
    raw = json.loads(written.read_text(encoding="utf-8"))
    assert raw["schemaVersion"] == SCHEMA_VERSION
    assert raw["attackZone"] == LEFT


def test_describe_reports_every_field_in_camel_case() -> None:
    result = AttackResult(
        is_resolved=True, notes=("n",), attack_contact=1, attack_track=2, attack_zone=LEFT,
        apex_frame=3, across=0.25, below_top=-0.5, short_of_net=-1.0,
    )
    assert describe(result) == {
        "isResolved": True, "attackContact": 1, "attackTrack": 2, "attackZone": LEFT,
        "apexFrame": 3, "across": 0.25, "belowTop": -0.5, "shortOfNet": -1.0, "notes": ["n"],
    }


# =============================================================================
# The package
# =============================================================================


def test_the_package_exports_the_stage_and_not_its_composition_root() -> None:
    import src.attack as package

    assert package.AttackDetector is AttackDetector
    assert package.apply_attack is apply_attack
    assert package.AttackError is AttackError
    assert "main" not in package.__all__
