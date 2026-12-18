"""
Tests for FR-30, set contact: where the ball turns at the setter's hands.

The stage reads a dataset carrying FR-29's serve contact, FR-10's SETTER role
and FR-3's ball path, and says in which frame the setter touched the ball, that
he did not, or why it cannot tell. Every dataset here is built by hand: no
video, no model, no config file and no other stage (NFR-R8).

Units are the stage's own. The ball path is in image pixels, rows growing
downwards, so the ball's lowest point is its *largest* row. A ``dip`` is a
lowest point with a straight fall into it and a straight rise out of it,
spanning exactly the reversal window either side. The setter's box is
``BOX_WIDTH`` by ``BOX_HEIGHT`` pixels with its top at ``BOX_TOP``, and
``at(across, below)`` places the ball that many box widths from the box's
centre line and box heights below its top, so every placement is written in
the quantities the thresholds are stated in.

The frame rate and every threshold are powers of two (or sums of them), so
timestamps, windows and ratios are exact in binary and the inclusive-boundary
tests test the comparison, not the rounding. None is the shipped value.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from pathlib import Path
from typing import Iterable, Optional

import pytest

from src.courtmodel.model import CourtModel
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
from src.setcontact.cli import (
    EXIT_FAILED,
    EXIT_RESOLVED,
    EXIT_UNRESOLVED,
    describe,
    main,
)
from src.setcontact.detector import (
    CONFIG_KEY_MAX_ABOVE,
    CONFIG_KEY_MAX_BELOW,
    CONFIG_KEY_MAX_OFFSET,
    CONFIG_KEY_MAX_REACH,
    CONFIG_KEY_MAX_SHORT_OF_NET,
    CONFIG_KEY_MIN_REVERSAL,
    CONFIG_KEY_REVERSAL_WINDOW,
    Reversal,
    SetContactDetector,
    SetContactError,
    SetContactResult,
    apply_set_contact,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SHIPPED_CONFIG = REPO_ROOT / "config" / "default.yaml"

NEAR = CourtSide.NEAR
FAR = CourtSide.FAR

# -- The test's own settings --------------------------------------------------

FPS = 32.0
WINDOW = 0.25
WINDOW_FRAMES = int(WINDOW * FPS)
MAX_OFFSET = 0.125
OFFSET_FRAMES = int(MAX_OFFSET * FPS)
MIN_REVERSAL = 32.0
MAX_REACH = 0.5
MAX_ABOVE = 0.25
MAX_BELOW = 0.5
MAX_SHORT = 2.0

SETTINGS = {
    CONFIG_KEY_MIN_REVERSAL: MIN_REVERSAL,
    CONFIG_KEY_REVERSAL_WINDOW: WINDOW,
    CONFIG_KEY_MAX_REACH: MAX_REACH,
    CONFIG_KEY_MAX_ABOVE: MAX_ABOVE,
    CONFIG_KEY_MAX_BELOW: MAX_BELOW,
    CONFIG_KEY_MAX_OFFSET: MAX_OFFSET,
    CONFIG_KEY_MAX_SHORT_OF_NET: MAX_SHORT,
}
KEYS = tuple(SETTINGS)

# -- The scene ----------------------------------------------------------------

FRAMES = 128
SERVE = 10
PASS = 30
SET = 60
ATTACK = 90

SETTER = 11
TEAMMATE = 5
OPPONENT = 20

BOX_WIDTH = 64.0
BOX_HEIGHT = 128.0
BOX_LEFT = 600.0
BOX_TOP = 300.0
BOX = Rect(x=BOX_LEFT, y=BOX_TOP, width=BOX_WIDTH, height=BOX_HEIGHT)
CENTRE_X = BOX_LEFT + BOX_WIDTH / 2

DEEP = 2 * MIN_REVERSAL
"""A fall or rise comfortably past the minimum."""


def at(across: float, below: float, box: Rect = BOX) -> Point:
    """The image point ``across`` box widths off ``box``'s centre line and ``below`` its top."""
    return Point(
        x=box.x + box.width / 2 + across * box.width, y=box.y + below * box.height
    )


HANDS = at(0.0, 0.0)
FAR_AWAY = at(8 * MAX_REACH, 0.0)
"""A reversal well outside the setter's reach, at the height of his hands: a pass."""


class StubConfig:
    """A config object with no loader behind it and no defaults."""

    def __init__(self, values: dict[str, object]) -> None:
        self._values = dict(values)

    def get(self, key: str) -> object:
        if key not in self._values:
            raise KeyError(f"{key} is not set")
        return self._values[key]


@pytest.fixture(name="stage")
def stage_fixture() -> SetContactDetector:
    return SetContactDetector(StubConfig(SETTINGS))


@pytest.fixture(name="shipped_stage")
def shipped_stage_fixture() -> SetContactDetector:
    """The stage built from the shipped config; the loader is imported lazily."""
    from src.config.loader import load_config

    return SetContactDetector(load_config(SHIPPED_CONFIG))


# -- Building datasets --------------------------------------------------------


def dip(
    bottom: int,
    where: Point,
    fall: float = DEEP,
    rise: float = DEEP,
    span: int = WINDOW_FRAMES,
) -> dict[int, Point]:
    """A ball path falling ``fall`` pixels into ``where`` at ``bottom`` and rising ``rise`` out.

    The highest point either side lies ``span`` frames from the bottom, so the
    fall and rise measured over the window are exactly the ones given.
    """
    path = {bottom: where}
    for k in range(1, span + 1):
        path[bottom - k] = Point(where.x, where.y - fall * k / span)
        path[bottom + k] = Point(where.x, where.y - rise * k / span)
    return path


def paths(*parts: dict[int, Point]) -> dict[int, Point]:
    """Join path pieces; a later piece overrides an earlier one frame by frame."""
    joined: dict[int, Point] = {}
    for part in parts:
        joined.update(part)
    return joined


COURT = CourtModel()
"""The court the stage builds by default; the net is at ``COURT.net_y``."""


def short_of_net(metres: float, side: CourtSide = NEAR, court: CourtModel = COURT) -> Point:
    """A court position ``metres`` short of the net on ``side``'s own half; negative is past it."""
    y = court.net_y - metres if side is NEAR else court.net_y + metres
    return Point(4.5, y)


SETTER_POSITION = short_of_net(1.0)


def box_at(
    frame: int, track: int = SETTER, box: Rect = BOX, position: Point = SETTER_POSITION
) -> PlayerObservation:
    return PlayerObservation(
        frame_index=frame,
        track_id=track,
        bounding_box=box,
        court_position=position,
    )


def everywhere(
    track: int = SETTER, box: Rect = BOX, position: Point = SETTER_POSITION
) -> list[PlayerObservation]:
    return [box_at(frame, track, box, position) for frame in range(FRAMES)]


def default_players() -> list[Player]:
    return [
        Player(track_id=SETTER, team=NEAR, slot=2, role=PlayerRole.SETTER),
        Player(track_id=TEAMMATE, team=NEAR, slot=4, role=PlayerRole.OUTSIDE),
        Player(track_id=OPPONENT, team=FAR, role=None),
    ]


def clip(
    ball: dict[int, Point],
    observations: Optional[Iterable[PlayerObservation]] = None,
    players: Optional[list[Player]] = None,
    serve_contact: Optional[int] = SERVE,
    analysed: Optional[CourtSide] = NEAR,
    frames: int = FRAMES,
) -> Dataset:
    """A clip of ``frames`` frames at ``FPS`` with this ball path and these boxes.

    By default the setter is seen in every frame in the same box.
    """
    return Dataset(
        clip=ClipMetadata(
            id="synthetic",
            source_file="synthetic.mp4",
            duration=frames / FPS,
            frame_rate=FPS,
            resolution=Size(width=1280, height=720),
        ),
        frames=[
            Frame(index=i, timestamp=i / FPS, ball_position=ball.get(i))
            for i in range(frames)
        ],
        observations=list(everywhere() if observations is None else observations),
        players=default_players() if players is None else players,
        teams=[
            Team(side=NEAR, is_analysed=analysed is NEAR),
            Team(side=FAR, is_analysed=analysed is FAR),
        ],
        serve_contact=serve_contact,
    )


def reversal_frames(result: SetContactResult) -> list[int]:
    return [reversal.frame_index for reversal in result.reversals]


def only_note(result: SetContactResult) -> str:
    assert len(result.notes) == 1
    return result.notes[0]


# =============================================================================
# 1. Construction
# =============================================================================


def test_the_stage_builds_from_every_key(stage: SetContactDetector) -> None:
    assert isinstance(stage, SetContactDetector)


def test_the_stage_builds_from_the_shipped_config(shipped_stage: SetContactDetector) -> None:
    assert isinstance(shipped_stage, SetContactDetector)


def test_the_stage_reads_exactly_the_keys_the_shipped_config_declares_under_set() -> None:
    """Both directions: no stage key missing from the file, no file key the stage ignores."""
    from src.config.loader import load_config

    declared = {key for key in load_config(SHIPPED_CONFIG).keys() if key.startswith("set.")}
    assert declared == set(KEYS)


@pytest.mark.parametrize("key", KEYS)
def test_an_unset_key_fails_when_the_stage_is_built(key: str) -> None:
    values = {k: v for k, v in SETTINGS.items() if k != key}
    with pytest.raises(SetContactError, match=rf"^{re.escape(key)} is not available"):
        SetContactDetector(StubConfig(values))


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("bad", [True, False, "0.5", None, [1.0]], ids=repr)
def test_a_value_that_is_not_a_number_is_refused_by_name(key: str, bad: object) -> None:
    with pytest.raises(SetContactError, match=rf"^{re.escape(key)} must be a number"):
        SetContactDetector(StubConfig({**SETTINGS, key: bad}))


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf], ids=repr)
def test_a_value_that_is_not_finite_is_refused_by_name(key: str, bad: float) -> None:
    with pytest.raises(SetContactError, match=rf"^{re.escape(key)} must be a positive number"):
        SetContactDetector(StubConfig({**SETTINGS, key: bad}))


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("bad", [0, 0.0, -1.0], ids=repr)
def test_a_value_that_is_zero_or_negative_is_refused_by_name(key: str, bad: float) -> None:
    with pytest.raises(SetContactError, match=rf"^{re.escape(key)} must be a positive number"):
        SetContactDetector(StubConfig({**SETTINGS, key: bad}))


@pytest.mark.parametrize("key", KEYS)
def test_an_integer_value_is_a_number(key: str) -> None:
    SetContactDetector(StubConfig({**SETTINGS, key: 1}))


def test_a_config_that_raises_its_own_error_is_reported_with_it() -> None:
    class Failing:
        def get(self, key: str) -> object:
            raise LookupError("the loader broke")

    with pytest.raises(SetContactError, match="is not available: the loader broke"):
        SetContactDetector(Failing())


# =============================================================================
# 2. Wiring faults raise; footage reports
# =============================================================================


def test_a_dataset_with_no_analysed_team_raises(stage: SetContactDetector) -> None:
    with pytest.raises(SetContactError, match="no team marked as analysed"):
        stage.detect(clip(dip(SET, HANDS), analysed=None))


def test_no_analysed_team_raises_even_with_nothing_else_to_go_on(
    stage: SetContactDetector,
) -> None:
    """The wiring check comes first, so a missing serve contact cannot mask it."""
    with pytest.raises(SetContactError, match="no team marked as analysed"):
        stage.detect(clip({}, serve_contact=None, analysed=None))


def test_no_serve_contact_reports_unresolved(stage: SetContactDetector) -> None:
    result = stage.detect(clip(dip(SET, HANDS), serve_contact=None))
    assert result.is_resolved is False
    assert result.setter_touched is None
    assert result.set_contact is None
    assert "no serve contact" in only_note(result)


def test_a_serve_contact_outside_the_clip_reports_unresolved(stage: SetContactDetector) -> None:
    result = stage.detect(clip(dip(SET, HANDS), serve_contact=FRAMES + 5))
    assert result.is_resolved is False
    assert result.setter_touched is None
    assert only_note(result) == f"serve contact frame {FRAMES + 5} is not in this clip"


def test_no_setter_reports_unresolved(stage: SetContactDetector) -> None:
    players = [Player(track_id=SETTER, team=NEAR, role=PlayerRole.OUTSIDE)]
    result = stage.detect(clip(dip(SET, HANDS), players=players))
    assert result.is_resolved is False
    assert result.setter_touched is None
    assert result.setter_track is None
    assert only_note(result).startswith("0 analysed-side tracks are marked SETTER")


def test_two_setters_report_unresolved(stage: SetContactDetector) -> None:
    players = default_players() + [
        Player(track_id=TEAMMATE + 1, team=NEAR, role=PlayerRole.SETTER)
    ]
    result = stage.detect(clip(dip(SET, HANDS), players=players))
    assert result.is_resolved is False
    assert result.setter_touched is None
    assert only_note(result).startswith("2 analysed-side tracks are marked SETTER")


def test_a_setter_on_the_other_team_is_not_the_setter(stage: SetContactDetector) -> None:
    """The far team's SETTER is ignored: alone it leaves no setter."""
    players = [
        Player(track_id=SETTER, team=NEAR, role=PlayerRole.OUTSIDE),
        Player(track_id=OPPONENT, team=FAR, role=PlayerRole.SETTER),
    ]
    observations = everywhere() + everywhere(track=OPPONENT)
    result = stage.detect(clip(dip(SET, HANDS), observations=observations, players=players))
    assert result.is_resolved is False
    assert only_note(result).startswith("0 analysed-side tracks are marked SETTER")


def test_a_setter_on_the_other_team_does_not_make_two(stage: SetContactDetector) -> None:
    players = default_players() + [
        Player(track_id=OPPONENT + 1, team=FAR, role=PlayerRole.SETTER)
    ]
    result = stage.detect(clip(dip(SET, HANDS), players=players))
    assert result.is_resolved is True
    assert result.setter_track == SETTER


def test_a_setter_with_no_team_is_not_the_analysed_setter(stage: SetContactDetector) -> None:
    players = [
        Player(track_id=SETTER, team=None, role=PlayerRole.SETTER),
    ]
    result = stage.detect(clip(dip(SET, HANDS), players=players))
    assert result.is_resolved is False
    assert only_note(result).startswith("0 analysed-side tracks")


def test_the_analysed_team_decides_whose_setter_counts(stage: SetContactDetector) -> None:
    """With the far team analysed, the far SETTER is the setter and the near one is not."""
    players = [
        Player(track_id=SETTER, team=NEAR, role=PlayerRole.SETTER),
        Player(track_id=OPPONENT, team=FAR, role=PlayerRole.SETTER),
    ]
    observations = everywhere(track=OPPONENT)
    result = stage.detect(
        clip(dip(SET, HANDS), observations=observations, players=players, analysed=FAR)
    )
    assert result.setter_track == OPPONENT
    assert result.setter_touched is True


def test_no_ball_reports_unresolved_and_names_the_setter(stage: SetContactDetector) -> None:
    result = stage.detect(clip({}))
    assert result.is_resolved is False
    assert result.setter_touched is None
    assert result.setter_track == SETTER
    assert only_note(result).startswith("no ball position after serve contact")


def test_a_ball_seen_only_up_to_serve_contact_is_no_ball_path(stage: SetContactDetector) -> None:
    ball = {frame: HANDS for frame in range(SERVE + 1)}
    result = stage.detect(clip(ball))
    assert result.is_resolved is False
    assert only_note(result).startswith("no ball position after serve contact")


def test_an_empty_clip_reports_rather_than_raises(stage: SetContactDetector) -> None:
    result = stage.detect(clip({}, observations=[], frames=0))
    assert result.is_resolved is False
    assert result.setter_touched is None


# =============================================================================
# 3. The ordinary case
# =============================================================================


def test_one_reversal_at_the_setter_s_hands_is_the_set(stage: SetContactDetector) -> None:
    result = stage.detect(clip(dip(SET, HANDS)))
    assert result.is_resolved is True
    assert result.set_contact == SET
    assert result.setter_touched is True
    assert result.setter_track == SETTER
    assert reversal_frames(result) == [SET]


def test_one_reversal_away_from_a_visible_setter_is_no_setter_contact(
    stage: SetContactDetector,
) -> None:
    result = stage.detect(clip(dip(SET, FAR_AWAY)))
    assert result.is_resolved is True
    assert result.set_contact is None
    assert result.setter_touched is False
    assert result.setter_track == SETTER
    assert reversal_frames(result) == [SET]


def test_a_ball_with_no_reversal_and_a_visible_setter_is_no_setter_contact(
    stage: SetContactDetector,
) -> None:
    """The setter was seen at every reversal, because there were none."""
    rising = {f: Point(HANDS.x, HANDS.y - f) for f in range(SERVE + 1, FRAMES)}
    result = stage.detect(clip(rising))
    assert result.is_resolved is True
    assert result.setter_touched is False
    assert result.set_contact is None
    assert result.reversals == ()


def test_a_pass_then_a_set_finds_the_set(stage: SetContactDetector) -> None:
    result = stage.detect(clip(paths(dip(PASS, FAR_AWAY), dip(SET, HANDS))))
    assert reversal_frames(result) == [PASS, SET]
    assert result.set_contact == SET
    assert result.setter_touched is True


def test_the_first_reversal_at_his_hands_is_the_set(stage: SetContactDetector) -> None:
    result = stage.detect(clip(paths(dip(SET, HANDS), dip(ATTACK, HANDS))))
    assert reversal_frames(result) == [SET, ATTACK]
    assert result.set_contact == SET


def test_every_reversal_is_reported_even_after_the_set(stage: SetContactDetector) -> None:
    result = stage.detect(clip(paths(dip(PASS, FAR_AWAY), dip(SET, HANDS), dip(ATTACK, FAR_AWAY))))
    assert reversal_frames(result) == [PASS, SET, ATTACK]


# =============================================================================
# 4. The claims in the docstrings
# =============================================================================

# -- What a reversal is -------------------------------------------------------


def test_the_reversal_is_the_largest_image_row_not_the_smallest(
    stage: SetContactDetector,
) -> None:
    """An apex (the ball's highest point, smallest row) is not a reversal."""
    apex = {
        SET + k: Point(HANDS.x, HANDS.y + DEEP * abs(k) / WINDOW_FRAMES)
        for k in range(-WINDOW_FRAMES, WINDOW_FRAMES + 1)
    }
    result = stage.detect(clip(apex))
    assert result.reversals == ()


def test_a_fall_and_rise_of_exactly_the_minimum_count(stage: SetContactDetector) -> None:
    result = stage.detect(clip(dip(SET, HANDS, fall=MIN_REVERSAL, rise=MIN_REVERSAL)))
    assert reversal_frames(result) == [SET]
    assert result.reversals[0].fall == MIN_REVERSAL
    assert result.reversals[0].rise == MIN_REVERSAL


def test_a_fall_short_of_the_minimum_is_not_a_reversal(stage: SetContactDetector) -> None:
    result = stage.detect(clip(dip(SET, HANDS, fall=MIN_REVERSAL - 1, rise=DEEP)))
    assert result.reversals == ()


def test_a_rise_short_of_the_minimum_is_not_a_reversal(stage: SetContactDetector) -> None:
    result = stage.detect(clip(dip(SET, HANDS, fall=DEEP, rise=MIN_REVERSAL - 1)))
    assert result.reversals == ()


def test_the_fall_and_rise_are_measured_to_the_highest_point_in_the_window(
    stage: SetContactDetector,
) -> None:
    result = stage.detect(clip(dip(SET, HANDS, fall=3 * MIN_REVERSAL, rise=2 * MIN_REVERSAL)))
    (reversal,) = result.reversals
    assert reversal.fall == 3 * MIN_REVERSAL
    assert reversal.rise == 2 * MIN_REVERSAL


def test_a_high_point_exactly_one_window_before_counts_for_the_fall(
    stage: SetContactDetector,
) -> None:
    """The window is inclusive: the only point high enough sits exactly on its edge."""
    ball = paths(
        {SET - k: Point(HANDS.x, HANDS.y - 1) for k in range(1, WINDOW_FRAMES)},
        {SET - WINDOW_FRAMES: Point(HANDS.x, HANDS.y - MIN_REVERSAL)},
        {SET: HANDS},
        {SET + k: Point(HANDS.x, HANDS.y - DEEP) for k in range(1, WINDOW_FRAMES + 1)},
    )
    result = stage.detect(clip(ball))
    assert reversal_frames(result) == [SET]


def test_a_high_point_just_outside_the_window_does_not_count_for_the_fall(
    stage: SetContactDetector,
) -> None:
    ball = paths(
        {SET - k: Point(HANDS.x, HANDS.y - 1) for k in range(1, WINDOW_FRAMES + 1)},
        {SET - WINDOW_FRAMES - 1: Point(HANDS.x, HANDS.y - DEEP)},
        {SET: HANDS},
        {SET + k: Point(HANDS.x, HANDS.y - DEEP) for k in range(1, WINDOW_FRAMES + 1)},
    )
    result = stage.detect(clip(ball))
    assert SET not in reversal_frames(result)


def test_a_high_point_just_outside_the_window_does_not_count_for_the_rise(
    stage: SetContactDetector,
) -> None:
    ball = paths(
        {SET - k: Point(HANDS.x, HANDS.y - DEEP) for k in range(1, WINDOW_FRAMES + 1)},
        {SET: HANDS},
        {SET + k: Point(HANDS.x, HANDS.y - 1) for k in range(1, WINDOW_FRAMES + 1)},
        {SET + WINDOW_FRAMES + 1: Point(HANDS.x, HANDS.y - DEEP)},
    )
    result = stage.detect(clip(ball))
    assert SET not in reversal_frames(result)


def test_a_lower_point_just_outside_the_window_does_not_veto_a_reversal(
    stage: SetContactDetector,
) -> None:
    ball = paths(
        dip(SET, HANDS),
        {SET + WINDOW_FRAMES + 1: Point(HANDS.x, HANDS.y + DEEP)},
        {SET - WINDOW_FRAMES - 1: Point(HANDS.x, HANDS.y + DEEP)},
    )
    result = stage.detect(clip(ball))
    assert SET in reversal_frames(result)


def test_a_lower_point_exactly_one_window_after_vetoes_the_reversal(
    stage: SetContactDetector,
) -> None:
    ball = paths(dip(SET, HANDS), {SET + WINDOW_FRAMES: Point(HANDS.x, HANDS.y + 1)})
    result = stage.detect(clip(ball))
    assert SET not in reversal_frames(result)


def test_a_lower_point_exactly_one_window_before_vetoes_the_reversal(
    stage: SetContactDetector,
) -> None:
    ball = paths(dip(SET, HANDS), {SET - WINDOW_FRAMES: Point(HANDS.x, HANDS.y + 1)})
    result = stage.detect(clip(ball))
    assert SET not in reversal_frames(result)


def test_among_equal_rows_the_earliest_is_the_reversal(stage: SetContactDetector) -> None:
    """A flat bottom two frames wide is one reversal, at its first frame."""
    ball = paths(
        {SET - k: Point(HANDS.x, HANDS.y - DEEP * k / WINDOW_FRAMES) for k in range(1, WINDOW_FRAMES + 1)},
        {SET: HANDS, SET + 1: HANDS},
        {
            SET + 1 + k: Point(HANDS.x, HANDS.y - DEEP * k / WINDOW_FRAMES)
            for k in range(1, WINDOW_FRAMES + 1)
        },
    )
    result = stage.detect(clip(ball))
    assert reversal_frames(result) == [SET]
    assert result.set_contact == SET


def test_a_ball_lost_at_its_lowest_point_is_not_a_reversal(stage: SetContactDetector) -> None:
    """A reversal needs a point after it: a ball falling to the floor and lost has no rise."""
    falling = {SET - k: Point(HANDS.x, HANDS.y - DEEP * k / WINDOW_FRAMES) for k in range(WINDOW_FRAMES + 1)}
    result = stage.detect(clip(falling))
    assert result.reversals == ()


def test_a_ball_first_seen_at_its_lowest_point_is_not_a_reversal(
    stage: SetContactDetector,
) -> None:
    rising = {SET + k: Point(HANDS.x, HANDS.y - DEEP * k / WINDOW_FRAMES) for k in range(WINDOW_FRAMES + 1)}
    result = stage.detect(clip(rising))
    assert result.reversals == ()


def test_frames_without_a_ball_are_skipped_not_read_as_a_position(
    stage: SetContactDetector,
) -> None:
    """Every other frame missing still leaves the dip's bottom and its edges."""
    ball = {f: p for f, p in dip(SET, HANDS).items() if (f - SET) % 2 == 0}
    result = stage.detect(clip(ball))
    assert reversal_frames(result) == [SET]


# -- Only after serve contact -------------------------------------------------


def test_a_reversal_at_serve_contact_does_not_count(stage: SetContactDetector) -> None:
    result = stage.detect(clip(dip(SERVE + WINDOW_FRAMES, HANDS), serve_contact=SERVE + WINDOW_FRAMES))
    assert result.reversals == ()
    assert result.setter_touched is not True


def test_a_reversal_before_serve_contact_does_not_count(stage: SetContactDetector) -> None:
    """The serve's own toss turning at the server's hand is before contact."""
    result = stage.detect(clip(paths(dip(PASS, HANDS), dip(SET, FAR_AWAY)), serve_contact=PASS + WINDOW_FRAMES + 1))
    assert reversal_frames(result) == [SET]
    assert result.setter_touched is False


def test_the_ball_at_the_serve_contact_frame_does_not_veto_a_later_reversal(
    stage: SetContactDetector,
) -> None:
    """Strictly later: the ball in the contact frame itself is not on the path."""
    bottom = SERVE + 4
    ball = paths(
        {SERVE: Point(HANDS.x, HANDS.y + DEEP)},
        {bottom - k: Point(HANDS.x, HANDS.y - DEEP * k / 3) for k in range(1, 4)},
        {bottom: HANDS},
        {bottom + k: Point(HANDS.x, HANDS.y - DEEP * k / WINDOW_FRAMES) for k in range(1, WINDOW_FRAMES + 1)},
    )
    result = stage.detect(clip(ball))
    assert reversal_frames(result) == [bottom]


def test_a_lower_ball_before_serve_contact_does_not_veto_a_reversal_after_it(
    stage: SetContactDetector,
) -> None:
    bottom = SERVE + 4
    ball = paths(
        {f: Point(HANDS.x, HANDS.y + DEEP) for f in range(bottom - WINDOW_FRAMES, SERVE)},
        {bottom - k: Point(HANDS.x, HANDS.y - DEEP * k / 3) for k in range(1, 4)},
        {bottom: HANDS},
        {bottom + k: Point(HANDS.x, HANDS.y - DEEP * k / WINDOW_FRAMES) for k in range(1, WINDOW_FRAMES + 1)},
    )
    result = stage.detect(clip(ball))
    assert reversal_frames(result) == [bottom]
    assert result.set_contact == bottom


def test_frames_listed_out_of_order_are_read_in_frame_order(
    stage: SetContactDetector,
) -> None:
    """An asymmetric dip read backwards would swap its fall and rise."""
    dataset = clip(dip(SET, HANDS, fall=3 * MIN_REVERSAL, rise=2 * MIN_REVERSAL))
    dataset.frames = list(reversed(dataset.frames))
    (reversal,) = stage.detect(dataset).reversals
    assert reversal.fall == 3 * MIN_REVERSAL
    assert reversal.rise == 2 * MIN_REVERSAL


# -- Where the setter's box is taken ------------------------------------------


def test_across_and_below_top_are_in_box_widths_and_box_heights(
    stage: SetContactDetector,
) -> None:
    across, below = MAX_REACH / 2, MAX_BELOW / 4
    result = stage.detect(clip(dip(SET, at(across, below))))
    (reversal,) = result.reversals
    assert reversal.across == across
    assert reversal.below_top == below
    assert reversal.setter_seen is True


def test_a_ball_left_of_his_centre_line_is_a_negative_across(
    stage: SetContactDetector,
) -> None:
    result = stage.detect(clip(dip(SET, at(-MAX_REACH / 2, 0.0))))
    assert result.reversals[0].across == -MAX_REACH / 2


def test_a_ball_above_his_box_is_a_negative_below_top(stage: SetContactDetector) -> None:
    result = stage.detect(clip(dip(SET, at(0.0, -MAX_ABOVE / 2))))
    assert result.reversals[0].below_top == -MAX_ABOVE / 2


def test_the_setter_s_box_is_the_observation_nearest_in_time(
    stage: SetContactDetector,
) -> None:
    near_box = BOX
    other_box = Rect(x=BOX_LEFT + 10 * BOX_WIDTH, y=BOX_TOP, width=BOX_WIDTH, height=BOX_HEIGHT)
    observations = [box_at(SET - 1, box=near_box), box_at(SET + 2, box=other_box)]
    result = stage.detect(clip(dip(SET, HANDS), observations=observations))
    assert result.reversals[0].across == 0.0
    assert result.setter_touched is True


def test_a_tie_in_time_takes_the_earlier_observation(stage: SetContactDetector) -> None:
    other_box = Rect(x=BOX_LEFT + 10 * BOX_WIDTH, y=BOX_TOP, width=BOX_WIDTH, height=BOX_HEIGHT)
    earlier_first = [box_at(SET - 2, box=BOX), box_at(SET + 2, box=other_box)]
    later_first = [box_at(SET + 2, box=other_box), box_at(SET - 2, box=BOX)]
    for observations in (earlier_first, later_first):
        result = stage.detect(clip(dip(SET, HANDS), observations=observations))
        assert result.reversals[0].across == 0.0


def test_an_observation_exactly_the_maximum_offset_away_is_used(
    stage: SetContactDetector,
) -> None:
    observations = [box_at(SET + OFFSET_FRAMES)]
    result = stage.detect(clip(dip(SET, HANDS), observations=observations))
    assert result.reversals[0].setter_seen is True
    assert result.setter_touched is True


def test_an_observation_beyond_the_maximum_offset_is_not_used(
    stage: SetContactDetector,
) -> None:
    observations = [box_at(SET + OFFSET_FRAMES + 1), box_at(SET - OFFSET_FRAMES - 1)]
    result = stage.detect(clip(dip(SET, HANDS), observations=observations))
    assert result.reversals[0].setter_seen is False
    assert result.reversals[0].across is None
    assert result.reversals[0].below_top is None


def test_another_player_s_box_at_the_ball_is_not_the_setter(stage: SetContactDetector) -> None:
    """A set taken by another player is not a setter contact.

    The other player stands further from the net than ``set.max_short_of_net_metres``,
    so the doubt rule (section 7 below) does not apply and the answer stands.
    """
    far_box = Rect(x=BOX_LEFT + 10 * BOX_WIDTH, y=BOX_TOP, width=BOX_WIDTH, height=BOX_HEIGHT)
    observations = everywhere(box=far_box) + everywhere(
        track=TEAMMATE, box=BOX, position=short_of_net(2 * MAX_SHORT)
    )
    result = stage.detect(clip(dip(SET, HANDS), observations=observations))
    assert result.is_resolved is True
    assert result.setter_touched is False
    assert result.set_contact is None


def test_an_untracked_box_at_the_ball_is_not_the_setter(stage: SetContactDetector) -> None:
    observations = [
        PlayerObservation(frame_index=f, track_id=None, bounding_box=BOX, court_position=Point(4.5, 8.0))
        for f in range(FRAMES)
    ]
    result = stage.detect(clip(dip(SET, HANDS), observations=observations))
    assert result.reversals[0].setter_seen is False
    assert result.is_resolved is False


# -- At his hands -------------------------------------------------------------


@pytest.mark.parametrize(
    "across, below",
    [
        (MAX_REACH, 0.0),
        (-MAX_REACH, 0.0),
        (0.0, -MAX_ABOVE),
        (0.0, MAX_BELOW),
        (MAX_REACH, MAX_BELOW),
        (-MAX_REACH, -MAX_ABOVE),
    ],
)
def test_the_edges_of_his_hands_are_at_his_hands(
    stage: SetContactDetector, across: float, below: float
) -> None:
    result = stage.detect(clip(dip(SET, at(across, below))))
    assert result.setter_touched is True
    assert result.set_contact == SET


STEP = 1.0 / 64
"""A small exact step past an edge, in box widths or heights."""


@pytest.mark.parametrize(
    "across, below",
    [
        (MAX_REACH + STEP, 0.0),
        (-MAX_REACH - STEP, 0.0),
        (0.0, -MAX_ABOVE - STEP),
        (0.0, MAX_BELOW + STEP),
    ],
    ids=["right", "left", "above", "below"],
)
def test_just_past_an_edge_is_not_at_his_hands(
    stage: SetContactDetector, across: float, below: float
) -> None:
    result = stage.detect(clip(dip(SET, at(across, below))))
    assert reversal_frames(result) == [SET]
    assert result.setter_touched is False
    assert result.set_contact is None


def test_a_ball_at_his_feet_on_his_centre_line_is_not_at_his_hands(
    stage: SetContactDetector,
) -> None:
    """A dig: the ball turns on the setter's line, a box height below his hands."""
    result = stage.detect(clip(dip(SET, at(0.0, 1.0))))
    assert result.setter_touched is False


def test_the_above_and_below_limits_are_not_interchangeable(
    stage: SetContactDetector,
) -> None:
    """``MAX_BELOW`` above the box top is past ``MAX_ABOVE``, which is the smaller."""
    assert MAX_BELOW > MAX_ABOVE
    above = stage.detect(clip(dip(SET, at(0.0, -MAX_BELOW))))
    below = stage.detect(clip(dip(SET, at(0.0, MAX_BELOW))))
    assert above.setter_touched is False
    assert below.setter_touched is True


# -- The measured numbers, against the shipped config ------------------------

# From the module docstring, measured on the rotation clips: at the three sets
# the ball sits -0.23 to +0.01 box widths across and -0.04 to +0.10 box heights
# below the top; every other reversal lies 1.33 box widths or more away, or 0.53
# box heights or more below the top. The sets fall 103-195 px and rise 81-123.
MEASURED_SET_ACROSS = (-0.23, 0.01)
MEASURED_SET_BELOW = (-0.04, 0.10)
MEASURED_OTHER_ACROSS = 1.33
MEASURED_OTHER_BELOW = 0.53
MEASURED_SMALLEST_FALL = 103.0
MEASURED_SMALLEST_RISE = 81.0


@pytest.mark.parametrize("across", MEASURED_SET_ACROSS)
@pytest.mark.parametrize("below", MEASURED_SET_BELOW)
def test_the_shipped_config_puts_every_measured_set_at_his_hands(
    shipped_stage: SetContactDetector, across: float, below: float
) -> None:
    ball = dip(SET, at(across, below), fall=MEASURED_SMALLEST_FALL, rise=MEASURED_SMALLEST_RISE)
    result = shipped_stage.detect(clip(ball))
    assert result.setter_touched is True
    assert result.set_contact == SET


@pytest.mark.parametrize(
    "across, below",
    [
        (MEASURED_OTHER_ACROSS, 0.0),
        (-MEASURED_OTHER_ACROSS, 0.0),
        (0.0, MEASURED_OTHER_BELOW),
    ],
)
def test_the_shipped_config_puts_every_measured_other_reversal_away_from_his_hands(
    shipped_stage: SetContactDetector, across: float, below: float
) -> None:
    result = shipped_stage.detect(clip(dip(SET, at(across, below))))
    assert reversal_frames(result) == [SET]
    assert result.setter_touched is False


# =============================================================================
# 5. What the stage says it does not do
# =============================================================================


def test_no_reversal_at_his_hands_while_he_was_unseen_is_unresolved(
    stage: SetContactDetector,
) -> None:
    """His touch cannot be ruled out where he was not seen."""
    observations = [box_at(f) for f in range(FRAMES) if abs(f - ATTACK) > OFFSET_FRAMES]
    result = stage.detect(clip(paths(dip(PASS, FAR_AWAY), dip(ATTACK, HANDS)), observations=observations))
    assert result.is_resolved is False
    assert result.setter_touched is None
    assert result.set_contact is None
    assert result.setter_track == SETTER
    assert reversal_frames(result) == [PASS, ATTACK]
    assert f"not seen at reversals [{ATTACK}]" in only_note(result)


def test_a_set_at_his_hands_resolves_even_where_he_was_unseen_elsewhere(
    stage: SetContactDetector,
) -> None:
    observations = [box_at(f) for f in range(FRAMES) if abs(f - PASS) > OFFSET_FRAMES]
    result = stage.detect(clip(paths(dip(PASS, HANDS), dip(SET, HANDS)), observations=observations))
    assert result.is_resolved is True
    assert result.set_contact == SET
    assert result.setter_touched is True


def test_a_reversal_where_he_was_unseen_is_never_the_set(stage: SetContactDetector) -> None:
    """Not seen means not placed: the stage does not guess his box."""
    observations = [box_at(f) for f in range(FRAMES) if abs(f - SET) > OFFSET_FRAMES]
    result = stage.detect(clip(dip(SET, HANDS), observations=observations))
    assert result.set_contact is None


def test_applying_the_result_changes_nothing_but_the_two_fields(
    stage: SetContactDetector,
) -> None:
    dataset = clip(dip(SET, HANDS))
    applied = apply_set_contact(dataset, stage.detect(dataset))
    assert dataclasses.replace(applied, set_contact=None, setter_touched=None) == dataset
    assert applied.players == dataset.players
    assert applied.serve_contact == SERVE


# =============================================================================
# 6. The reporting
# =============================================================================


def test_the_set_note_names_the_track_the_frame_and_every_reversal(
    stage: SetContactDetector,
) -> None:
    result = stage.detect(clip(paths(dip(PASS, FAR_AWAY), dip(SET, HANDS))))
    note = only_note(result)
    assert note.startswith(f"the ball turns at the setter's hands (track {SETTER}) at frame {SET}")
    assert f"frame {PASS} (fall {DEEP:.0f} px, rise {DEEP:.0f} px," in note
    assert f"frame {SET} (fall" in note


def test_the_note_reports_the_margins(stage: SetContactDetector) -> None:
    """Confidence is not computed; the margins are in the notes instead."""
    across, below = MAX_REACH / 2, MAX_BELOW / 4
    result = stage.detect(clip(dip(SET, at(across, below))))
    assert f"{across:+.2f} box widths across, {below:+.2f} box heights below his box's top" in only_note(result)


def test_the_no_contact_note_says_he_was_seen_at_every_reversal(
    stage: SetContactDetector,
) -> None:
    note = only_note(stage.detect(clip(dip(SET, FAR_AWAY))))
    assert note.startswith(f"no reversal of the ball is at the setter's hands (track {SETTER})")
    assert "seen at every one" in note


def test_the_no_contact_note_says_none_when_there_was_no_reversal(
    stage: SetContactDetector,
) -> None:
    rising = {f: Point(HANDS.x, HANDS.y - f) for f in range(SERVE + 1, FRAMES)}
    assert only_note(stage.detect(clip(rising))).endswith("reversals none")


def test_an_unseen_reversal_is_described_as_such(stage: SetContactDetector) -> None:
    result = stage.detect(clip(dip(SET, HANDS), observations=[]))
    assert "setter not seen" in only_note(result)


def test_the_reversals_carry_the_ball_position(stage: SetContactDetector) -> None:
    result = stage.detect(clip(dip(SET, HANDS)))
    assert result.reversals[0].position == HANDS


def test_the_summary_uses_the_schema_s_camel_case(stage: SetContactDetector) -> None:
    result = stage.detect(clip(dip(SET, HANDS)))
    assert describe(result) == {
        "isResolved": True,
        "setContact": SET,
        "setterTouched": True,
        "setterTrack": SETTER,
        "otherFrame": None,
        "otherTrack": None,
        "reversals": [
            {
                "frame": SET,
                "position": {"x": HANDS.x, "y": HANDS.y},
                "fall": DEEP,
                "rise": DEEP,
                "across": 0.0,
                "belowTop": 0.0,
            }
        ],
        "notes": list(result.notes),
    }


def test_the_summary_of_an_unseen_reversal_has_no_place() -> None:
    reversal = Reversal(frame_index=SET, position=HANDS, fall=DEEP, rise=DEEP)
    summary = describe(SetContactResult(is_resolved=False, notes=("x",), reversals=(reversal,)))
    assert summary["reversals"][0]["across"] is None
    assert summary["reversals"][0]["belowTop"] is None
    assert summary["setterTouched"] is None


# -- apply_set_contact --------------------------------------------------------


def test_applying_a_set_writes_the_frame_and_true(stage: SetContactDetector) -> None:
    dataset = clip(dip(SET, HANDS))
    applied = apply_set_contact(dataset, stage.detect(dataset))
    assert applied.set_contact == SET
    assert applied.setter_touched is True


def test_applying_no_contact_writes_no_frame_and_false(stage: SetContactDetector) -> None:
    dataset = clip(dip(SET, FAR_AWAY))
    applied = apply_set_contact(dataset, stage.detect(dataset))
    assert applied.set_contact is None
    assert applied.setter_touched is False


def test_applying_an_unresolved_result_clears_an_earlier_run(
    stage: SetContactDetector,
) -> None:
    dataset = clip(dip(SET, HANDS), serve_contact=None)
    dataset.set_contact = PASS
    dataset.setter_touched = True
    applied = apply_set_contact(dataset, stage.detect(dataset))
    assert applied.set_contact is None
    assert applied.setter_touched is None


def test_applying_returns_a_copy(stage: SetContactDetector) -> None:
    dataset = clip(dip(SET, HANDS))
    apply_set_contact(dataset, stage.detect(dataset))
    assert dataset.set_contact is None
    assert dataset.setter_touched is None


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


def test_the_cli_finds_the_set_and_writes_it_back(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(clip(dip(SET, HANDS)), tmp_path / "in.json")
    summary_path = tmp_path / "out" / "summary.json"
    written = tmp_path / "out" / "set.json"
    code = main(
        [str(source), "--config", str(config_file), "--output", str(summary_path), "--write", str(written)]
    )
    assert code == EXIT_RESOLVED
    printed = json.loads(capsys.readouterr().out)
    assert printed["setContact"] == SET
    assert printed["setterTouched"] is True
    assert json.loads(summary_path.read_text()) == printed
    restored = read_dataset(written)
    assert restored.set_contact == SET
    assert restored.setter_touched is True


def test_the_cli_exits_zero_and_writes_false_when_the_setter_did_not_touch(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(clip(dip(SET, FAR_AWAY)), tmp_path / "in.json")
    written = tmp_path / "set.json"
    assert main([str(source), "--config", str(config_file), "--write", str(written)]) == EXIT_RESOLVED
    raw = json.loads(written.read_text(encoding="utf-8"))
    assert raw["setContact"] is None
    assert raw["setterTouched"] is False


def test_the_cli_exits_two_and_clears_both_fields_when_unresolved(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    dataset = clip({})
    dataset.set_contact = SET
    dataset.setter_touched = True
    source = write_dataset(dataset, tmp_path / "in.json")
    written = tmp_path / "set.json"
    code = main([str(source), "--config", str(config_file), "--write", str(written)])
    assert code == EXIT_UNRESOLVED
    assert json.loads(capsys.readouterr().out)["isResolved"] is False
    restored = read_dataset(written)
    assert restored.set_contact is None
    assert restored.setter_touched is None


def test_the_cli_writes_nothing_back_without_write(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(clip(dip(SET, HANDS)), tmp_path / "in.json")
    assert main([str(source), "--config", str(config_file)]) == EXIT_RESOLVED
    assert read_dataset(source).set_contact is None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yaml", "in.json"]


def test_the_cli_reads_the_shipped_config_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    source = write_dataset(clip(dip(SET, HANDS)), tmp_path / "in.json")
    monkeypatch.chdir(REPO_ROOT)
    assert main([str(source)]) == EXIT_RESOLVED


def test_the_cli_fails_on_a_missing_file(tmp_path: Path, config_file: Path, capsys) -> None:
    code = main([str(tmp_path / "absent.json"), "--config", str(config_file)])
    assert code == EXIT_FAILED
    assert "absent.json" in capsys.readouterr().err


def test_the_cli_fails_on_a_file_that_is_not_json(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json")
    assert main([str(path), "--config", str(config_file)]) == EXIT_FAILED
    assert "is not valid JSON" in capsys.readouterr().err


def test_the_cli_fails_when_the_config_lacks_a_key(tmp_path: Path, capsys) -> None:
    partial = {k: v for k, v in SETTINGS.items() if k != CONFIG_KEY_MAX_BELOW}
    config = write_config(tmp_path / "partial.yaml", partial)
    source = write_dataset(clip(dip(SET, HANDS)), tmp_path / "in.json")
    assert main([str(source), "--config", str(config)]) == EXIT_FAILED
    assert CONFIG_KEY_MAX_BELOW in capsys.readouterr().err


def test_the_cli_fails_on_a_missing_config_file(
    tmp_path: Path, capsys
) -> None:
    source = write_dataset(clip(dip(SET, HANDS)), tmp_path / "in.json")
    code = main([str(source), "--config", str(tmp_path / "nowhere.yaml")])
    assert code == EXIT_FAILED
    assert "nowhere.yaml" in capsys.readouterr().err


def test_the_cli_fails_on_a_dataset_with_no_analysed_team(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(clip(dip(SET, HANDS), analysed=None), tmp_path / "in.json")
    assert main([str(source), "--config", str(config_file)]) == EXIT_FAILED
    assert "no team marked as analysed" in capsys.readouterr().err


def test_the_cli_writes_nothing_when_it_fails(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(clip(dip(SET, HANDS), analysed=None), tmp_path / "in.json")
    written = tmp_path / "set.json"
    summary = tmp_path / "summary.json"
    main([str(source), "--config", str(config_file), "--write", str(written), "--output", str(summary)])
    assert not written.exists()
    assert not summary.exists()


def test_the_cli_writes_a_current_version_file_from_a_previous_version_one(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    """A 0.3.0 input written back carries setContact, so it must say the current version."""
    payload = clip(dip(SET, HANDS)).to_dict()
    payload["schemaVersion"] = "0.3.0"
    del payload["setContact"]
    del payload["setterTouched"]
    source = tmp_path / "old.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    written = tmp_path / "set.json"
    assert main([str(source), "--config", str(config_file), "--write", str(written)]) == EXIT_RESOLVED
    raw = json.loads(written.read_text(encoding="utf-8"))
    assert raw["schemaVersion"] == SCHEMA_VERSION
    assert raw["setContact"] == SET
    assert raw["setterTouched"] is True


# =============================================================================
# 7. Another player at the ball is a doubt, not an answer
# =============================================================================

# The setter stays in ``BOX`` throughout; ``OTHER_BOX`` is ten box widths to his
# right, so a ball at its hands is well outside the setter's reach (he is seen
# there and not at the ball). Court positions are metres from ``COURT``'s net.

OTHER_BOX = Rect(x=BOX_LEFT + 10 * BOX_WIDTH, y=BOX_TOP, width=BOX_WIDTH, height=BOX_HEIGHT)
OTHER_HANDS = at(0.0, 0.0, OTHER_BOX)
LIBERO = 7
TEAMMATE_2 = TEAMMATE + 1
NEAR_NET = MAX_SHORT / 2
"""Comfortably within ``MAX_SHORT`` of the net."""


def other_players(*extra: Player) -> list[Player]:
    return default_players() + list(extra)


def other_note(frame: int, track: int, short: float) -> str:
    """The note's fixed opening, stated here rather than read off the source."""
    return (
        f"the ball turns at frame {frame} at the hands of track {track}, "
        f"{short:.2f} m short of the net, and never at the setter's (track {SETTER}): "
        f"another player set, or the setter is misnamed; reversals "
    )


def test_a_reversal_at_a_teammate_s_hands_near_the_net_is_unresolved(
    stage: SetContactDetector,
) -> None:
    observations = everywhere() + everywhere(TEAMMATE, OTHER_BOX, short_of_net(NEAR_NET))
    result = stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations))
    assert result.is_resolved is False
    assert result.setter_touched is None
    assert result.set_contact is None
    assert result.setter_track == SETTER
    assert result.other_frame == SET
    assert result.other_track == TEAMMATE
    assert reversal_frames(result) == [SET]
    assert only_note(result).startswith(other_note(SET, TEAMMATE, NEAR_NET))


def test_the_note_lists_every_reversal_after_the_doubt(stage: SetContactDetector) -> None:
    observations = everywhere() + everywhere(TEAMMATE, OTHER_BOX, short_of_net(NEAR_NET))
    result = stage.detect(
        clip(paths(dip(PASS, FAR_AWAY), dip(SET, OTHER_HANDS)), observations=observations)
    )
    note = only_note(result)
    assert f"frame {PASS} (fall" in note
    assert f"frame {SET} (fall" in note


def test_a_teammate_exactly_the_limit_short_of_the_net_counts(stage: SetContactDetector) -> None:
    observations = everywhere() + everywhere(TEAMMATE, OTHER_BOX, short_of_net(MAX_SHORT))
    result = stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations))
    assert result.is_resolved is False
    assert result.other_track == TEAMMATE
    assert only_note(result).startswith(other_note(SET, TEAMMATE, MAX_SHORT))


def test_a_teammate_further_from_the_net_than_the_limit_does_not_count(
    stage: SetContactDetector,
) -> None:
    """A pass or dig taken deep in the court is no doubt: no setter contact stands."""
    observations = everywhere() + everywhere(
        TEAMMATE, OTHER_BOX, short_of_net(MAX_SHORT + 1.0 / 64)
    )
    result = stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations))
    assert result.is_resolved is True
    assert result.setter_touched is False
    assert result.other_frame is None
    assert result.other_track is None


def test_a_teammate_past_the_net_counts_however_far(stage: SetContactDetector) -> None:
    """Past the net is negative, so it is never more than the limit short of it."""
    past = -3 * MAX_SHORT
    observations = everywhere() + everywhere(TEAMMATE, OTHER_BOX, short_of_net(past))
    assert COURT.side_of(short_of_net(past)) is FAR
    result = stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations))
    assert result.is_resolved is False
    assert result.other_track == TEAMMATE
    assert only_note(result).startswith(other_note(SET, TEAMMATE, past))


def test_a_teammate_standing_on_the_net_line_counts(stage: SetContactDetector) -> None:
    observations = everywhere() + everywhere(TEAMMATE, OTHER_BOX, short_of_net(0.0))
    result = stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations))
    assert result.other_track == TEAMMATE


def test_the_far_team_analysed_measures_short_of_the_net_on_its_own_half(
    stage: SetContactDetector,
) -> None:
    """With the far team analysed, its own half is beyond the net from the camera."""
    players = [
        Player(track_id=OPPONENT, team=FAR, role=PlayerRole.SETTER),
        Player(track_id=OPPONENT + 1, team=FAR, role=PlayerRole.OUTSIDE),
    ]
    near_net = everywhere(OPPONENT) + everywhere(
        OPPONENT + 1, OTHER_BOX, short_of_net(NEAR_NET, side=FAR)
    )
    deep = everywhere(OPPONENT) + everywhere(
        OPPONENT + 1, OTHER_BOX, short_of_net(2 * MAX_SHORT, side=FAR)
    )
    found = stage.detect(
        clip(dip(SET, OTHER_HANDS), observations=near_net, players=players, analysed=FAR)
    )
    clear = stage.detect(
        clip(dip(SET, OTHER_HANDS), observations=deep, players=players, analysed=FAR)
    )
    assert found.other_track == OPPONENT + 1
    assert only_note(found).startswith(
        other_note(SET, OPPONENT + 1, NEAR_NET).replace(f"(track {SETTER})", f"(track {OPPONENT})")
    )
    assert clear.is_resolved is True
    assert clear.setter_touched is False


def test_the_court_position_is_taken_nearest_the_reversal(stage: SetContactDetector) -> None:
    """Deep in the court all clip but at the net at the reversal: counts, and the reverse does not."""
    def track(at_set: Point, elsewhere: Point) -> list[PlayerObservation]:
        return [
            box_at(f, TEAMMATE, OTHER_BOX, at_set if f == SET else elsewhere)
            for f in range(FRAMES)
        ]

    at_net = stage.detect(
        clip(
            dip(SET, OTHER_HANDS),
            observations=everywhere() + track(short_of_net(NEAR_NET), short_of_net(4 * MAX_SHORT)),
        )
    )
    deep = stage.detect(
        clip(
            dip(SET, OTHER_HANDS),
            observations=everywhere() + track(short_of_net(4 * MAX_SHORT), short_of_net(NEAR_NET)),
        )
    )
    assert at_net.other_track == TEAMMATE
    assert deep.other_track is None
    assert deep.setter_touched is False


def test_a_teammate_whose_box_is_not_at_the_ball_does_not_count(
    stage: SetContactDetector,
) -> None:
    """Near the net is not enough: the ball must turn at his hands too."""
    observations = everywhere() + everywhere(TEAMMATE, OTHER_BOX, short_of_net(NEAR_NET))
    result = stage.detect(
        clip(dip(SET, at(0.0, 1.0, OTHER_BOX)), observations=observations)
    )
    assert result.is_resolved is True
    assert result.setter_touched is False
    assert result.other_track is None


def test_a_teammate_seen_only_beyond_the_frame_offset_does_not_count(
    stage: SetContactDetector,
) -> None:
    observations = everywhere() + [
        box_at(f, TEAMMATE, OTHER_BOX, short_of_net(NEAR_NET))
        for f in range(FRAMES)
        if abs(f - SET) > OFFSET_FRAMES
    ]
    result = stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations))
    assert result.is_resolved is True
    assert result.other_track is None


def test_the_setter_s_own_set_wins_over_another_player_s_reversal(
    stage: SetContactDetector,
) -> None:
    """Even an earlier reversal at a teammate's hands at the net does not displace the set."""
    observations = everywhere() + everywhere(TEAMMATE, OTHER_BOX, short_of_net(NEAR_NET))
    result = stage.detect(
        clip(paths(dip(PASS, OTHER_HANDS), dip(SET, HANDS)), observations=observations)
    )
    assert result.is_resolved is True
    assert result.set_contact == SET
    assert result.setter_touched is True
    assert result.other_frame is None
    assert result.other_track is None


def test_the_libero_at_the_ball_near_the_net_does_not_count(stage: SetContactDetector) -> None:
    players = other_players(Player(track_id=LIBERO, team=NEAR, role=PlayerRole.LIBERO))
    observations = everywhere() + everywhere(LIBERO, OTHER_BOX, short_of_net(NEAR_NET))
    result = stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations, players=players))
    assert result.is_resolved is True
    assert result.setter_touched is False
    assert result.other_track is None


def test_the_far_team_at_the_ball_near_the_net_does_not_count(stage: SetContactDetector) -> None:
    """A blocker on the far side, a metre from the net, with the ball turning at his hands."""
    observations = everywhere() + everywhere(OPPONENT, OTHER_BOX, short_of_net(NEAR_NET, side=FAR))
    result = stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations))
    assert result.is_resolved is True
    assert result.setter_touched is False
    assert result.other_track is None


def test_a_player_with_no_team_does_not_count(stage: SetContactDetector) -> None:
    players = other_players(Player(track_id=TEAMMATE_2, team=None, role=None))
    observations = everywhere() + everywhere(TEAMMATE_2, OTHER_BOX, short_of_net(NEAR_NET))
    result = stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations, players=players))
    assert result.is_resolved is True
    assert result.other_track is None


def test_an_untracked_box_at_the_ball_near_the_net_does_not_count(
    stage: SetContactDetector,
) -> None:
    observations = everywhere() + [
        PlayerObservation(
            frame_index=f, track_id=None, bounding_box=OTHER_BOX,
            court_position=short_of_net(NEAR_NET),
        )
        for f in range(FRAMES)
    ]
    result = stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations))
    assert result.is_resolved is True
    assert result.other_track is None


def test_an_unknown_role_teammate_counts(stage: SetContactDetector) -> None:
    """FR-10 marks the others UNKNOWN; only the setter and the libero are left out."""
    players = other_players(Player(track_id=TEAMMATE_2, team=NEAR, role=PlayerRole.UNKNOWN))
    observations = everywhere() + everywhere(TEAMMATE_2, OTHER_BOX, short_of_net(NEAR_NET))
    result = stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations, players=players))
    assert result.other_track == TEAMMATE_2


def test_of_two_teammates_at_one_reversal_the_nearer_the_centre_line_is_named(
    stage: SetContactDetector,
) -> None:
    """The higher id is nearer the ball's line, so the id cannot be what decides."""
    players = other_players(Player(track_id=TEAMMATE_2, team=NEAR, role=PlayerRole.OUTSIDE))
    ball = at(0.0, 0.0, OTHER_BOX)
    offset = Rect(
        x=OTHER_BOX.x + MAX_REACH / 2 * BOX_WIDTH, y=BOX_TOP, width=BOX_WIDTH, height=BOX_HEIGHT
    )
    observations = (
        everywhere()
        + everywhere(TEAMMATE, offset, short_of_net(NEAR_NET))
        + everywhere(TEAMMATE_2, OTHER_BOX, short_of_net(NEAR_NET / 2))
    )
    result = stage.detect(clip(dip(SET, ball), observations=observations, players=players))
    assert result.other_track == TEAMMATE_2
    assert only_note(result).startswith(other_note(SET, TEAMMATE_2, NEAR_NET / 2))


def test_the_nearer_the_centre_line_is_by_distance_not_by_side(
    stage: SetContactDetector,
) -> None:
    """The ball a quarter-reach right of one box's line and half a reach left of the other's.

    The first is nearer; ranking by the signed offset would take the second.
    """
    players = other_players(Player(track_id=TEAMMATE_2, team=NEAR, role=PlayerRole.OUTSIDE))
    ball_right_of = Rect(
        x=OTHER_BOX.x - MAX_REACH / 4 * BOX_WIDTH, y=BOX_TOP, width=BOX_WIDTH, height=BOX_HEIGHT
    )
    ball_left_of = Rect(
        x=OTHER_BOX.x + MAX_REACH / 2 * BOX_WIDTH, y=BOX_TOP, width=BOX_WIDTH, height=BOX_HEIGHT
    )
    observations = (
        everywhere()
        + everywhere(TEAMMATE, ball_left_of, short_of_net(NEAR_NET))
        + everywhere(TEAMMATE_2, ball_right_of, short_of_net(NEAR_NET))
    )
    result = stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations, players=players))
    assert result.other_track == TEAMMATE_2


def test_of_two_teammates_equally_placed_the_lower_track_is_named(
    stage: SetContactDetector,
) -> None:
    players = other_players(Player(track_id=TEAMMATE_2, team=NEAR, role=PlayerRole.OUTSIDE))
    observations = (
        everywhere()
        + everywhere(TEAMMATE_2, OTHER_BOX, short_of_net(NEAR_NET / 2))
        + everywhere(TEAMMATE, OTHER_BOX, short_of_net(NEAR_NET))
    )
    result = stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations, players=players))
    assert result.other_track == TEAMMATE
    assert only_note(result).startswith(other_note(SET, TEAMMATE, NEAR_NET))


def test_a_teammate_too_far_from_the_net_is_passed_over_for_one_near_it(
    stage: SetContactDetector,
) -> None:
    """The nearer-the-line teammate is deep in the court, so the other is named."""
    players = other_players(Player(track_id=TEAMMATE_2, team=NEAR, role=PlayerRole.OUTSIDE))
    offset = Rect(
        x=OTHER_BOX.x + MAX_REACH / 2 * BOX_WIDTH, y=BOX_TOP, width=BOX_WIDTH, height=BOX_HEIGHT
    )
    observations = (
        everywhere()
        + everywhere(TEAMMATE, OTHER_BOX, short_of_net(2 * MAX_SHORT))
        + everywhere(TEAMMATE_2, offset, short_of_net(NEAR_NET))
    )
    result = stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations, players=players))
    assert result.other_track == TEAMMATE_2


def test_the_first_reversal_at_another_player_s_hands_is_named(
    stage: SetContactDetector,
) -> None:
    players = other_players(Player(track_id=TEAMMATE_2, team=NEAR, role=PlayerRole.OUTSIDE))
    second_box = Rect(x=BOX_LEFT - 10 * BOX_WIDTH, y=BOX_TOP, width=BOX_WIDTH, height=BOX_HEIGHT)
    observations = (
        everywhere()
        + everywhere(TEAMMATE_2, OTHER_BOX, short_of_net(NEAR_NET))
        + everywhere(TEAMMATE, second_box, short_of_net(NEAR_NET))
    )
    ball = paths(dip(PASS, OTHER_HANDS), dip(SET, at(0.0, 0.0, second_box)))
    result = stage.detect(clip(ball, observations=observations, players=players))
    assert result.other_frame == PASS
    assert result.other_track == TEAMMATE_2


def test_a_reversal_with_nobody_near_the_net_is_skipped_for_a_later_one(
    stage: SetContactDetector,
) -> None:
    """The pass at a deep teammate's hands is no doubt; the later one at the net is."""
    players = other_players(Player(track_id=TEAMMATE_2, team=NEAR, role=PlayerRole.OUTSIDE))
    second_box = Rect(x=BOX_LEFT - 10 * BOX_WIDTH, y=BOX_TOP, width=BOX_WIDTH, height=BOX_HEIGHT)
    observations = (
        everywhere()
        + everywhere(TEAMMATE_2, OTHER_BOX, short_of_net(2 * MAX_SHORT))
        + everywhere(TEAMMATE, second_box, short_of_net(NEAR_NET))
    )
    ball = paths(dip(PASS, OTHER_HANDS), dip(SET, at(0.0, 0.0, second_box)))
    result = stage.detect(clip(ball, observations=observations, players=players))
    assert result.other_frame == SET
    assert result.other_track == TEAMMATE


def test_the_doubt_takes_precedence_over_the_setter_unseen(stage: SetContactDetector) -> None:
    """The setter is not seen at the reversal; the teammate at the net is named instead."""
    setter_seen = [box_at(f) for f in range(FRAMES) if abs(f - SET) > OFFSET_FRAMES]
    observations = setter_seen + everywhere(TEAMMATE, OTHER_BOX, short_of_net(NEAR_NET))
    result = stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations))
    assert result.reversals[0].setter_seen is False
    assert result.is_resolved is False
    assert result.other_frame == SET
    assert result.other_track == TEAMMATE
    note = only_note(result)
    assert note.startswith(other_note(SET, TEAMMATE, NEAR_NET))
    assert "cannot be ruled out" not in note


def test_the_court_argument_places_the_net() -> None:
    """A longer court puts the same position further from its net."""
    longer = CourtModel(half_length=COURT.half_length + 2 * MAX_SHORT)
    position = short_of_net(NEAR_NET)
    assert longer.distance_to_net(position) > MAX_SHORT
    observations = everywhere() + everywhere(TEAMMATE, OTHER_BOX, position)
    dataset = clip(dip(SET, OTHER_HANDS), observations=observations)
    default = SetContactDetector(StubConfig(SETTINGS)).detect(dataset)
    moved = SetContactDetector(StubConfig(SETTINGS), court=longer).detect(dataset)
    assert default.other_track == TEAMMATE
    assert moved.other_track is None
    assert moved.setter_touched is False


def test_applying_a_doubt_clears_both_fields(stage: SetContactDetector) -> None:
    observations = everywhere() + everywhere(TEAMMATE, OTHER_BOX, short_of_net(NEAR_NET))
    dataset = clip(dip(SET, OTHER_HANDS), observations=observations)
    dataset.set_contact = PASS
    dataset.setter_touched = False
    applied = apply_set_contact(dataset, stage.detect(dataset))
    assert applied.set_contact is None
    assert applied.setter_touched is None


def test_the_summary_names_the_other_frame_and_track(stage: SetContactDetector) -> None:
    observations = everywhere() + everywhere(TEAMMATE, OTHER_BOX, short_of_net(NEAR_NET))
    summary = describe(stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations)))
    assert summary["isResolved"] is False
    assert summary["otherFrame"] == SET
    assert summary["otherTrack"] == TEAMMATE
    assert summary["setContact"] is None
    assert summary["setterTouched"] is None


# -- The measured distances, against the shipped config -----------------------

# From the module docstring: every set FR-30 found on the USA clips was taken
# 4.13 m or less short of the net (USA - Bulgaria rally_0065); on rally_0184
# another player set 7.2 m short, which the check is documented not to see.
MEASURED_FARTHEST_SET_SHORT = 4.13
MEASURED_UNSEEN_OTHER_SET_SHORT = 7.2


@pytest.mark.parametrize(
    "short, counted",
    [(MEASURED_FARTHEST_SET_SHORT, True), (MEASURED_UNSEEN_OTHER_SET_SHORT, False)],
    ids=["rally_0065", "rally_0184"],
)
def test_the_shipped_limit_sees_the_farthest_measured_set_and_not_rally_0184(
    shipped_stage: SetContactDetector, short: float, counted: bool
) -> None:
    observations = everywhere() + everywhere(TEAMMATE, OTHER_BOX, short_of_net(short))
    result = shipped_stage.detect(clip(dip(SET, OTHER_HANDS), observations=observations))
    assert (result.other_track == TEAMMATE) is counted
    assert result.is_resolved is not counted


def test_the_cli_exits_two_and_names_the_other_player(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    observations = everywhere() + everywhere(TEAMMATE, OTHER_BOX, short_of_net(NEAR_NET))
    source = write_dataset(clip(dip(SET, OTHER_HANDS), observations=observations), tmp_path / "in.json")
    written = tmp_path / "set.json"
    code = main([str(source), "--config", str(config_file), "--write", str(written)])
    assert code == EXIT_UNRESOLVED
    printed = json.loads(capsys.readouterr().out)
    assert printed["otherFrame"] == SET
    assert printed["otherTrack"] == TEAMMATE
    assert printed["notes"][0].startswith(other_note(SET, TEAMMATE, NEAR_NET))
    restored = read_dataset(written)
    assert restored.set_contact is None
    assert restored.setter_touched is None


# =============================================================================
# The package
# =============================================================================


def test_the_package_exports_the_stage_and_not_its_composition_root() -> None:
    import src.setcontact as package

    assert package.SetContactDetector is SetContactDetector
    assert package.apply_set_contact is apply_set_contact
    assert "main" not in package.__all__
