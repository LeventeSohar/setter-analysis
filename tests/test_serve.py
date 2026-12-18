"""
Tests for FR-29, serve contact from the server's jump, or else the ball's.

The stage reads a dataset whose tracks carry FR-8's team and finds the frame in
which the serving side's server strikes the ball. Every dataset here is built by
hand: no video, no model, no config file and no other stage (NFR-R8).

Geometry is stated in the stage's own unit. A box is ``HEIGHT`` pixels tall, a
standing player's foot edge is at ``STAND_FOOT``, and an observation that
"rises ``r``" has its foot edge ``r * HEIGHT`` pixels higher in the frame. Every
rise is a multiple of ``MIN_JUMP``, the stub config's threshold, so no number
from the shipped config is restated. The ball, read when no jump is found, is
placed in image rows stated against a standing box's top in box heights, and its
falls as multiples of ``MIN_BALL_DROP``.

Court positions are *markers*: the stage reads them only to ask ``CourtModel``
whether a take-off lies behind a baseline, so each is placed relative to the
model's own ``length`` and ``net_y`` rather than typed as a number of metres.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import re
from pathlib import Path
from typing import Iterable, Optional, Sequence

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
    Point,
    Rect,
    Size,
    Team,
)
from src.serve.cli import EXIT_FAILED, EXIT_RESOLVED, EXIT_UNRESOLVED, describe, main
from src.serve.detector import (
    CONFIG_KEY_BALL_SERVER_WINDOW,
    CONFIG_KEY_EDGE_TOLERANCE,
    CONFIG_KEY_MAX_BALL_GAP,
    CONFIG_KEY_MAX_JUMP_GAP,
    CONFIG_KEY_MAX_TAKE_OFF,
    CONFIG_KEY_MIN_BALL_ABOVE_HEAD,
    CONFIG_KEY_MIN_BALL_DROP,
    CONFIG_KEY_MIN_JUMP,
    CONFIG_KEY_MIN_NEAR_SERVER,
    CONFIG_KEY_NEAR_SERVER_WINDOW,
    CONFIG_KEY_STANDING_WINDOW,
    Jump,
    ServeDetector,
    ServeError,
    ServeResult,
    apply_serve,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

NEAR = CourtSide.NEAR
FAR = CourtSide.FAR

# The test's own values, deliberately not the shipped ones. MIN_JUMP is a
# power-of-two fraction so a rise of exactly MIN_JUMP * HEIGHT pixels divides
# back to exactly MIN_JUMP, which the boundary test needs.
MIN_JUMP = 0.25
STANDING_WINDOW = 1.0
FPS = 30.0
WINDOW_FRAMES = int(STANDING_WINDOW * FPS)
# Metres behind the serving baseline a candidate may take off from, and the
# seconds that join candidates into one group. Neither is the shipped value.
MAX_TAKE_OFF = 2.5
MAX_JUMP_GAP = 0.5
GAP_FRAMES = int(MAX_JUMP_GAP * FPS)
# The analysed team's server waiting cut off by the frame's bottom edge: how
# close to the bottom row counts as cut off, how long he must stand there, and
# how soon after the clip's first frame. None is the shipped value.
EDGE_TOLERANCE = 4.0
MIN_NEAR_SERVER = 0.5
NEAR_SERVER_WINDOW = 2.0
# The ball's flight, when no jump is found: the seconds that split two flights,
# the fall in pixels that makes the highest point a candidate, the seconds up to
# it in which a server must stand behind the baseline, and how many of his box
# heights the ball must be above his box top. None is the shipped value; the
# drop and the height are powers of two so the confidence parts are exact.
MAX_BALL_GAP = 0.2
MIN_BALL_DROP = 64.0
BALL_SERVER_WINDOW = 0.5
MIN_BALL_ABOVE_HEAD = 0.5

SETTINGS = {
    CONFIG_KEY_MIN_JUMP: MIN_JUMP,
    CONFIG_KEY_STANDING_WINDOW: STANDING_WINDOW,
    CONFIG_KEY_MAX_TAKE_OFF: MAX_TAKE_OFF,
    CONFIG_KEY_MAX_JUMP_GAP: MAX_JUMP_GAP,
    CONFIG_KEY_EDGE_TOLERANCE: EDGE_TOLERANCE,
    CONFIG_KEY_MIN_NEAR_SERVER: MIN_NEAR_SERVER,
    CONFIG_KEY_NEAR_SERVER_WINDOW: NEAR_SERVER_WINDOW,
    CONFIG_KEY_MAX_BALL_GAP: MAX_BALL_GAP,
    CONFIG_KEY_MIN_BALL_DROP: MIN_BALL_DROP,
    CONFIG_KEY_BALL_SERVER_WINDOW: BALL_SERVER_WINDOW,
    CONFIG_KEY_MIN_BALL_ABOVE_HEAD: MIN_BALL_ABOVE_HEAD,
}
KEYS = tuple(SETTINGS)

HEIGHT = 200.0
STAND_FOOT = 400.0
# The synthetic frame's size; a standing player's feet are well inside it.
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
STAND_FRAMES = 10
LAND_FRAMES = 5

COURT = CourtModel()
BEHIND_FAR = Point(x=COURT.width / 2, y=COURT.length + MAX_TAKE_OFF / 2)
# Further back than any candidate may take off: the server's routine.
ROUTINE_FAR = Point(x=COURT.width / 2, y=COURT.length + 2 * MAX_TAKE_OFF)
INSIDE_FAR = Point(x=COURT.width / 2, y=COURT.length - 1.0)
AT_FAR_NET = Point(x=COURT.width / 2, y=COURT.net_y + 1.0)
BEHIND_NEAR = Point(x=COURT.width / 2, y=-2.0)

SERVER = 7


class StubConfig:
    """A config object with no loader behind it and no defaults."""

    def __init__(self, values: dict[str, object]) -> None:
        self._values = dict(values)

    def get(self, key: str) -> object:
        if key not in self._values:
            raise KeyError(f"{key} is not set")
        return self._values[key]


@pytest.fixture(name="stage")
def stage_fixture() -> ServeDetector:
    return ServeDetector(StubConfig(SETTINGS))


# -- Building datasets --------------------------------------------------------


def seen(
    frame: int,
    track: Optional[int] = SERVER,
    rise: float = 0.0,
    at: Point = BEHIND_FAR,
    reach: float = 0.0,
    height: float = HEIGHT,
    stand_foot: float = STAND_FOOT,
) -> PlayerObservation:
    """One observation whose foot edge sits ``rise`` box heights above standing.

    ``reach`` extends the box upwards by that many box heights without moving
    the foot edge: a raised arm. ``height`` and ``stand_foot`` change the scale,
    for the depth-invariance test.
    """
    foot = stand_foot - rise * height
    tall = height * (1.0 + reach)
    return PlayerObservation(
        frame_index=frame,
        track_id=track,
        bounding_box=Rect(x=100.0, y=foot - tall, width=height / 3, height=tall),
        court_position=at,
    )


def serve(
    rises: Sequence[float],
    track: int = SERVER,
    start: int = 0,
    at: Point = BEHIND_FAR,
    airborne_at: Optional[Point] = None,
    reaches: Optional[Sequence[float]] = None,
    **scale: float,
) -> list[PlayerObservation]:
    """Stand still, take off with these rises one per frame, then land.

    Standing and landing observations are at ``at``; airborne ones at
    ``airborne_at``, defaulting to ``at``.
    """
    reaches = [0.0] * len(rises) if reaches is None else list(reaches)
    up = at if airborne_at is None else airborne_at
    frame = start
    out = []
    for _ in range(STAND_FRAMES):
        out.append(seen(frame, track, 0.0, at, **scale))
        frame += 1
    for rise, reach in zip(rises, reaches):
        out.append(seen(frame, track, rise, up, reach, **scale))
        frame += 1
    for _ in range(LAND_FRAMES):
        out.append(seen(frame, track, 0.0, at, **scale))
        frame += 1
    return out


def first_airborne(start: int = 0) -> int:
    """The frame of the first airborne observation ``serve`` produces."""
    return start + STAND_FRAMES


def clip(
    observations: Iterable[PlayerObservation],
    teams: Optional[dict[int, Optional[CourtSide]]] = None,
    analysed: Optional[CourtSide] = NEAR,
    frames: Optional[Iterable[int]] = None,
    serve_contact: Optional[int] = None,
    frame_height: int = FRAME_HEIGHT,
) -> Dataset:
    """A dataset holding these observations.

    ``teams`` maps track id to team; by default every track is the far team's.
    ``frames`` defaults to every frame from 0 to the last observation.
    """
    observations = list(observations)
    ids = sorted({o.track_id for o in observations if o.track_id is not None})
    teams = {track: FAR for track in ids} if teams is None else teams
    last = max((o.frame_index for o in observations), default=0)
    indices = range(last + 1) if frames is None else frames
    return Dataset(
        clip=ClipMetadata(
            id="synthetic",
            source_file="synthetic.mp4",
            duration=(last + 1) / FPS,
            frame_rate=FPS,
            resolution=Size(width=FRAME_WIDTH, height=frame_height),
        ),
        frames=[Frame(index=i, timestamp=i / FPS) for i in indices],
        observations=observations,
        players=[Player(track_id=track, team=team) for track, team in teams.items()],
        teams=(
            []
            if analysed is None
            else [
                Team(side=NEAR, is_analysed=analysed is NEAR),
                Team(side=FAR, is_analysed=analysed is FAR),
            ]
        ),
        serve_contact=serve_contact,
    )


def rises(*multiples: float) -> list[float]:
    """Rises stated as multiples of the threshold."""
    return [m * MIN_JUMP for m in multiples]


# -- 1. Construction ----------------------------------------------------------


@pytest.mark.parametrize("key", KEYS)
def test_an_unset_threshold_fails_at_construction_naming_the_key(key: str) -> None:
    partial = {k: v for k, v in SETTINGS.items() if k != key}
    with pytest.raises(ServeError, match=re.escape(key) + " is not available"):
        ServeDetector(StubConfig(partial))


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("value", ("0.25", None, True, [0.25]), ids=("str", "none", "bool", "list"))
def test_a_threshold_that_is_not_a_number_is_refused(key: str, value: object) -> None:
    """``True`` included: it is an int in Python and would pass as 1."""
    with pytest.raises(ServeError, match=re.escape(key) + " must be a number"):
        ServeDetector(StubConfig({**SETTINGS, key: value}))


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("value", (0, 0.0, -0.1, math.nan, math.inf, -math.inf))
def test_a_threshold_that_is_not_a_positive_finite_number_is_refused(
    key: str, value: float
) -> None:
    """A zero threshold calls every flicker a jump; a NaN one compares false always."""
    with pytest.raises(ServeError, match=re.escape(key) + " must be a positive number"):
        ServeDetector(StubConfig({**SETTINGS, key: value}))


def test_an_integer_threshold_is_accepted() -> None:
    ServeDetector(StubConfig({**SETTINGS, CONFIG_KEY_STANDING_WINDOW: 1}))


def test_any_config_failure_becomes_this_stage_s_error() -> None:
    """The loader raises its own error type for a null key; it must not leak."""

    class Refusing:
        def get(self, key: str) -> object:
            raise RuntimeError("declared but not set")

    with pytest.raises(ServeError, match="declared but not set"):
        ServeDetector(Refusing())


def test_the_stage_uses_the_default_court_unless_given_one() -> None:
    assert ServeDetector(StubConfig(SETTINGS)).court == CourtModel()
    other = CourtModel(half_length=12.0)
    assert ServeDetector(StubConfig(SETTINGS), court=other).court is other


# -- 2. Wiring faults raise; footage reports ----------------------------------


def test_a_dataset_with_no_analysed_team_raises(stage: ServeDetector) -> None:
    with pytest.raises(ServeError, match="no team marked as analysed"):
        stage.detect(clip(serve(rises(2, 2)), analysed=None))


def test_a_clip_with_nobody_in_it_reports_rather_than_raises(stage: ServeDetector) -> None:
    result = stage.detect(clip([]))
    assert result.is_resolved is False
    assert result.confidence == 0.0
    assert result.serving_side is FAR
    assert result.contact_frame is None
    assert result.server_track is None
    assert result.jumps == ()
    assert re.search(r"no FAR track jumps", " ".join(result.notes))


def test_a_standing_serve_reports_unresolved_with_a_note(stage: ServeDetector) -> None:
    """A float serve has no jump and is not handled, by decision."""
    result = stage.detect(clip(serve([])))
    assert result.is_resolved is False
    assert result.confidence == 0.0
    assert "a standing serve" in " ".join(result.notes)


# -- 3. The ordinary case -----------------------------------------------------


def test_two_airborne_observations_from_behind_the_far_baseline_are_the_serve(
    stage: ServeDetector,
) -> None:
    result = stage.detect(clip(serve(rises(2, 2))))
    assert result.is_resolved is True
    assert result.serving_side is FAR
    assert result.server_track == SERVER
    assert result.contact_frame == first_airborne(), "equal hands: the earliest"
    assert len(result.jumps) == 1


def test_a_jump_reports_its_first_and_last_airborne_frames(stage: ServeDetector) -> None:
    airborne = rises(1.5, 3, 4, 3, 1.5)
    jump = stage.detect(clip(serve(airborne))).jumps[0]
    assert jump == Jump(
        track_id=SERVER,
        first=first_airborne(),
        last=first_airborne() + len(airborne) - 1,
        contact=first_airborne() + 2,
        peak_rise=pytest.approx(4 * MIN_JUMP),
        take_off=BEHIND_FAR,
    )


def test_the_serving_side_is_whichever_side_is_not_analysed(stage: ServeDetector) -> None:
    """These clips never have the near team serving, but the code reads the other side."""
    observations = serve(rises(2, 2), at=BEHIND_NEAR)
    result = stage.detect(clip(observations, teams={SERVER: NEAR}, analysed=FAR))
    assert result.serving_side is NEAR
    assert result.is_resolved is True
    assert result.server_track == SERVER


def test_the_serve_is_found_among_other_players(stage: ServeDetector) -> None:
    standing_far = [seen(f, 3, at=INSIDE_FAR) for f in range(20)]
    standing_near = [seen(f, 4, at=Point(4.5, 3.0)) for f in range(20)]
    result = stage.detect(
        clip(
            serve(rises(2, 2)) + standing_far + standing_near,
            teams={SERVER: FAR, 3: FAR, 4: NEAR},
        )
    )
    assert result.is_resolved is True
    assert result.server_track == SERVER


# -- 4. The claims in the docstrings ------------------------------------------


def test_one_airborne_observation_is_not_evidence_of_a_jump(stage: ServeDetector) -> None:
    result = stage.detect(clip(serve(rises(4))))
    assert result.is_resolved is False
    assert result.jumps == ()


def test_a_rise_exactly_at_the_threshold_is_not_off_the_floor(stage: ServeDetector) -> None:
    """'more than ``serve.min_jump_box_heights``'."""
    assert stage.detect(clip(serve(rises(1, 1, 1)))).jumps == ()
    assert len(stage.detect(clip(serve(rises(1.01, 1.01, 1.01)))).jumps) == 1


def test_a_grounded_observation_splits_a_run(stage: ServeDetector) -> None:
    """A jump is a run of *consecutive* airborne observations."""
    result = stage.detect(clip(serve(rises(3, 0, 3))))
    assert result.jumps == ()


def test_the_rise_is_in_box_heights_so_a_jump_reads_the_same_at_any_depth(
    stage: ServeDetector,
) -> None:
    """A server far from the camera has a small box and a small pixel rise."""
    big = stage.detect(clip(serve(rises(2, 3)))).jumps[0]
    small = stage.detect(
        clip(serve(rises(2, 3), height=HEIGHT / 4, stand_foot=STAND_FOOT / 4))
    ).jumps[0]
    assert small.peak_rise == pytest.approx(big.peak_rise)
    assert small.peak_rise == pytest.approx(3 * MIN_JUMP)


def test_the_same_pixel_rise_is_a_jump_for_a_small_box_and_not_for_a_large_one(
    stage: ServeDetector,
) -> None:
    pixels = 2 * MIN_JUMP * HEIGHT
    as_small = pixels / (HEIGHT / 2)
    as_large = pixels / (HEIGHT * 4)
    small = serve([as_small, as_small], height=HEIGHT / 2)
    large = serve([as_large, as_large], height=HEIGHT * 4, stand_foot=STAND_FOOT * 4)
    assert stage.detect(clip(small)).is_resolved is True
    assert stage.detect(clip(large)).is_resolved is False


def test_a_spiker_s_jump_at_the_net_is_never_a_serve(stage: ServeDetector) -> None:
    result = stage.detect(clip(serve(rises(4, 4, 4), at=AT_FAR_NET)))
    assert result.is_resolved is False
    assert result.jumps == ()


def test_a_jump_from_inside_the_court_is_not_a_serve_though_his_airborne_feet_project_behind(
    stage: ServeDetector,
) -> None:
    """The take-off is where he stood, not where the homography puts him mid-air."""
    observations = serve(rises(3, 3), at=INSIDE_FAR, airborne_at=BEHIND_FAR)
    assert stage.detect(clip(observations)).jumps == ()


def test_the_take_off_is_the_standing_position_wherever_his_airborne_feet_project(
    stage: ServeDetector,
) -> None:
    observations = serve(rises(3, 3), at=BEHIND_FAR, airborne_at=INSIDE_FAR)
    result = stage.detect(clip(observations))
    assert result.is_resolved is True
    assert result.jumps[0].take_off == BEHIND_FAR


def test_behind_the_baseline_is_asked_of_the_court_model(stage: ServeDetector) -> None:
    """On a longer court the same take-off is in front of the far baseline."""
    longer = CourtModel(half_length=COURT.half_length + 3.0)
    observations = serve(rises(3, 3))
    assert stage.detect(clip(observations)).is_resolved is True
    assert ServeDetector(StubConfig(SETTINGS), longer).detect(clip(observations)).jumps == ()


def test_the_receiving_team_jumping_behind_its_own_baseline_is_not_a_serve(
    stage: ServeDetector,
) -> None:
    observations = serve(rises(3, 3), at=BEHIND_NEAR)
    result = stage.detect(clip(observations, teams={SERVER: NEAR}, analysed=NEAR))
    assert result.jumps == ()


def test_a_track_with_no_team_is_not_considered(stage: ServeDetector) -> None:
    result = stage.detect(clip(serve(rises(3, 3)), teams={SERVER: None}))
    assert result.jumps == ()


def test_the_contact_is_where_the_hand_is_highest_not_the_feet(stage: ServeDetector) -> None:
    """On rally_0001 the feet peak six frames before the hand strikes."""
    feet_peak, hand_peak = 4.0, 3.0
    # At the hand's frame the arm adds more height than the feet lost.
    reach = (feet_peak - hand_peak) * MIN_JUMP * 2
    observations = serve(
        rises(2, feet_peak, hand_peak, 2), reaches=[0.0, 0.0, reach, 0.0]
    )
    jump = stage.detect(clip(observations)).jumps[0]
    assert jump.contact == first_airborne() + 2
    assert jump.peak_rise == pytest.approx(feet_peak * MIN_JUMP)


def test_on_a_tie_the_contact_is_the_earliest_highest_hand(stage: ServeDetector) -> None:
    observations = serve(rises(2, 3, 3, 3, 2))
    assert stage.detect(clip(observations)).contact_frame == first_airborne() + 1


def test_a_frame_the_track_was_not_seen_in_does_not_break_a_run(stage: ServeDetector) -> None:
    """The run counts observations, not frames: a missed frame mid-air is still one jump."""
    observations = serve(rises(2, 3))
    missed = first_airborne() + 1
    observations = [
        o if o.frame_index < missed else seen(o.frame_index + 1, o.track_id, *_rise_of(o))
        for o in observations
    ]
    result = stage.detect(clip(observations))
    assert result.is_resolved is True
    (jump,) = result.jumps
    assert (jump.first, jump.last) == (first_airborne(), first_airborne() + 2)


def _rise_of(observation: PlayerObservation) -> tuple[float, Point]:
    """The rise and court position ``seen`` would need to rebuild an observation."""
    box = observation.bounding_box
    return (STAND_FOOT - (box.y + box.height)) / HEIGHT, observation.court_position


def test_walking_towards_the_camera_moves_the_standing_level_with_him(
    stage: ServeDetector,
) -> None:
    """The reference is the *lowest* foot edge, so it follows a server walking up.

    He walks towards the camera, lowering his foot edge, then jumps. Measured
    against where he started, the jump would be too small to count.
    """
    walk = 2 * MIN_JUMP * HEIGHT
    steps = 10
    observations = [seen(0)] + [
        seen(f, rise=-(walk * f / steps) / HEIGHT) for f in range(1, steps + 1)
    ]
    jump_from = -walk / HEIGHT
    observations += [
        seen(steps + 1, rise=jump_from + 1.5 * MIN_JUMP),
        seen(steps + 2, rise=jump_from + 1.5 * MIN_JUMP),
        seen(steps + 3, rise=jump_from),
    ]
    result = stage.detect(clip(observations))
    assert result.is_resolved is True
    assert result.jumps[0].peak_rise == pytest.approx(1.5 * MIN_JUMP)


def walking_away(frames: int, pixels_per_frame: float) -> list[PlayerObservation]:
    """A server walking steadily away from the camera, foot edge rising."""
    return [seen(f, rise=f * pixels_per_frame / HEIGHT) for f in range(frames)]


def test_the_standing_level_only_reaches_back_the_window(stage: ServeDetector) -> None:
    """Walking away raises the foot edge slowly; within one window it never clears.

    Over the whole walk it clears the threshold several times over, so a
    standing level remembered from the start would call the walk a jump.
    """
    per_frame = 0.5 * MIN_JUMP * HEIGHT / WINDOW_FRAMES
    observations = walking_away(4 * WINDOW_FRAMES, per_frame)
    assert stage.detect(clip(observations)).jumps == ()

    longer = ServeDetector(StubConfig({**SETTINGS, CONFIG_KEY_STANDING_WINDOW: 4 * STANDING_WINDOW}))
    assert longer.detect(clip(observations)).jumps != ()


def test_a_standing_observation_exactly_one_window_back_still_counts(
    stage: ServeDetector,
) -> None:
    """Boundary: the window is inclusive of its far end."""
    observations = [
        seen(0),
        seen(WINDOW_FRAMES - 1, rise=2 * MIN_JUMP),
        seen(WINDOW_FRAMES, rise=2 * MIN_JUMP),
    ]
    assert len(stage.detect(clip(observations)).jumps) == 1


def test_an_observation_in_a_frame_the_dataset_does_not_list_is_ignored(
    stage: ServeDetector,
) -> None:
    observations = serve(rises(3, 3))
    airborne = {first_airborne(), first_airborne() + 1}
    listed = [f for f in range(len(observations)) if f not in airborne]
    result = stage.detect(clip(observations, frames=listed))
    assert result.jumps == ()


def test_two_jumps_far_apart_in_time_resolve_on_the_first(stage: ServeDetector) -> None:
    """'More than one jump' used to report unresolved; now the first group wins."""
    later = first_airborne(start=20)
    observations = serve(rises(3, 3), track=3) + serve(rises(3, 3), track=9, start=20)
    assert later - (first_airborne() + 1) > GAP_FRAMES, "precondition: two groups"
    result = stage.detect(clip(observations))
    assert result.is_resolved is True
    assert result.server_track == 3
    assert result.contact_frame == first_airborne()
    assert [jump.track_id for jump in result.jumps] == [3, 9]
    notes = " ".join(result.notes)
    assert "track 9" in notes and f"frames {later}-{later + 1}" in notes


def test_two_jumps_are_listed_in_the_order_they_began(stage: ServeDetector) -> None:
    observations = serve(rises(3, 3), track=9) + serve(rises(3, 3), track=3, start=20)
    result = stage.detect(clip(observations))
    assert [jump.track_id for jump in result.jumps] == [9, 3]


def test_one_track_jumping_twice_is_two_jumps_and_still_resolves(stage: ServeDetector) -> None:
    observations = serve(rises(3, 3)) + serve(rises(3, 3), start=STAND_FRAMES + 2 + LAND_FRAMES)
    result = stage.detect(clip(observations))
    assert result.is_resolved is True
    assert len(result.jumps) == 2


# -- 4b. Which jump is the serve ---------------------------------------------


def hops(
    segments: Sequence[tuple[int, Point, Sequence[float]]],
    track: int = SERVER,
    start: int = 0,
) -> tuple[list[PlayerObservation], list[tuple[int, int]]]:
    """One track standing and jumping in turn.

    Each segment is ``(standing frames, where, rises)``: stand that many frames
    at ``where``, then leave the floor there with those rises, one per frame.
    The track lands for ``LAND_FRAMES`` at the end. Returns the observations
    and each jump's (first, last) airborne frame.
    """
    frame = start
    out: list[PlayerObservation] = []
    spans = []
    where = BEHIND_FAR
    for stand, where, airborne in segments:
        for _ in range(stand):
            out.append(seen(frame, track, 0.0, where))
            frame += 1
        spans.append((frame, frame + len(airborne) - 1))
        for rise in airborne:
            out.append(seen(frame, track, rise, where))
            frame += 1
    for _ in range(LAND_FRAMES):
        out.append(seen(frame, track, 0.0, where))
        frame += 1
    return out, spans


def notes_of(result: ServeResult) -> str:
    return " ".join(result.notes)


def gap_seconds(dataset: Dataset, earlier_last: int, later_first: int) -> float:
    """The gap the stage measures, from the dataset's own timestamps."""
    times = {frame.index: frame.timestamp for frame in dataset.frames}
    return times[later_first] - times[earlier_last]


def test_a_jump_taking_off_too_far_behind_the_baseline_is_not_a_candidate(
    stage: ServeDetector,
) -> None:
    observations, [(first, last)] = hops([(STAND_FRAMES, ROUTINE_FAR, rises(3, 3))])
    result = stage.detect(clip(observations))
    assert result.is_resolved is False
    assert result.confidence == 0.0
    assert result.contact_frame is None and result.server_track is None
    assert len(result.jumps) == 1, "the rejected jump is still reported"
    notes = notes_of(result)
    assert f"taking off within {MAX_TAKE_OFF:g} m behind its baseline" in notes
    assert f"1 jump(s) took off more than {MAX_TAKE_OFF:g} m behind the baseline" in notes
    assert "the server's routine rather than a serve" in notes
    assert f"track {SERVER} off the floor frames {first}-{last}" in notes


def test_a_take_off_exactly_at_the_limit_is_a_candidate() -> None:
    """'within ``serve.max_take_off_metres``', inclusive."""
    observations, _ = hops([(STAND_FRAMES, ROUTINE_FAR, rises(3, 3))])
    limit = COURT.distance_behind_baseline(ROUTINE_FAR, FAR)
    at_limit = ServeDetector(StubConfig({**SETTINGS, CONFIG_KEY_MAX_TAKE_OFF: limit}))
    assert at_limit.detect(clip(observations)).is_resolved is True
    short = ServeDetector(
        StubConfig({**SETTINGS, CONFIG_KEY_MAX_TAKE_OFF: math.nextafter(limit, 0.0)})
    )
    assert short.detect(clip(observations)).is_resolved is False


def test_the_take_off_limit_is_measured_from_the_serving_side_s_baseline() -> None:
    """A near-side server's distance is -y, not y - length."""
    behind_near = Point(x=COURT.width / 2, y=-MAX_TAKE_OFF / 2)
    routine_near = Point(x=COURT.width / 2, y=-2 * MAX_TAKE_OFF)
    stage = ServeDetector(StubConfig(SETTINGS))
    for at, resolved in ((behind_near, True), (routine_near, False)):
        observations, _ = hops([(STAND_FRAMES, at, rises(3, 3))])
        result = stage.detect(clip(observations, teams={SERVER: NEAR}, analysed=FAR))
        assert result.is_resolved is resolved, at


def test_a_routine_hop_before_the_serve_is_noted_and_the_serve_is_chosen(
    stage: ServeDetector,
) -> None:
    observations, [hop, jump] = hops(
        [(STAND_FRAMES, ROUTINE_FAR, rises(3, 3)), (GAP_FRAMES // 3, BEHIND_FAR, rises(2, 2))]
    )
    result = stage.detect(clip(observations))
    assert result.is_resolved is True
    assert result.contact_frame == jump[0]
    assert [j.first for j in result.jumps] == [hop[0], jump[0]]
    notes = notes_of(result)
    assert "the server's routine rather than a serve" in notes
    assert f"frames {hop[0]}-{hop[1]}" in notes


def test_a_routine_hop_just_after_the_serve_is_never_chosen(stage: ServeDetector) -> None:
    """Were it a candidate it would be within the gap, so the last of the group."""
    observations, [jump, hop] = hops(
        [(STAND_FRAMES, BEHIND_FAR, rises(2, 2)), (GAP_FRAMES // 3, ROUTINE_FAR, rises(3, 3))]
    )
    result = stage.detect(clip(observations))
    assert result.is_resolved is True
    assert result.contact_frame == jump[0]
    assert "the server's routine rather than a serve" in notes_of(result)
    assert f"frames {hop[0]}-{hop[1]}" in notes_of(result)


def test_the_serve_is_the_last_jump_of_a_run_up(stage: ServeDetector) -> None:
    observations, [run_up, jump] = hops(
        [(STAND_FRAMES, BEHIND_FAR, rises(2, 2)), (GAP_FRAMES // 3, BEHIND_FAR, rises(2, 3, 2))]
    )
    result = stage.detect(clip(observations))
    assert result.is_resolved is True
    assert result.contact_frame == jump[0] + 1
    assert result.server_track == SERVER
    notes = notes_of(result)
    assert f"frames {jump[0]}-{jump[1]}" in result.notes[0], "the serve is described first"
    assert f"1 jump(s) just before it, within {MAX_JUMP_GAP:g} s, taken as the run-up" in notes
    assert f"frames {run_up[0]}-{run_up[1]}" in notes


def test_the_server_is_the_track_of_the_last_jump_not_the_first(stage: ServeDetector) -> None:
    first_obs, [run_up] = hops([(STAND_FRAMES, BEHIND_FAR, rises(2, 2))], track=3)
    start = run_up[1] + GAP_FRAMES // 3 - STAND_FRAMES
    second_obs, [jump] = hops([(STAND_FRAMES, BEHIND_FAR, rises(2, 2))], track=9, start=start)
    result = stage.detect(clip(first_obs + second_obs))
    assert result.server_track == 9
    assert result.contact_frame == jump[0]


def test_a_later_group_is_the_rally_and_is_ignored(stage: ServeDetector) -> None:
    observations, [jump, rally] = hops(
        [(STAND_FRAMES, BEHIND_FAR, rises(2, 2)), (2 * GAP_FRAMES, BEHIND_FAR, rises(3, 3))]
    )
    result = stage.detect(clip(observations))
    assert result.is_resolved is True
    assert result.contact_frame == jump[0]
    notes = notes_of(result)
    assert (
        f"1 later jump(s) from behind the baseline, after a gap of more than "
        f"{MAX_JUMP_GAP:g} s, taken as the rally" in notes
    )
    assert f"frames {rally[0]}-{rally[1]}" in notes
    assert "run-up" not in notes


def test_a_gap_of_exactly_the_limit_joins_the_group(stage: ServeDetector) -> None:
    """'within ``serve.max_jump_gap_seconds``', inclusive, measured end to start."""
    observations, [first, second] = hops(
        [(STAND_FRAMES, BEHIND_FAR, rises(2, 2)), (GAP_FRAMES, BEHIND_FAR, rises(2, 2))]
    )
    dataset = clip(observations)
    gap = gap_seconds(dataset, first[1], second[0])
    joined = ServeDetector(StubConfig({**SETTINGS, CONFIG_KEY_MAX_JUMP_GAP: gap}))
    assert joined.detect(dataset).contact_frame == second[0]
    split = ServeDetector(
        StubConfig({**SETTINGS, CONFIG_KEY_MAX_JUMP_GAP: math.nextafter(gap, 0.0)})
    )
    assert split.detect(dataset).contact_frame == first[0]


def test_the_gap_is_from_the_previous_jump_s_last_frame_not_its_first(
    stage: ServeDetector,
) -> None:
    """A long jump: its start is beyond the gap from the next, its end within it."""
    long_air = rises(*([2] * (2 * GAP_FRAMES)))
    observations, [first, second] = hops(
        [(STAND_FRAMES, BEHIND_FAR, long_air), (GAP_FRAMES // 3, BEHIND_FAR, rises(2, 2))]
    )
    assert second[0] - first[0] > GAP_FRAMES, "precondition"
    assert stage.detect(clip(observations)).contact_frame == second[0]


def test_the_gap_is_from_the_previous_candidate_not_the_group_s_first(
    stage: ServeDetector,
) -> None:
    """A chain of hops each close to the last is one group, however long."""
    step = GAP_FRAMES // 2
    observations, spans = hops([(STAND_FRAMES, BEHIND_FAR, rises(2, 2))] + [(step, BEHIND_FAR, rises(2, 2))] * 3)
    assert spans[-1][0] - spans[0][1] > GAP_FRAMES, "precondition: the chain outlasts one gap"
    result = stage.detect(clip(observations))
    assert result.contact_frame == spans[-1][0]
    assert "3 jump(s) just before it" in notes_of(result)


def test_a_routine_hop_does_not_bridge_two_candidates(stage: ServeDetector) -> None:
    """Grouping is over candidates only: a far-back hop between is not a link."""
    step = 2 * GAP_FRAMES // 3
    observations, [jump, hop, later] = hops(
        [
            (STAND_FRAMES, BEHIND_FAR, rises(2, 2)),
            (step, ROUTINE_FAR, rises(2, 2)),
            (step, BEHIND_FAR, rises(2, 2)),
        ]
    )
    assert later[0] - jump[1] > GAP_FRAMES, "precondition: candidates a gap apart"
    result = stage.detect(clip(observations))
    assert result.contact_frame == jump[0]
    assert "taken as the rally" in notes_of(result)


def test_confidence_comes_from_the_chosen_jump_not_the_highest(stage: ServeDetector) -> None:
    """The run-up and the rally both rise higher; only the serve's rise counts."""
    observations, [_, jump, _] = hops(
        [
            (STAND_FRAMES, BEHIND_FAR, rises(4, 4)),
            (GAP_FRAMES // 3, BEHIND_FAR, rises(1.25, 1.25)),
            (2 * GAP_FRAMES, BEHIND_FAR, rises(4, 4)),
        ]
    )
    result = stage.detect(clip(observations))
    assert result.contact_frame == jump[0]
    assert result.confidence == pytest.approx(0.25)


def test_every_jump_is_reported_whichever_is_chosen(stage: ServeDetector) -> None:
    observations, spans = hops(
        [
            (STAND_FRAMES, ROUTINE_FAR, rises(2, 2)),
            (GAP_FRAMES // 3, BEHIND_FAR, rises(2, 2)),
            (GAP_FRAMES // 3, BEHIND_FAR, rises(2, 2)),
            (2 * GAP_FRAMES, BEHIND_FAR, rises(2, 2)),
        ]
    )
    result = stage.detect(clip(observations))
    assert [(j.first, j.last) for j in result.jumps] == spans


# -- 4c. When the analysed team serves ----------------------------------------

# The analysed team's server, waiting behind the near baseline out of the
# picture: his box is cut off by the frame's bottom edge.
NEAR_SERVER = 12
# Comfortably longer than MIN_NEAR_SERVER, and comfortably shorter.
LONG_RUN = int(2 * MIN_NEAR_SERVER * FPS) + 1
SHORT_RUN = int(MIN_NEAR_SERVER * FPS / 2)
# Short of the minimum alone, past it when two are joined end to end.
PART = int(0.8 * MIN_NEAR_SERVER * FPS) + 1
# A run starting a second after the window has closed: a player chasing the
# ball off the bottom of the frame mid-rally.
LATE_START = int((NEAR_SERVER_WINDOW + 1.0) * FPS)


def cut_off(
    frames: Iterable[int], track: int = NEAR_SERVER, foot: float = FRAME_HEIGHT
) -> list[PlayerObservation]:
    """A track whose box ends at ``foot``, the frame's bottom row by default."""
    return [seen(f, track, at=BEHIND_NEAR, stand_foot=foot) for f in frames]


def near_serve_clip(
    observations: Iterable[PlayerObservation],
    extra_teams: Optional[dict[int, Optional[CourtSide]]] = None,
    **kwargs: object,
) -> Dataset:
    """A clip whose ``NEAR_SERVER`` (and any track 13+) is the analysed near team's."""
    observations = list(observations)
    teams = {o.track_id: NEAR for o in observations}
    teams.update(extra_teams or {})
    return clip(observations, teams=teams, analysed=NEAR, **kwargs)


def timestamps(dataset: Dataset) -> dict[int, float]:
    return {frame.index: frame.timestamp for frame in dataset.frames}


def with_settings(**changes: float) -> ServeDetector:
    return ServeDetector(StubConfig({**SETTINGS, **changes}))


def is_near_serve(result: ServeResult) -> bool:
    return "the analysed team serves" in notes_of(result)


def test_an_analysed_track_cut_off_by_the_bottom_edge_at_the_start_means_the_near_team_serves(
    stage: ServeDetector,
) -> None:
    result = stage.detect(near_serve_clip(cut_off(range(LONG_RUN))))
    assert result.is_resolved is False
    assert result.serving_side is NEAR, "the analysed side, not the other one"
    assert result.confidence == 0.0
    assert result.contact_frame is None
    assert result.server_track is None
    assert result.jumps == ()


def test_the_near_serve_note_names_the_track_its_frames_and_why_the_clip_is_out(
    stage: ServeDetector,
) -> None:
    result = stage.detect(near_serve_clip(cut_off(range(LONG_RUN))))
    (note,) = result.notes
    assert note.startswith("the analysed team serves")
    assert f"track {NEAR_SERVER} stands cut off by the frame's bottom edge" in note
    assert f"frames 0-{LONG_RUN - 1}" in note
    assert "only clips where the other team serves are analysed" in note


def test_the_near_serve_check_comes_before_any_jump_is_looked_for(stage: ServeDetector) -> None:
    """A far-side jump that would resolve on its own is not even listed."""
    far = serve(rises(2, 2), track=SERVER)
    assert stage.detect(clip(far)).is_resolved is True, "precondition"
    result = stage.detect(near_serve_clip(cut_off(range(LONG_RUN)) + far, {SERVER: FAR}))
    assert result.is_resolved is False
    assert result.serving_side is NEAR
    assert result.jumps == ()
    assert is_near_serve(result)


def test_a_near_team_standing_inside_the_frame_does_not_serve(stage: ServeDetector) -> None:
    standing = cut_off(range(LONG_RUN), foot=STAND_FOOT)
    far = serve(rises(2, 2), track=SERVER)
    result = stage.detect(near_serve_clip(standing + far, {SERVER: FAR}))
    assert result.is_resolved is True
    assert result.serving_side is FAR
    assert not is_near_serve(result)


def test_a_box_ending_exactly_the_tolerance_above_the_bottom_row_is_cut_off(
    stage: ServeDetector,
) -> None:
    """'within ``serve.frame_edge_tolerance_pixels`` of the bottom row', inclusive."""
    edge = FRAME_HEIGHT - EDGE_TOLERANCE
    assert is_near_serve(stage.detect(near_serve_clip(cut_off(range(LONG_RUN), foot=edge))))
    above = math.nextafter(edge, 0.0)
    assert not is_near_serve(stage.detect(near_serve_clip(cut_off(range(LONG_RUN), foot=above))))


def test_the_edge_tolerance_is_read_from_config() -> None:
    foot = FRAME_HEIGHT - 2 * EDGE_TOLERANCE
    dataset = near_serve_clip(cut_off(range(LONG_RUN), foot=foot))
    assert not is_near_serve(with_settings().detect(dataset))
    wider = with_settings(**{CONFIG_KEY_EDGE_TOLERANCE: 2 * EDGE_TOLERANCE})
    assert is_near_serve(wider.detect(dataset))


def test_the_bottom_edge_is_the_clip_s_own_resolution(stage: ServeDetector) -> None:
    """Feet on row 720 are mid-frame in a 1080-row clip."""
    taller = 3 * FRAME_HEIGHT // 2
    observations = cut_off(range(LONG_RUN))
    assert not is_near_serve(
        stage.detect(near_serve_clip(observations, frame_height=taller))
    )
    assert is_near_serve(
        stage.detect(near_serve_clip(cut_off(range(LONG_RUN), foot=taller), frame_height=taller))
    )


def test_a_short_stay_at_the_bottom_edge_is_not_a_near_serve(stage: ServeDetector) -> None:
    result = stage.detect(near_serve_clip(cut_off(range(SHORT_RUN))))
    assert not is_near_serve(result)
    assert result.serving_side is FAR


def test_a_stay_lasting_exactly_the_minimum_is_a_near_serve() -> None:
    """'for at least ``serve.min_near_server_seconds``', measured from the dataset's timestamps."""
    dataset = near_serve_clip(cut_off(range(SHORT_RUN)))
    times = timestamps(dataset)
    lasted = times[SHORT_RUN - 1] - times[0]
    assert is_near_serve(with_settings(**{CONFIG_KEY_MIN_NEAR_SERVER: lasted}).detect(dataset))
    longer = math.nextafter(lasted, math.inf)
    assert not is_near_serve(with_settings(**{CONFIG_KEY_MIN_NEAR_SERVER: longer}).detect(dataset))


def test_a_run_starting_after_the_window_is_a_player_chasing_the_ball_not_a_server(
    stage: ServeDetector,
) -> None:
    """On the corpus such runs start 6.7 s or later, after the serve."""
    result = stage.detect(near_serve_clip(cut_off(range(LATE_START, LATE_START + LONG_RUN))))
    assert not is_near_serve(result)
    assert result.serving_side is FAR


def test_a_run_starting_exactly_at_the_window_s_end_still_counts() -> None:
    """'starting within ``serve.near_server_window_seconds``', inclusive."""
    dataset = near_serve_clip(cut_off(range(LATE_START, LATE_START + LONG_RUN)))
    times = timestamps(dataset)
    start = times[LATE_START] - times[0]
    assert is_near_serve(with_settings(**{CONFIG_KEY_NEAR_SERVER_WINDOW: start}).detect(dataset))
    shorter = math.nextafter(start, 0.0)
    assert not is_near_serve(
        with_settings(**{CONFIG_KEY_NEAR_SERVER_WINDOW: shorter}).detect(dataset)
    )


def test_only_the_run_s_start_must_fall_in_the_window(stage: ServeDetector) -> None:
    """A server waiting from the first frame until long after the window is still one."""
    long_wait = range(LATE_START + LONG_RUN)
    assert is_near_serve(stage.detect(near_serve_clip(cut_off(long_wait))))


def test_the_window_is_measured_from_the_clip_s_first_frame_not_frame_zero(
    stage: ServeDetector,
) -> None:
    """Rally clips start at frame 15 or so; a clip may start later still."""
    first = LATE_START
    frames = range(first, first + LONG_RUN)
    result = stage.detect(near_serve_clip(cut_off(frames), frames=frames))
    assert is_near_serve(result)
    assert f"frames {first}-{first + LONG_RUN - 1}" in notes_of(result)


def test_a_frame_the_track_was_not_seen_in_does_not_break_its_run(stage: ServeDetector) -> None:
    """Two short sightings either side of a gap, together long enough."""
    gap_end = LONG_RUN - SHORT_RUN
    observations = cut_off(range(SHORT_RUN)) + cut_off(range(gap_end, LONG_RUN))
    assert gap_end > SHORT_RUN, "precondition: frames between them with no sighting"
    result = stage.detect(near_serve_clip(observations))
    assert is_near_serve(result)
    assert f"frames 0-{LONG_RUN - 1}" in notes_of(result)


def test_an_observation_inside_the_frame_breaks_the_run(stage: ServeDetector) -> None:
    """He stepped into the picture: two short stays, neither long enough."""
    step_in = PART
    observations = (
        cut_off(range(step_in))
        + cut_off([step_in], foot=STAND_FOOT)
        + cut_off(range(step_in + 1, 2 * step_in + 1))
    )
    assert is_near_serve(stage.detect(near_serve_clip(cut_off(range(2 * step_in + 1))))), (
        "precondition: unbroken, the same frames are long enough"
    )
    assert not is_near_serve(stage.detect(near_serve_clip(observations)))


def test_a_short_stay_does_not_stop_the_search_for_a_long_one(stage: ServeDetector) -> None:
    second = SHORT_RUN + 1
    observations = (
        cut_off(range(SHORT_RUN))
        + cut_off([SHORT_RUN], foot=STAND_FOOT)
        + cut_off(range(second, second + LONG_RUN))
    )
    result = stage.detect(near_serve_clip(observations))
    assert is_near_serve(result)
    assert f"frames {second}-{second + LONG_RUN - 1}" in notes_of(result)


def test_a_run_is_one_track_s_not_pooled_across_tracks(stage: ServeDetector) -> None:
    """Two players each briefly at the bottom edge, one after the other, are not a server."""
    observations = cut_off(range(PART), track=NEAR_SERVER) + cut_off(
        range(PART, 2 * PART), track=NEAR_SERVER + 1
    )
    assert is_near_serve(stage.detect(near_serve_clip(cut_off(range(2 * PART))))), (
        "precondition: one track over the same frames is long enough"
    )
    assert not is_near_serve(stage.detect(near_serve_clip(observations)))


def test_an_observation_in_a_frame_the_dataset_does_not_list_is_not_a_near_server(
    stage: ServeDetector,
) -> None:
    listed = range(LONG_RUN, LONG_RUN + SHORT_RUN)
    result = stage.detect(near_serve_clip(cut_off(range(LONG_RUN)), frames=listed))
    assert not is_near_serve(result)


def test_the_other_team_at_the_bottom_edge_is_not_the_analysed_team_serving(
    stage: ServeDetector,
) -> None:
    result = stage.detect(clip(cut_off(range(LONG_RUN)), teams={NEAR_SERVER: FAR}))
    assert not is_near_serve(result)
    assert result.serving_side is FAR


def test_a_track_with_no_team_at_the_bottom_edge_is_not_a_near_server(
    stage: ServeDetector,
) -> None:
    """A ball retriever or a photographer FR-8 gave no team."""
    result = stage.detect(clip(cut_off(range(LONG_RUN)), teams={NEAR_SERVER: None}))
    assert not is_near_serve(result)


def test_a_dataset_with_no_frames_reports_rather_than_raises(stage: ServeDetector) -> None:
    result = stage.detect(near_serve_clip(cut_off(range(LONG_RUN)), frames=[]))
    assert result.is_resolved is False
    assert result.serving_side is FAR
    assert "no FAR track jumps" in notes_of(result)


def test_apply_serve_clears_the_contact_when_the_near_team_serves(stage: ServeDetector) -> None:
    dataset = near_serve_clip(cut_off(range(LONG_RUN)), serve_contact=3)
    result = stage.detect(dataset)
    assert is_near_serve(result)
    assert apply_serve(dataset, result).serve_contact is None


def test_the_summary_of_a_near_serve_names_the_near_side(stage: ServeDetector) -> None:
    summary = describe(stage.detect(near_serve_clip(cut_off(range(LONG_RUN)))))
    assert summary["servingSide"] == NEAR.value
    assert summary["isResolved"] is False
    assert summary["contactFrame"] is None
    assert summary["jumps"] == []


# -- 4d. When no jump is found: the ball --------------------------------------

# Image rows of the ball, stated against a standing server's box top
# (``STAND_FOOT - HEIGHT``) in his own box heights, so the height above his head
# is exact. A row is smaller higher in the frame.
BOX_TOP = STAND_FOOT - HEIGHT
# Frames of the window up to the apex, rounded down so a server seen this many
# frames before the apex is inside it.
BALL_WINDOW_FRAMES = int(BALL_SERVER_WINDOW * FPS)
# The ball's highest point in the ordinary case, and the frame it is reached.
APEX_FRAME = 2 * BALL_WINDOW_FRAMES


def above_head(box_heights: float, top: float = BOX_TOP, height: float = HEIGHT) -> float:
    """The image row ``box_heights`` of a box's height above its top."""
    return top - box_heights * height


def with_ball(dataset: Dataset, rows: dict[int, float]) -> Dataset:
    """The dataset with the ball placed at these rows, in these frames only."""
    frames = [
        dataclasses.replace(frame, ball_position=Point(x=640.0, y=rows[frame.index]))
        if frame.index in rows
        else frame
        for frame in dataset.frames
    ]
    return dataclasses.replace(dataset, frames=frames)


def arc(
    apex_frame: int = APEX_FRAME,
    apex: float = above_head(2 * MIN_BALL_ABOVE_HEAD),
    drop: float = 2 * MIN_BALL_DROP,
    up: int = 3,
    down: int = 3,
) -> dict[int, float]:
    """A ball rising for ``up`` frames to ``apex`` and falling ``drop`` pixels over ``down``."""
    rows = {apex_frame - up + i: apex + (up - i) * MIN_BALL_DROP / 4 for i in range(up)}
    rows[apex_frame] = apex
    rows.update({apex_frame + i: apex + drop * i / down for i in range(1, down + 1)})
    return rows


def waiting(
    frames: Iterable[int],
    track: int = SERVER,
    at: Point = BEHIND_FAR,
    **scale: float,
) -> list[PlayerObservation]:
    """A player standing still, not jumping, in these frames."""
    return [seen(f, track, at=at, **scale) for f in frames]


def ball_clip(
    observations: Iterable[PlayerObservation],
    rows: dict[int, float],
    teams: Optional[dict[int, Optional[CourtSide]]] = None,
    **kwargs: object,
) -> Dataset:
    """A far-serving clip with no jump in it unless one is given, and this ball."""
    observations = list(observations)
    last = max([*rows, *(o.frame_index for o in observations)], default=0)
    kwargs.setdefault("frames", range(last + 1))
    return with_ball(clip(observations, teams=teams, **kwargs), rows)


def whole_clip() -> range:
    """A server standing behind the far baseline from the first frame past the fall."""
    return range(APEX_FRAME + 2 * BALL_WINDOW_FRAMES)


def from_ball(result: ServeResult) -> bool:
    return "from the ball" in notes_of(result)


def test_with_no_jump_the_serve_is_read_off_the_ball_s_highest_point(
    stage: ServeDetector,
) -> None:
    result = stage.detect(ball_clip(waiting(whole_clip()), arc()))
    assert result.is_resolved is True
    assert result.serving_side is FAR
    assert result.contact_frame == APEX_FRAME
    assert result.server_track == SERVER
    assert result.jumps == ()
    assert from_ball(result)


def test_the_ball_note_names_the_frame_the_fall_the_height_and_the_track(
    stage: ServeDetector,
) -> None:
    drop = 1.5 * MIN_BALL_DROP
    above = 3 * MIN_BALL_ABOVE_HEAD
    rows = arc(apex=above_head(above), drop=drop)
    result = stage.detect(ball_clip(waiting(whole_clip()), rows))
    first = result.notes[0]
    assert first.startswith(f"from the ball: highest at frame {APEX_FRAME}")
    assert f"falling {drop:.0f} px" in first
    assert f"{above:.2f} box heights above the head of track {SERVER}" in first
    assert "no FAR track jumps" in first, "and why the jump was not used"


def test_with_no_ball_and_no_jump_the_note_says_neither_was_found(
    stage: ServeDetector,
) -> None:
    result = stage.detect(ball_clip(waiting(whole_clip()), {}))
    assert result.is_resolved is False
    assert result.confidence == 0.0
    assert result.contact_frame is None
    assert result.server_track is None
    note = notes_of(result)
    assert "no FAR track jumps" in note
    assert f"no ball rises above the head of a player behind it and falls {MIN_BALL_DROP:g} px" in note
    assert "a standing serve whose ball was not seen" in note


def test_a_ball_with_nobody_behind_the_baseline_is_not_a_serve(stage: ServeDetector) -> None:
    result = stage.detect(ball_clip([], arc()))
    assert result.is_resolved is False
    assert "no ball rises above the head" in notes_of(result)


def test_a_jump_serve_wins_over_the_ball(stage: ServeDetector) -> None:
    observations = serve(rises(2, 2))
    late = len(observations) + 2 * BALL_WINDOW_FRAMES
    rows = arc(apex_frame=late)
    observations += waiting(range(len(observations), late + 1))
    result = stage.detect(ball_clip(observations, rows))
    assert stage.detect(ball_clip(waiting(range(late + 1)), rows)).contact_frame == late, (
        "precondition: the ball alone would resolve at its own frame"
    )
    assert result.contact_frame == first_airborne()
    assert not from_ball(result)


def test_a_routine_jump_alone_falls_back_on_the_ball_and_is_still_listed(
    stage: ServeDetector,
) -> None:
    routine = serve(rises(3, 3), at=ROUTINE_FAR)
    rows = arc(apex_frame=len(routine) + APEX_FRAME)
    observations = routine + waiting(range(len(routine), len(routine) + APEX_FRAME + 1))
    result = stage.detect(ball_clip(observations, rows))
    assert result.is_resolved is True
    assert result.contact_frame == len(routine) + APEX_FRAME
    assert len(result.jumps) == 1
    assert "the server's routine rather than a serve" in notes_of(result)


def test_the_near_serve_check_runs_before_the_ball_is_read(stage: ServeDetector) -> None:
    far = waiting(whole_clip(), track=SERVER)
    rows = arc()
    assert stage.detect(ball_clip(far, rows)).is_resolved is True, "precondition"
    near_server = cut_off(range(LONG_RUN))
    result = stage.detect(
        ball_clip(near_server + far, rows, teams={NEAR_SERVER: NEAR, SERVER: FAR})
    )
    assert is_near_serve(result)
    assert result.contact_frame is None
    assert result.serving_side is NEAR


# Flights


def test_positions_up_to_the_gap_key_apart_are_one_flight() -> None:
    """Two positions only, the second a full drop below the first."""
    later = APEX_FRAME + 4
    rows = {APEX_FRAME: above_head(2 * MIN_BALL_ABOVE_HEAD)}
    rows[later] = rows[APEX_FRAME] + MIN_BALL_DROP
    dataset = ball_clip(waiting(whole_clip()), rows)
    gap = timestamps(dataset)[later] - timestamps(dataset)[APEX_FRAME]
    joined = with_settings(**{CONFIG_KEY_MAX_BALL_GAP: gap}).detect(dataset)
    assert joined.contact_frame == APEX_FRAME
    split = with_settings(**{CONFIG_KEY_MAX_BALL_GAP: math.nextafter(gap, 0.0)}).detect(dataset)
    assert split.is_resolved is False, "two one-position flights: nothing falls"


def test_a_new_flight_starts_its_own_highest_point_even_below_the_last(
    stage: ServeDetector,
) -> None:
    """An earlier flight's apex is not carried into the next, which is lower.

    The server stands under both, so an apex carried over would be accepted
    the moment the second flight's first position sits a drop below it.
    """
    gap_frames = int(2 * MAX_BALL_GAP * FPS)
    early = BALL_WINDOW_FRAMES
    rows = {early: above_head(4 * MIN_BALL_ABOVE_HEAD)}
    start = early + gap_frames
    rows.update(arc(apex_frame=start, up=0))
    assert rows[start] - rows[early] >= MIN_BALL_DROP, "precondition: a drop if joined"
    result = stage.detect(ball_clip(waiting(whole_clip()), rows))
    assert result.contact_frame == start


def test_the_apex_is_the_highest_point_not_the_first_or_the_last(stage: ServeDetector) -> None:
    rows = arc()
    assert min(rows, key=rows.__getitem__) == APEX_FRAME
    assert min(rows) != APEX_FRAME and max(rows) != APEX_FRAME
    assert stage.detect(ball_clip(waiting(whole_clip()), rows)).contact_frame == APEX_FRAME


def test_on_a_tie_the_apex_is_the_later_frame(stage: ServeDetector) -> None:
    rows = arc()
    rows = {**{f if f <= APEX_FRAME else f + 1: y for f, y in rows.items()}, APEX_FRAME + 1: rows[APEX_FRAME]}
    assert rows[APEX_FRAME] == rows[APEX_FRAME + 1]
    result = stage.detect(ball_clip(waiting(whole_clip()), rows))
    assert result.contact_frame == APEX_FRAME + 1


def test_a_fall_of_exactly_the_drop_key_makes_a_candidate(stage: ServeDetector) -> None:
    exact = stage.detect(ball_clip(waiting(whole_clip()), arc(drop=MIN_BALL_DROP)))
    assert exact.contact_frame == APEX_FRAME
    short = stage.detect(
        ball_clip(waiting(whole_clip()), arc(drop=math.nextafter(MIN_BALL_DROP, 0.0)))
    )
    assert short.is_resolved is False


def test_the_drop_key_is_read_from_config() -> None:
    dataset = ball_clip(waiting(whole_clip()), arc(drop=MIN_BALL_DROP))
    assert with_settings().detect(dataset).is_resolved is True
    deeper = with_settings(**{CONFIG_KEY_MIN_BALL_DROP: 2 * MIN_BALL_DROP})
    assert deeper.detect(dataset).is_resolved is False


# The server gate


def test_a_server_seen_exactly_the_window_before_the_apex_counts() -> None:
    seen_at = APEX_FRAME - BALL_WINDOW_FRAMES
    dataset = ball_clip(waiting([seen_at]), arc())
    before = timestamps(dataset)[APEX_FRAME] - timestamps(dataset)[seen_at]
    assert with_settings(**{CONFIG_KEY_BALL_SERVER_WINDOW: before}).detect(dataset).is_resolved
    shorter = with_settings(**{CONFIG_KEY_BALL_SERVER_WINDOW: math.nextafter(before, 0.0)})
    assert shorter.detect(dataset).is_resolved is False


def test_a_server_seen_only_before_the_window_does_not_count(stage: ServeDetector) -> None:
    result = stage.detect(ball_clip(waiting(range(APEX_FRAME - 2 * BALL_WINDOW_FRAMES, APEX_FRAME - BALL_WINDOW_FRAMES - 1)), arc()))
    assert result.is_resolved is False


def test_a_server_seen_only_after_the_apex_does_not_count(stage: ServeDetector) -> None:
    after = stage.detect(ball_clip(waiting(range(APEX_FRAME + 1, APEX_FRAME + 4)), arc()))
    assert after.is_resolved is False
    at = stage.detect(ball_clip(waiting([APEX_FRAME]), arc()))
    assert at.contact_frame == APEX_FRAME, "the apex's own frame is in the window"


def test_a_player_inside_the_court_is_not_a_server(stage: ServeDetector) -> None:
    result = stage.detect(ball_clip(waiting(whole_clip(), at=INSIDE_FAR), arc()))
    assert result.is_resolved is False


def test_a_player_behind_the_receiving_baseline_is_not_a_server(stage: ServeDetector) -> None:
    result = stage.detect(
        ball_clip(waiting(whole_clip(), at=BEHIND_NEAR), arc(), teams={SERVER: NEAR})
    )
    assert result.is_resolved is False


def test_behind_the_serving_baseline_is_asked_of_the_court_model(stage: ServeDetector) -> None:
    longer = CourtModel(half_length=COURT.half_length + 3.0)
    dataset = ball_clip(waiting(whole_clip()), arc())
    assert stage.detect(dataset).is_resolved is True
    assert ServeDetector(StubConfig(SETTINGS), longer).detect(dataset).is_resolved is False


def test_an_observation_in_a_frame_the_dataset_does_not_list_is_not_a_server(
    stage: ServeDetector,
) -> None:
    """He is seen only in the two frames before the apex, and they are not listed."""
    rows = arc()
    hidden = {APEX_FRAME - 2, APEX_FRAME - 1}
    observations = waiting(sorted(hidden))
    assert stage.detect(ball_clip(observations, rows)).is_resolved is True, (
        "precondition: with every frame listed he is the server"
    )
    listed = [f for f in range(max(rows) + 1) if f not in hidden]
    shown = {f: y for f, y in rows.items() if f not in hidden}
    assert stage.detect(ball_clip(observations, shown, frames=listed)).is_resolved is False


def test_a_ball_exactly_the_key_above_the_head_is_above_it(stage: ServeDetector) -> None:
    exact = stage.detect(ball_clip(waiting(whole_clip()), arc(apex=above_head(MIN_BALL_ABOVE_HEAD))))
    assert exact.contact_frame == APEX_FRAME
    lower = math.nextafter(above_head(MIN_BALL_ABOVE_HEAD), math.inf)
    assert stage.detect(ball_clip(waiting(whole_clip()), arc(apex=lower))).is_resolved is False


def test_a_ball_held_at_chest_height_is_not_a_serve(stage: ServeDetector) -> None:
    """Below the box top, by more than the key: only the sign rejects it."""
    rows = arc(apex=BOX_TOP + 3 * MIN_BALL_ABOVE_HEAD * HEIGHT / 2)
    assert stage.detect(ball_clip(waiting(whole_clip()), rows)).is_resolved is False


def test_the_height_key_is_read_from_config() -> None:
    dataset = ball_clip(waiting(whole_clip()), arc(apex=above_head(MIN_BALL_ABOVE_HEAD)))
    assert with_settings().detect(dataset).is_resolved is True
    higher = with_settings(**{CONFIG_KEY_MIN_BALL_ABOVE_HEAD: 2 * MIN_BALL_ABOVE_HEAD})
    assert higher.detect(dataset).is_resolved is False


def test_the_height_above_the_head_is_in_box_heights_not_pixels(stage: ServeDetector) -> None:
    """The same pixels above a small box clear the key, above a large one do not."""
    pixels = 2 * MIN_BALL_ABOVE_HEAD * HEIGHT
    small = HEIGHT / 2
    large = HEIGHT * 4
    small_top = STAND_FOOT - small
    large_foot = STAND_FOOT * 4
    large_top = large_foot - large
    assert pixels / small > MIN_BALL_ABOVE_HEAD > pixels / large
    small_result = stage.detect(
        ball_clip(waiting(whole_clip(), height=small), arc(apex=small_top - pixels))
    )
    large_result = stage.detect(
        ball_clip(
            waiting(whole_clip(), height=large, stand_foot=large_foot),
            arc(apex=large_top - pixels),
        )
    )
    assert small_result.is_resolved is True
    assert large_result.is_resolved is False


# Which candidate, and whose


def test_a_rejected_candidate_restarts_the_highest_point_from_where_the_ball_is(
    stage: ServeDetector,
) -> None:
    """The toss is rejected with no server under it; the ball's next peak, lower, is not.

    Were the first highest point kept, the second peak would never be the
    highest so far, and the second fall would be measured from the first.
    """
    first_peak = above_head(4 * MIN_BALL_ABOVE_HEAD)
    second_peak = first_peak + MIN_BALL_DROP / 2
    first = BALL_WINDOW_FRAMES
    rows = {first - 1: first_peak + 1.0, first: first_peak, first + 1: first_peak + MIN_BALL_DROP}
    # Back up, one frame at a time, to the second peak, then a full fall.
    second = APEX_FRAME
    climb = second - (first + 1)
    for i in range(1, climb + 1):
        rows[first + 1 + i] = first_peak + MIN_BALL_DROP - (MIN_BALL_DROP / 2) * i / climb
    assert rows[second] == second_peak
    rows[second + 1] = second_peak + MIN_BALL_DROP
    # The server arrives after the first peak's window and before the second.
    observations = waiting(range(first + 1, second + 2))
    result = stage.detect(ball_clip(observations, rows))
    assert result.contact_frame == second


def test_the_first_accepted_candidate_is_the_contact(stage: ServeDetector) -> None:
    """The serve comes first; a later high ball over the server is the rally."""
    later = APEX_FRAME + 4 * BALL_WINDOW_FRAMES
    rows = {**arc(), **arc(apex_frame=later)}
    result = stage.detect(ball_clip(waiting(range(later + 4)), rows))
    assert result.contact_frame == APEX_FRAME


def test_the_server_is_the_track_the_ball_is_highest_above(stage: ServeDetector) -> None:
    """Three players behind the baseline; the middle one stands lowest in the frame."""
    lowest = 8
    observations = (
        waiting(whole_clip(), track=3)
        + waiting(whole_clip(), track=lowest, stand_foot=STAND_FOOT + HEIGHT / 2)
        + waiting(whole_clip(), track=9)
    )
    above = 2 * MIN_BALL_ABOVE_HEAD
    result = stage.detect(ball_clip(observations, arc(apex=above_head(above))))
    assert result.server_track == lowest
    assert f"{above + 0.5:.2f} box heights above the head of track {lowest}" in notes_of(result)


# Confidence


def ball_confidence(drop_part: float, above_part: float) -> float:
    rows = arc(
        apex=above_head((1.0 + above_part) * MIN_BALL_ABOVE_HEAD),
        drop=(1.0 + drop_part) * MIN_BALL_DROP,
    )
    return ServeDetector(StubConfig(SETTINGS)).detect(ball_clip(waiting(whole_clip()), rows)).confidence


@pytest.mark.parametrize(("drop_part", "above_part"), ((0.25, 0.5), (0.5, 0.25)))
def test_ball_confidence_is_the_smaller_of_its_two_parts_not_their_average(
    drop_part: float, above_part: float
) -> None:
    assert ball_confidence(drop_part, above_part) == pytest.approx(min(drop_part, above_part))


def test_ball_confidence_is_capped_at_one() -> None:
    assert ball_confidence(3.0, 3.0) == 1.0


def test_a_ball_exactly_at_both_keys_resolves_with_no_confidence() -> None:
    assert ball_confidence(0.0, 0.0) == 0.0


def test_the_drop_is_the_whole_fall_not_the_fall_when_the_key_was_crossed(
    stage: ServeDetector,
) -> None:
    """Measured at the crossing it would sit at the key, and score zero, by construction."""
    rows = arc(drop=1.5 * MIN_BALL_DROP, down=6)
    result = stage.detect(ball_clip(waiting(whole_clip()), rows))
    assert result.confidence == pytest.approx(0.5)
    assert f"falling {1.5 * MIN_BALL_DROP:.0f} px" in notes_of(result)


def test_the_drop_runs_to_the_lowest_point_even_if_the_ball_rises_again(
    stage: ServeDetector,
) -> None:
    rows = arc(drop=1.5 * MIN_BALL_DROP)
    end = max(rows)
    rows[end + 1] = rows[end] - MIN_BALL_DROP / 4
    result = stage.detect(ball_clip(waiting(whole_clip()), rows))
    assert result.confidence == pytest.approx(0.5)


def test_the_drop_stops_at_the_end_of_the_apex_s_flight(stage: ServeDetector) -> None:
    """A later flight lower in the frame is another ball, not more of this fall."""
    rows = arc(drop=1.25 * MIN_BALL_DROP)
    end = max(rows)
    gap_frames = int(2 * MAX_BALL_GAP * FPS)
    rows[end + gap_frames] = rows[end] + 4 * MIN_BALL_DROP
    result = stage.detect(ball_clip(waiting(whole_clip()), rows))
    assert result.contact_frame == APEX_FRAME
    assert result.confidence == pytest.approx(0.25)


def test_the_drop_is_measured_after_the_apex_not_from_where_the_flight_began(
    stage: ServeDetector,
) -> None:
    """A ball tossed from low in the frame has been lower than it falls back to."""
    rows = arc(drop=1.25 * MIN_BALL_DROP)
    first = min(rows)
    rows[first - 1] = rows[first] + 4 * MIN_BALL_DROP
    result = stage.detect(ball_clip(waiting(whole_clip()), rows))
    assert result.contact_frame == APEX_FRAME
    assert result.confidence == pytest.approx(0.25)


def test_apply_serve_writes_a_contact_found_from_the_ball(stage: ServeDetector) -> None:
    dataset = ball_clip(waiting(whole_clip()), arc())
    assert apply_serve(dataset, stage.detect(dataset)).serve_contact == APEX_FRAME


# -- 5. What the stage says it does not do ------------------------------------


def test_detecting_does_not_change_the_dataset(stage: ServeDetector) -> None:
    dataset = clip(serve(rises(3, 3)))
    before = copy.deepcopy(dataset)
    stage.detect(dataset)
    assert dataset == before
    assert dataset.serve_contact is None


def test_apply_serve_writes_the_contact_and_leaves_the_original_alone(
    stage: ServeDetector,
) -> None:
    dataset = clip(serve(rises(3, 3)))
    result = stage.detect(dataset)
    served = apply_serve(dataset, result)
    assert served.serve_contact == result.contact_frame
    assert dataset.serve_contact is None
    assert served.players == dataset.players, "it assigns no team, slot or role"
    assert served.observations is dataset.observations, "it shares records, as documented"


def test_an_unresolved_run_clears_a_contact_left_from_an_earlier_one(
    stage: ServeDetector,
) -> None:
    dataset = clip(serve([]), serve_contact=first_airborne())
    result = stage.detect(dataset)
    assert result.is_resolved is False
    assert apply_serve(dataset, result).serve_contact is None


# -- 6. The reporting ---------------------------------------------------------


def test_confidence_is_how_far_the_highest_rise_cleared_the_threshold(
    stage: ServeDetector,
) -> None:
    """The highest rise, not the first and not the mean: (1.5 - 1) = 0.5."""
    result = stage.detect(clip(serve(rises(1.2, 1.5, 1.2))))
    assert result.confidence == pytest.approx(0.5)


def test_confidence_is_capped_at_one(stage: ServeDetector) -> None:
    assert stage.detect(clip(serve(rises(3, 5)))).confidence == 1.0


def test_a_jump_barely_clearing_the_threshold_still_resolves_with_little_confidence(
    stage: ServeDetector,
) -> None:
    """Confidence reports; it is not a second gate."""
    result = stage.detect(clip(serve(rises(1.04, 1.04))))
    assert result.is_resolved is True
    assert result.confidence == pytest.approx(0.04)


def test_the_note_describes_the_jump(stage: ServeDetector) -> None:
    result = stage.detect(clip(serve(rises(2, 3, 2))))
    contact = result.contact_frame
    (note,) = result.notes
    assert f"track {SERVER}" in note
    assert f"frames {first_airborne()}-{first_airborne() + 2}" in note
    assert f"hand highest at frame {contact}" in note
    assert f"({BEHIND_FAR.x:.1f}, {BEHIND_FAR.y:.1f}) m" in note


def test_the_summary_uses_the_schema_s_camel_case(stage: ServeDetector) -> None:
    result = stage.detect(clip(serve(rises(2, 3))))
    summary = describe(result)
    assert summary == {
        "servingSide": FAR.value,
        "isResolved": True,
        "contactFrame": result.contact_frame,
        "serverTrack": SERVER,
        "jumps": [
            {
                "trackId": SERVER,
                "first": first_airborne(),
                "last": first_airborne() + 1,
                "contact": result.contact_frame,
                "peakRise": pytest.approx(3 * MIN_JUMP),
                "takeOff": {"x": BEHIND_FAR.x, "y": BEHIND_FAR.y},
            }
        ],
        "confidence": result.confidence,
        "notes": list(result.notes),
    }


def test_the_summary_of_an_empty_result_has_no_side() -> None:
    summary = describe(ServeResult(serving_side=None, is_resolved=False, confidence=0.0, notes=()))
    assert summary["servingSide"] is None
    assert summary["jumps"] == []


# -- The CLI ------------------------------------------------------------------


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


def test_the_cli_finds_the_serve_and_writes_it_back(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(clip(serve(rises(2, 3))), tmp_path / "in.json")
    summary_path = tmp_path / "out" / "summary.json"
    written = tmp_path / "out" / "served.json"
    code = main(
        [str(source), "--config", str(config_file), "--output", str(summary_path), "--write", str(written)]
    )
    assert code == EXIT_RESOLVED
    printed = json.loads(capsys.readouterr().out)
    assert printed["isResolved"] is True
    assert printed["serverTrack"] == SERVER
    assert json.loads(summary_path.read_text()) == printed
    assert read_dataset(written).serve_contact == printed["contactFrame"]


def test_the_cli_exits_two_and_clears_the_contact_when_unresolved(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(clip(serve([]), serve_contact=3), tmp_path / "in.json")
    written = tmp_path / "served.json"
    code = main([str(source), "--config", str(config_file), "--write", str(written)])
    assert code == EXIT_UNRESOLVED
    assert json.loads(capsys.readouterr().out)["isResolved"] is False
    assert read_dataset(written).serve_contact is None


def test_the_cli_reads_the_shipped_config_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """A full box-height jump clears any threshold that is a jump at all.

    It takes off a hair behind the line, which any take-off limit admits.
    """
    just_behind = Point(x=COURT.width / 2, y=COURT.length + 0.01)
    source = write_dataset(clip(serve([1.0, 1.0], at=just_behind)), tmp_path / "in.json")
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
    partial = {k: v for k, v in SETTINGS.items() if k != CONFIG_KEY_STANDING_WINDOW}
    config = write_config(tmp_path / "partial.yaml", partial)
    source = write_dataset(clip(serve(rises(2, 3))), tmp_path / "in.json")
    assert main([str(source), "--config", str(config)]) == EXIT_FAILED
    assert CONFIG_KEY_STANDING_WINDOW in capsys.readouterr().err


def test_the_cli_fails_on_a_dataset_with_no_analysed_team(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(clip(serve(rises(2, 3)), analysed=None), tmp_path / "in.json")
    assert main([str(source), "--config", str(config_file)]) == EXIT_FAILED
    assert "no team marked as analysed" in capsys.readouterr().err


def test_the_cli_writes_nothing_when_it_fails(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(clip(serve(rises(2, 3)), analysed=None), tmp_path / "in.json")
    written = tmp_path / "served.json"
    main([str(source), "--config", str(config_file), "--write", str(written)])
    assert not written.exists()


def test_the_cli_writes_a_current_version_file_from_a_previous_version_one(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    """A 0.2.0 input written back carries serveContact, so it must say 0.3.0."""
    payload = clip(serve(rises(2, 3))).to_dict()
    payload["schemaVersion"] = "0.2.0"
    del payload["serveContact"]
    source = tmp_path / "old.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    written = tmp_path / "served.json"
    assert main([str(source), "--config", str(config_file), "--write", str(written)]) == EXIT_RESOLVED
    raw = json.loads(written.read_text(encoding="utf-8"))
    assert raw["schemaVersion"] == SCHEMA_VERSION
    assert raw["serveContact"] is not None


def test_the_cli_exits_two_when_the_analysed_team_serves(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    source = write_dataset(
        clip(cut_off(range(LONG_RUN)), teams={NEAR_SERVER: NEAR}, serve_contact=3),
        tmp_path / "in.json",
    )
    written = tmp_path / "served.json"
    code = main([str(source), "--config", str(config_file), "--write", str(written)])
    assert code == EXIT_UNRESOLVED
    printed = json.loads(capsys.readouterr().out)
    assert printed["servingSide"] == NEAR.value
    assert "the analysed team serves" in " ".join(printed["notes"])
    assert read_dataset(written).serve_contact is None
