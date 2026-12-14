"""
Tests for FR-29, serve contact from the server's jump.

The stage reads a dataset whose tracks carry FR-8's team and finds the frame in
which the serving side's server strikes the ball. Every dataset here is built by
hand: no video, no model, no config file and no other stage (NFR-R8).

Geometry is stated in the stage's own unit. A box is ``HEIGHT`` pixels tall, a
standing player's foot edge is at ``STAND_FOOT``, and an observation that
"rises ``r``" has its foot edge ``r * HEIGHT`` pixels higher in the frame. Every
rise is a multiple of ``MIN_JUMP``, the stub config's threshold, so no number
from the shipped config is restated.

Court positions are *markers*: the stage reads them only to ask ``CourtModel``
whether a take-off lies behind a baseline, so each is placed relative to the
model's own ``length`` and ``net_y`` rather than typed as a number of metres.
"""

from __future__ import annotations

import copy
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
    CONFIG_KEY_MAX_JUMP_GAP,
    CONFIG_KEY_MAX_TAKE_OFF,
    CONFIG_KEY_MIN_JUMP,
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

SETTINGS = {
    CONFIG_KEY_MIN_JUMP: MIN_JUMP,
    CONFIG_KEY_STANDING_WINDOW: STANDING_WINDOW,
    CONFIG_KEY_MAX_TAKE_OFF: MAX_TAKE_OFF,
    CONFIG_KEY_MAX_JUMP_GAP: MAX_JUMP_GAP,
}
KEYS = tuple(SETTINGS)

HEIGHT = 200.0
STAND_FOOT = 400.0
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
            resolution=Size(width=1280, height=720),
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
