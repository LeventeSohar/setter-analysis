"""
Tests for FR-8, team separation.

The stage says which team's jersey each of FR-5's tracks wears, and which of the
analysed team's tracks are the libero. Every test builds its tracks by hand
through the stage's ``TrackLike`` Protocol: no video, no model, no tracker stage
and no config file (NFR-R8). The stage reads no pixels and has no seam, so
nothing here needs OpenCV.

Colours are stated in units of ``RADIUS``, the stub config's
``teams.max_colour_distance``, so every geometric claim reads as a multiple of
the stage's one reach. ``RADIUS`` is a test value, not the shipped 25: a round
number makes "exactly at the reach" exact in floating point.

The two teams sit ``4 * RADIUS`` apart along the first colour axis unless a
test is about separation, so their reaches never overlap and the line between
them is the first axis. Off-line colours move along the second axis.

Positions are derived from ``CourtModel``: the near team stands at half the net
distance, the far team as far beyond the net. A lineup track is seen ``LONG``
times, so a handful of extra observations on either side never moves a pooled
team colour unless a test intends it to.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import pytest

from src.courtmodel.model import CourtModel
from src.dataset.schema import CourtSide, Point
from src.teams.cli import (
    EXIT_FAILED,
    EXIT_SEPARATED,
    EXIT_UNRESOLVED,
    FileObservation,
    FileTrack,
    TracksFileError,
    describe,
    main,
    read_tracks,
)
from src.teams.separator import (
    CONFIG_KEY_MAX_COLOUR,
    CONFIG_KEY_MIN_OBSERVATIONS,
    Reason,
    TeamError,
    TeamResult,
    TeamSeparator,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# A test radius, not the shipped value: round so boundary cases are exact.
RADIUS = 10.0
# A test minimum track length, small so short and long tracks are cheap to build.
MIN_OBS = 3
# How often a lineup track is seen: enough that the pooled team colours hold
# against every extra track a single test adds.
LONG = 10 * MIN_OBS

SETTINGS = {
    CONFIG_KEY_MAX_COLOUR: RADIUS,
    CONFIG_KEY_MIN_OBSERVATIONS: MIN_OBS,
}

COURT = CourtModel()
NEAR_Y = COURT.net_y / 2.0
FAR_Y = COURT.net_y * 1.5
MID_X = COURT.width / 2.0

NEAR_JERSEY = (0.0, 0.0)
FAR_JERSEY = (4.0 * RADIUS, 0.0)
# Off the line between the teams by three reaches, and out of reach of both.
LIBERO_JERSEY = (2.0 * RADIUS, 3.0 * RADIUS)
# On the line between the teams, out of reach of both: a crop through two bodies.
BLEND_COLOUR = (2.0 * RADIUS, 0.5 * RADIUS)

NEAR_IDS = tuple(range(1, 7))
FAR_IDS = tuple(range(11, 17))


class StubConfig:
    """A config object with no loader behind it and no defaults."""

    def __init__(self, values: dict[str, object]) -> None:
        self._values = dict(values)

    def get(self, key: str) -> object:
        if key not in self._values:
            raise KeyError(f"{key} is not set")
        return self._values[key]


@dataclass(frozen=True)
class Obs:
    """An ``ObservationLike`` built by hand."""

    frame_index: int
    court_position: Point
    appearance: tuple


@dataclass(frozen=True)
class Trk:
    """A ``TrackLike`` built by hand."""

    track_id: int
    observations: tuple


def track(
    track_id: int, colour: Sequence[float], y: float, n: int = MIN_OBS, x: float = MID_X
) -> Trk:
    """A track seen ``n`` times at one colour and one court position."""
    return Trk(
        track_id,
        tuple(Obs(f, Point(x=x, y=y), tuple(colour)) for f in range(n)),
    )


def readings(track_id: int, items: Sequence[tuple[Sequence[float], float]]) -> Trk:
    """A track from explicit (colour, court y) readings, one per frame."""
    return Trk(
        track_id,
        tuple(
            Obs(f, Point(x=MID_X, y=y), tuple(colour)) for f, (colour, y) in enumerate(items)
        ),
    )


def lineup(near: Sequence[float] = NEAR_JERSEY, far: Sequence[float] = FAR_JERSEY) -> list[Trk]:
    """Six near-side tracks in one jersey and six far-side tracks in the other."""
    return [track(i, near, NEAR_Y, LONG) for i in NEAR_IDS] + [
        track(i, far, FAR_Y, LONG) for i in FAR_IDS
    ]


@pytest.fixture(name="stage")
def stage_fixture() -> TeamSeparator:
    return TeamSeparator(StubConfig(SETTINGS))


def verdict(result: TeamResult, track_id: int):
    found = result.track(track_id)
    assert found is not None, f"no verdict for track {track_id}"
    return found


def note_containing(result: TeamResult, text: str) -> str:
    matches = [note for note in result.notes if text in note]
    assert matches, f"no note contains {text!r}: {result.notes}"
    return matches[0]


# --- Construction validates every threshold ------------------------------------


@pytest.mark.parametrize("key", (CONFIG_KEY_MAX_COLOUR, CONFIG_KEY_MIN_OBSERVATIONS))
def test_an_unset_threshold_fails_at_construction_and_names_the_key(key: str) -> None:
    partial = {k: v for k, v in SETTINGS.items() if k != key}
    with pytest.raises(TeamError, match=rf"{key} is not available"):
        TeamSeparator(StubConfig(partial))


@pytest.mark.parametrize("value", ("25", None, True, [25.0]))
def test_a_colour_reach_that_is_not_a_number_is_refused(value: object) -> None:
    """``True`` included: it is an int in Python and would read as a reach of 1."""
    with pytest.raises(TeamError, match=rf"{CONFIG_KEY_MAX_COLOUR} must be a number"):
        TeamSeparator(StubConfig({**SETTINGS, CONFIG_KEY_MAX_COLOUR: value}))


@pytest.mark.parametrize("value", (0, 0.0, -RADIUS, math.inf, math.nan))
def test_a_colour_reach_that_is_not_a_finite_positive_number_is_refused(value: float) -> None:
    with pytest.raises(TeamError, match=rf"{CONFIG_KEY_MAX_COLOUR} must be a positive number"):
        TeamSeparator(StubConfig({**SETTINGS, CONFIG_KEY_MAX_COLOUR: value}))


@pytest.mark.parametrize("value", (float(MIN_OBS), "3", None, True))
def test_a_minimum_track_length_that_is_not_a_whole_number_is_refused(value: object) -> None:
    """A float is refused even when whole: a count from YAML arrives as an int."""
    with pytest.raises(TeamError, match=rf"{CONFIG_KEY_MIN_OBSERVATIONS} must be a whole number"):
        TeamSeparator(StubConfig({**SETTINGS, CONFIG_KEY_MIN_OBSERVATIONS: value}))


@pytest.mark.parametrize("value", (0, -MIN_OBS))
def test_a_minimum_track_length_below_one_is_refused(value: int) -> None:
    with pytest.raises(TeamError, match=rf"{CONFIG_KEY_MIN_OBSERVATIONS} must be at least 1"):
        TeamSeparator(StubConfig({**SETTINGS, CONFIG_KEY_MIN_OBSERVATIONS: value}))


def test_the_thresholds_are_read_at_construction_and_not_again() -> None:
    """The runner builds every stage first; a key read later would fail mid-clip."""

    class OneShotConfig(StubConfig):
        def __init__(self, values: dict[str, object]) -> None:
            super().__init__(values)
            self.closed = False

        def get(self, key: str) -> object:
            if self.closed:
                raise AssertionError(f"{key} read after construction")
            return super().get(key)

    config = OneShotConfig({**SETTINGS, CONFIG_KEY_MAX_COLOUR: int(RADIUS)})
    stage = TeamSeparator(config)
    config.closed = True
    stage.separate(lineup())
    assert stage.max_colour_distance == RADIUS
    assert isinstance(stage.max_colour_distance, float)
    assert stage.min_track_observations == MIN_OBS


# --- Wiring faults raise -------------------------------------------------------


def test_a_track_id_given_twice_is_a_wiring_fault(stage: TeamSeparator) -> None:
    with pytest.raises(TeamError, match="track 1 appears twice"):
        stage.separate(lineup() + [track(1, NEAR_JERSEY, NEAR_Y)])


def test_a_track_with_no_observations_is_a_wiring_fault(stage: TeamSeparator) -> None:
    with pytest.raises(TeamError, match="track 7 has no observations"):
        stage.separate(lineup() + [Trk(7, ())])


def test_an_observation_with_no_colour_is_a_wiring_fault(stage: TeamSeparator) -> None:
    with pytest.raises(TeamError, match="track 7 has no colour in frame 0"):
        stage.separate(lineup() + [track(7, (), NEAR_Y)])


@pytest.mark.parametrize("bad", (math.nan, math.inf, True, "red", None))
def test_a_colour_component_that_is_not_a_finite_number_is_a_wiring_fault(
    stage: TeamSeparator, bad: object
) -> None:
    with pytest.raises(TeamError, match="track 7 has colour .* every component must be a finite number"):
        stage.separate(lineup() + [track(7, (0.0, bad), NEAR_Y)])


def test_colours_of_different_lengths_within_a_track_cannot_be_compared(
    stage: TeamSeparator,
) -> None:
    odd = readings(7, [(NEAR_JERSEY, NEAR_Y), ((0.0, 0.0, 0.0), NEAR_Y), (NEAR_JERSEY, NEAR_Y)])
    with pytest.raises(TeamError, match="track 7 has a colour of 3 components in frame 1 where the first colour in the input had 2"):
        stage.separate([odd])


def test_colours_of_different_lengths_across_tracks_cannot_be_compared(
    stage: TeamSeparator,
) -> None:
    """The reference is the first colour in the whole input, and the message says so."""
    with pytest.raises(
        TeamError,
        match="track 7 has a colour of 3 components in frame 0 where the first colour in the input had 2",
    ):
        stage.separate(lineup() + [track(7, (0.0, 0.0, 0.0), NEAR_Y)])


def test_a_too_short_track_is_still_checked_for_malformed_colour(stage: TeamSeparator) -> None:
    """Shortness is a verdict about footage; a NaN colour is a fault in the wiring."""
    with pytest.raises(TeamError, match="finite number"):
        stage.separate(lineup() + [track(7, (math.nan, 0.0), NEAR_Y, n=1)])


# --- Footage that yields nothing reports ---------------------------------------


def test_no_tracks_reports_rather_than_raises(stage: TeamSeparator) -> None:
    result = stage.separate([])
    assert not result.is_resolved
    assert result.analysed_side is None
    assert result.tracks == ()
    assert result.confidence == 0.0
    note_containing(result, "no tracks were given")


def test_no_far_side_track_leaves_the_teams_unresolved_and_names_the_far_half(
    stage: TeamSeparator,
) -> None:
    near_only = lineup()[: len(NEAR_IDS)]
    result = stage.separate(near_only)
    assert not result.is_resolved
    assert result.analysed_side is None
    assert result.near_colour == NEAR_JERSEY
    assert result.far_colour is None
    note = note_containing(result, "in the far half")
    assert f"{len(near_only)} of {len(near_only)} tracks were long enough" in note


def test_no_near_side_track_names_the_near_half(stage: TeamSeparator) -> None:
    far_only = lineup()[len(NEAR_IDS):]
    result = stage.separate(far_only)
    assert result.near_colour is None
    assert result.far_colour == FAR_JERSEY
    note_containing(result, "in the near half")


def test_a_far_team_seen_only_briefly_is_reported_with_the_minimum_length(
    stage: TeamSeparator,
) -> None:
    tracks = lineup()[: len(NEAR_IDS)] + [
        track(i, FAR_JERSEY, FAR_Y, n=MIN_OBS - 1) for i in FAR_IDS
    ]
    result = stage.separate(tracks)
    assert not result.is_resolved
    note = note_containing(result, f"no track of {MIN_OBS} or more observations")
    assert f"{len(NEAR_IDS)} of {len(tracks)} tracks were long enough" in note


def test_an_unresolved_run_gives_nobody_a_team_and_says_why_per_track(
    stage: TeamSeparator,
) -> None:
    tracks = lineup()[: len(NEAR_IDS)] + [track(99, NEAR_JERSEY, NEAR_Y, n=MIN_OBS - 1)]
    result = stage.separate(tracks)
    assert all(v.team is None and not v.is_libero for v in result.tracks)
    assert {v.reason for v in result.tracks if v.track_id in NEAR_IDS} == {Reason.NO_TEAM_COLOURS}
    assert verdict(result, 99).reason is Reason.TOO_SHORT
    assert (result.separation, result.coverage, result.libero_clarity) == (0.0, 0.0, None)


# --- The ordinary case ---------------------------------------------------------


def test_one_track_on_each_side_is_each_given_its_own_team(stage: TeamSeparator) -> None:
    result = stage.separate([track(1, NEAR_JERSEY, NEAR_Y), track(2, FAR_JERSEY, FAR_Y)])
    assert result.is_resolved
    assert verdict(result, 1).team is CourtSide.NEAR
    assert verdict(result, 2).team is CourtSide.FAR
    assert {v.reason for v in result.tracks} == {Reason.TEAM_COLOUR}


def test_a_full_lineup_splits_six_and_six(stage: TeamSeparator) -> None:
    result = stage.separate(lineup())
    assert result.team_tracks(CourtSide.NEAR) == NEAR_IDS
    assert result.team_tracks(CourtSide.FAR) == FAR_IDS
    assert result.libero_tracks() == ()
    assert result.side_conflicts() == ()


def test_each_verdict_reports_its_count_colour_and_side(stage: TeamSeparator) -> None:
    result = stage.separate(lineup())
    near = verdict(result, NEAR_IDS[0])
    assert (near.observation_count, near.colour, near.side) == (LONG, NEAR_JERSEY, CourtSide.NEAR)
    far = verdict(result, FAR_IDS[0])
    assert (far.colour, far.side) == (FAR_JERSEY, CourtSide.FAR)


def test_verdicts_come_back_in_track_id_order_whatever_the_input_order(
    stage: TeamSeparator,
) -> None:
    tracks = list(reversed(lineup())) + [track(50, NEAR_JERSEY, NEAR_Y, n=1)]
    result = stage.separate(tracks)
    ids = [v.track_id for v in result.tracks]
    assert ids == sorted(ids)


def test_every_track_given_gets_exactly_one_verdict(stage: TeamSeparator) -> None:
    """Including the short ones: a track dropped from the result is a track lost."""
    tracks = lineup() + [track(50, NEAR_JERSEY, NEAR_Y, n=1), track(51, BLEND_COLOUR, NEAR_Y)]
    result = stage.separate(tracks)
    assert sorted(v.track_id for v in result.tracks) == sorted(t.track_id for t in tracks)


# --- A track's colour is the per-axis median of its readings -------------------


def test_a_tracks_colour_is_the_per_axis_median_not_any_single_reading(
    stage: TeamSeparator,
) -> None:
    unit = RADIUS / 10.0
    odd = readings(7, [((0.0, 2 * unit), NEAR_Y), ((unit, 0.0), NEAR_Y), ((2 * unit, unit), NEAR_Y)])
    result = stage.separate(lineup() + [odd])
    assert verdict(result, 7).colour == (unit, unit)


def test_readings_through_an_opposing_body_do_not_move_a_tracks_colour(
    stage: TeamSeparator,
) -> None:
    """A minority of crops through a far player leaves the jersey; a mean would not."""
    clean, through = 5, 4
    mixed = readings(7, [(NEAR_JERSEY, NEAR_Y)] * clean + [(FAR_JERSEY, NEAR_Y)] * through)
    result = stage.separate(lineup() + [mixed])
    assert verdict(result, 7).colour == NEAR_JERSEY
    assert verdict(result, 7).team is CourtSide.NEAR


# --- Team colours are anchored by court position and pooled by observation -----


@pytest.mark.parametrize("near, far", ((NEAR_JERSEY, FAR_JERSEY), (FAR_JERSEY, NEAR_JERSEY)))
def test_the_near_colour_is_whatever_the_near_side_wears(
    stage: TeamSeparator, near: tuple, far: tuple
) -> None:
    """Nothing about the jersey is configured: swap the kits and the teams follow."""
    result = stage.separate(lineup(near, far))
    assert result.near_colour == near
    assert result.far_colour == far
    assert result.team_tracks(CourtSide.NEAR) == NEAR_IDS
    assert result.analysed_side is CourtSide.NEAR


def test_a_player_seen_all_rally_outvotes_ball_retrievers_seen_briefly(
    stage: TeamSeparator,
) -> None:
    """Pooled by observation: by track, three retrievers would outvote one player."""
    retriever = (0.0, 5.0 * RADIUS)
    tracks = [
        track(1, NEAR_JERSEY, NEAR_Y, n=4 * MIN_OBS),
        track(2, retriever, NEAR_Y),
        track(3, retriever, NEAR_Y),
        track(4, retriever, NEAR_Y),
        track(11, FAR_JERSEY, FAR_Y),
    ]
    result = stage.separate(tracks)
    assert result.near_colour == NEAR_JERSEY
    assert verdict(result, 1).team is CourtSide.NEAR


def test_too_short_tracks_do_not_vote_on_the_team_colour(stage: TeamSeparator) -> None:
    stranger = (0.0, 5.0 * RADIUS)
    many_short = [track(20 + i, stranger, NEAR_Y, n=MIN_OBS - 1) for i in range(5)]
    tracks = [track(1, NEAR_JERSEY, NEAR_Y), track(11, FAR_JERSEY, FAR_Y)] + many_short
    result = stage.separate(tracks)
    assert result.near_colour == NEAR_JERSEY


# --- The reach of a team -------------------------------------------------------


def test_a_colour_exactly_one_reach_from_a_team_wears_it(stage: TeamSeparator) -> None:
    result = stage.separate(lineup() + [track(7, (RADIUS, 0.0), NEAR_Y)])
    assert verdict(result, 7).team is CourtSide.NEAR


def test_a_colour_just_beyond_the_reach_wears_no_team(stage: TeamSeparator) -> None:
    beyond = math.nextafter(RADIUS, math.inf)
    result = stage.separate(lineup() + [track(7, (beyond, 0.0), NEAR_Y)])
    assert verdict(result, 7).team is None


def test_when_the_reaches_overlap_a_colour_goes_to_the_nearer_team(stage: TeamSeparator) -> None:
    close_far = (1.5 * RADIUS, 0.0)
    nearer_near = (0.6 * RADIUS, 0.0)
    result = stage.separate(lineup(far=close_far) + [track(7, nearer_near, NEAR_Y)])
    assert verdict(result, 7).team is CourtSide.NEAR
    note_containing(result, "in reach of both and goes to the nearer")


def test_a_colour_equidistant_from_both_teams_is_given_neither(stage: TeamSeparator) -> None:
    close_far = (1.5 * RADIUS, 0.0)
    halfway = (0.75 * RADIUS, 0.0)
    result = stage.separate(lineup(far=close_far) + [track(7, halfway, NEAR_Y)])
    assert verdict(result, 7).team is None
    assert verdict(result, 7).reason is Reason.BLEND


# --- Blends ---------------------------------------------------------------------


def test_a_colour_on_the_line_between_the_teams_is_a_blend(stage: TeamSeparator) -> None:
    result = stage.separate(lineup() + [track(7, BLEND_COLOUR, NEAR_Y)])
    v = verdict(result, 7)
    assert (v.team, v.is_libero, v.reason) == (None, False, Reason.BLEND)


def test_a_colour_exactly_one_reach_off_the_line_is_still_a_blend(stage: TeamSeparator) -> None:
    result = stage.separate(lineup() + [track(7, (2 * RADIUS, RADIUS), FAR_Y)])
    assert verdict(result, 7).reason is Reason.BLEND


def test_a_colour_just_beyond_one_reach_off_the_line_is_not_a_blend(stage: TeamSeparator) -> None:
    off = math.nextafter(RADIUS, math.inf)
    result = stage.separate(lineup() + [track(7, (2 * RADIUS, off), FAR_Y)])
    assert verdict(result, 7).reason is Reason.NO_TEAM_COLOUR


def test_the_blend_line_ends_at_the_team_colours(stage: TeamSeparator) -> None:
    """On the line's extension past a team, two reaches beyond it, is not a blend:
    it is that team's jersey, more saturated (decided 2026-12-14)."""
    past_far = (FAR_JERSEY[0] + 2 * RADIUS, 0.0)
    result = stage.separate(lineup() + [track(7, past_far, FAR_Y)])
    v = verdict(result, 7)
    assert v.reason is not Reason.BLEND
    assert (v.team, v.is_libero, v.reason) == (CourtSide.FAR, False, Reason.PAST_TEAM_COLOUR)
    assert not any("blend" in note for note in result.notes)


# --- Past a team's colour, away from the other ----------------------------------
#
# The teams lie on the first axis, NEAR_JERSEY at 0 and FAR_JERSEY at 4 reaches,
# so "past the near end" is a negative first component, "past the far end" one
# beyond FAR_JERSEY's, and the distance off the line is the second component.

# Two reaches past each team, on the line: out of reach of both team colours.
PAST_NEAR = (NEAR_JERSEY[0] - 2 * RADIUS, 0.0)
PAST_FAR = (FAR_JERSEY[0] + 2 * RADIUS, 0.0)


def _off_line(colour: tuple, off: float) -> tuple:
    return (colour[0], off)


@pytest.mark.parametrize(
    "colour, y, side",
    (
        (PAST_NEAR, NEAR_Y, CourtSide.NEAR),
        (_off_line(PAST_NEAR, 0.5 * RADIUS), NEAR_Y, CourtSide.NEAR),
        (PAST_FAR, FAR_Y, CourtSide.FAR),
        (_off_line(PAST_FAR, -0.5 * RADIUS), FAR_Y, CourtSide.FAR),
    ),
    ids=("past-near-on-line", "past-near-off-line", "past-far-on-line", "past-far-off-line"),
)
def test_a_colour_past_a_team_away_from_the_other_wears_that_team(
    stage: TeamSeparator, colour: tuple, y: float, side: CourtSide
) -> None:
    assert min(math.dist(colour, NEAR_JERSEY), math.dist(colour, FAR_JERSEY)) > RADIUS
    result = stage.separate(lineup() + [track(7, colour, y)])
    v = verdict(result, 7)
    assert (v.team, v.is_libero, v.reason) == (side, False, Reason.PAST_TEAM_COLOUR)
    assert 7 in result.team_tracks(side)


def test_the_team_a_past_colour_gets_is_the_end_it_lies_past_not_the_side_it_stands_on(
    stage: TeamSeparator,
) -> None:
    """Both directions in one run, so a rule that hands every past colour to one
    team, or to the side's team, cannot pass."""
    result = stage.separate(lineup() + [track(7, PAST_NEAR, NEAR_Y), track(17, PAST_FAR, FAR_Y)])
    assert verdict(result, 7).team is CourtSide.NEAR
    assert verdict(result, 17).team is CourtSide.FAR


@pytest.mark.parametrize(
    "colour, y, side",
    ((PAST_NEAR, NEAR_Y, CourtSide.NEAR), (PAST_FAR, FAR_Y, CourtSide.FAR)),
    ids=("near", "far"),
)
def test_a_colour_exactly_one_reach_off_the_line_past_a_team_still_wears_it(
    stage: TeamSeparator, colour: tuple, y: float, side: CourtSide
) -> None:
    result = stage.separate(lineup() + [track(7, _off_line(colour, RADIUS), y)])
    v = verdict(result, 7)
    assert (v.team, v.reason) == (side, Reason.PAST_TEAM_COLOUR)


def test_a_far_side_colour_past_a_team_but_beyond_one_reach_off_the_line_fits_no_team(
    stage: TeamSeparator,
) -> None:
    off = math.nextafter(RADIUS, math.inf)
    result = stage.separate(lineup() + [track(17, _off_line(PAST_FAR, off), FAR_Y)])
    v = verdict(result, 17)
    assert (v.team, v.is_libero, v.reason) == (None, False, Reason.NO_TEAM_COLOUR)


def test_a_near_side_colour_past_a_team_but_off_the_line_is_still_a_libero_candidate(
    stage: TeamSeparator,
) -> None:
    off = math.nextafter(RADIUS, math.inf)
    colour = _off_line(PAST_NEAR, off)
    result = stage.separate(lineup() + [track(7, colour, NEAR_Y)])
    v = verdict(result, 7)
    assert (v.team, v.is_libero, v.reason) == (CourtSide.NEAR, True, Reason.LIBERO_COLOUR)
    assert result.libero_colour == colour


@pytest.mark.parametrize(
    "colour, y, side",
    (
        ((NEAR_JERSEY[0] - 0.5 * RADIUS, 0.5 * RADIUS), NEAR_Y, CourtSide.NEAR),
        ((FAR_JERSEY[0] + 0.5 * RADIUS, -0.5 * RADIUS), FAR_Y, CourtSide.FAR),
    ),
    ids=("near", "far"),
)
def test_a_colour_past_a_team_but_within_its_reach_keeps_the_ordinary_team_colour(
    stage: TeamSeparator, colour: tuple, y: float, side: CourtSide
) -> None:
    team_colour = NEAR_JERSEY if side is CourtSide.NEAR else FAR_JERSEY
    assert math.dist(colour, team_colour) <= RADIUS
    result = stage.separate(lineup() + [track(7, colour, y)])
    v = verdict(result, 7)
    assert (v.team, v.reason) == (side, Reason.TEAM_COLOUR)
    assert not any("past their team's" in note for note in result.notes)


def test_a_colour_between_the_teams_off_the_line_is_not_taken_as_past_either_team(
    stage: TeamSeparator,
) -> None:
    """Projects inside the segment and lies within a reach of the infinite line
    at its end: the old rules decide, so it is a blend, not a team."""
    near_end_blend = (NEAR_JERSEY[0] + 1.5 * RADIUS, 0.5 * RADIUS)
    result = stage.separate(lineup() + [track(7, near_end_blend, NEAR_Y)])
    v = verdict(result, 7)
    assert (v.team, v.reason) == (None, Reason.BLEND)


@pytest.mark.parametrize(
    "colour, y", ((PAST_NEAR, FAR_Y), (PAST_FAR, NEAR_Y)), ids=("near-past-far-side", "far-past-near-side")
)
def test_a_colour_past_a_team_on_the_other_teams_side_is_a_side_conflict(
    stage: TeamSeparator, colour: tuple, y: float
) -> None:
    result = stage.separate(lineup() + [track(7, colour, y)])
    v = verdict(result, 7)
    assert (v.team, v.is_libero, v.reason) == (None, False, Reason.SIDE_CONFLICT)
    assert result.side_conflicts() == (7,)
    note_containing(result, "tracks [7] wear one team's colour")
    assert not any("past their team's" in note for note in result.notes)


def test_a_colour_past_the_near_team_is_never_the_libero(stage: TeamSeparator) -> None:
    """The only near-side track out of reach of the near colour: under the old
    rules it would have been named the libero."""
    result = stage.separate(lineup() + [track(7, PAST_NEAR, NEAR_Y)])
    assert result.libero_tracks() == ()
    assert result.libero_colour is None
    assert result.libero_clarity is None
    note_containing(result, "no libero found: no near-side track wears a colour off the line")


def test_a_colour_past_the_near_team_does_not_disturb_the_real_libero(stage: TeamSeparator) -> None:
    result = stage.separate(
        lineup() + [track(7, LIBERO_JERSEY, NEAR_Y), track(8, PAST_NEAR, NEAR_Y)]
    )
    assert result.libero_tracks() == (7,)
    assert result.libero_colour == LIBERO_JERSEY
    assert verdict(result, 8).reason is Reason.PAST_TEAM_COLOUR


def test_a_colour_past_the_near_team_counts_toward_near_side_coverage(
    stage: TeamSeparator,
) -> None:
    result = stage.separate(lineup() + [track(7, PAST_NEAR, NEAR_Y, n=LONG)])
    assert result.coverage == 1.0
    assert result.confidence == 1.0


def test_a_past_colour_is_counted_in_its_teams_track_count(stage: TeamSeparator) -> None:
    tracks = lineup() + [track(7, PAST_NEAR, NEAR_Y), track(17, PAST_FAR, FAR_Y)]
    result = stage.separate(tracks)
    note_containing(
        result,
        f"{len(NEAR_IDS) + 1} near tracks and {len(FAR_IDS) + 1} far tracks by colour, "
        f"of {len(tracks)}",
    )


def test_a_note_names_every_track_past_its_teams_colour(stage: TeamSeparator) -> None:
    result = stage.separate(
        lineup()
        + [
            track(7, PAST_NEAR, NEAR_Y),
            track(17, PAST_FAR, FAR_Y),
            track(8, BLEND_COLOUR, NEAR_Y),
            track(9, NEAR_JERSEY, NEAR_Y),
        ]
    )
    note = note_containing(result, "past their team's")
    assert note.startswith("tracks [7, 17] wear a colour past their team's")


def test_no_past_colour_note_when_no_track_lies_past_a_team(stage: TeamSeparator) -> None:
    result = stage.separate(
        lineup() + [track(7, BLEND_COLOUR, NEAR_Y), track(8, LIBERO_JERSEY, NEAR_Y)]
    )
    assert not any("past their team's" in note for note in result.notes)
    assert Reason.PAST_TEAM_COLOUR not in {v.reason for v in result.tracks}


def test_a_near_side_blend_is_never_named_the_libero(stage: TeamSeparator) -> None:
    """A clip with no libero reports none rather than a contaminated fragment."""
    result = stage.separate(lineup() + [track(7, BLEND_COLOUR, NEAR_Y)])
    assert result.libero_tracks() == ()
    assert result.libero_colour is None
    assert result.libero_clarity is None
    note_containing(result, "no libero found")


# --- The libero ------------------------------------------------------------------


def test_a_near_side_track_off_the_line_is_the_libero_on_the_near_team(
    stage: TeamSeparator,
) -> None:
    result = stage.separate(lineup() + [track(7, LIBERO_JERSEY, NEAR_Y)])
    v = verdict(result, 7)
    assert (v.team, v.is_libero, v.reason) == (CourtSide.NEAR, True, Reason.LIBERO_COLOUR)
    assert result.libero_colour == LIBERO_JERSEY
    assert result.libero_tracks() == (7,)
    assert 7 in result.team_tracks(CourtSide.NEAR)


def test_every_fragment_of_the_libero_is_marked(stage: TeamSeparator) -> None:
    unit = RADIUS / 10.0
    a = (LIBERO_JERSEY[0] - unit, LIBERO_JERSEY[1])
    b = (LIBERO_JERSEY[0] + unit, LIBERO_JERSEY[1])
    result = stage.separate(lineup() + [track(7, a, NEAR_Y), track(8, b, NEAR_Y)])
    assert result.libero_tracks() == (7, 8)


def test_the_libero_colour_is_pooled_over_the_libero_observations(stage: TeamSeparator) -> None:
    unit = RADIUS / 10.0
    long_one = track(7, LIBERO_JERSEY, NEAR_Y, n=3 * MIN_OBS)
    short_one = track(8, (LIBERO_JERSEY[0] + 5 * unit, LIBERO_JERSEY[1]), NEAR_Y)
    result = stage.separate(lineup() + [long_one, short_one])
    assert result.libero_colour == LIBERO_JERSEY


def test_a_near_side_stranger_far_from_the_libero_colour_is_not_the_libero(
    stage: TeamSeparator,
) -> None:
    official = (2.0 * RADIUS, -3.0 * RADIUS)
    result = stage.separate(
        lineup()
        + [track(7, LIBERO_JERSEY, NEAR_Y, n=4 * MIN_OBS), track(8, official, NEAR_Y)]
    )
    assert result.libero_tracks() == (7,)
    v = verdict(result, 8)
    assert (v.team, v.reason) == (None, Reason.NO_TEAM_COLOUR)


def test_the_far_teams_libero_is_not_identified(stage: TeamSeparator) -> None:
    """Only the near team is analysed; an off-line colour on the far side is nobody's."""
    result = stage.separate(lineup() + [track(17, LIBERO_JERSEY, FAR_Y)])
    v = verdict(result, 17)
    assert (v.team, v.is_libero, v.reason) == (None, False, Reason.NO_TEAM_COLOUR)
    assert result.libero_colour is None


# --- A team colour on the other side is refused ---------------------------------


@pytest.mark.parametrize(
    "colour, y", ((NEAR_JERSEY, FAR_Y), (FAR_JERSEY, NEAR_Y)), ids=("near-kit-far", "far-kit-near")
)
def test_a_team_colour_on_the_other_teams_side_is_given_no_team(
    stage: TeamSeparator, colour: tuple, y: float
) -> None:
    result = stage.separate(lineup() + [track(7, colour, y)])
    v = verdict(result, 7)
    assert (v.team, v.reason) == (None, Reason.SIDE_CONFLICT)
    assert result.side_conflicts() == (7,)


def test_a_jump_that_projects_across_the_net_for_a_few_frames_does_not_change_the_side(
    stage: TeamSeparator,
) -> None:
    """The side is the median position: a jump displaces the feet by metres, briefly."""
    displaced = COURT.net_y * 4.0
    jumper = readings(7, [(NEAR_JERSEY, NEAR_Y)] * 5 + [(NEAR_JERSEY, displaced)] * 4)
    result = stage.separate(lineup() + [jumper])
    v = verdict(result, 7)
    assert v.side is CourtSide.NEAR
    assert v.team is CourtSide.NEAR


# --- Too short to judge -------------------------------------------------------------


def test_a_track_one_short_of_the_minimum_is_not_judged(stage: TeamSeparator) -> None:
    result = stage.separate(lineup() + [track(7, NEAR_JERSEY, NEAR_Y, n=MIN_OBS - 1)])
    v = verdict(result, 7)
    assert (v.team, v.reason) == (None, Reason.TOO_SHORT)
    assert (v.colour, v.side, v.observation_count) == (NEAR_JERSEY, CourtSide.NEAR, MIN_OBS - 1)


def test_a_track_at_the_minimum_is_judged(stage: TeamSeparator) -> None:
    result = stage.separate(lineup() + [track(7, NEAR_JERSEY, NEAR_Y, n=MIN_OBS)])
    assert verdict(result, 7).team is CourtSide.NEAR


def test_a_short_track_in_the_libero_colour_is_not_the_libero(stage: TeamSeparator) -> None:
    result = stage.separate(lineup() + [track(7, LIBERO_JERSEY, NEAR_Y, n=MIN_OBS - 1)])
    assert result.libero_tracks() == ()


# --- Reporting: the parts of confidence ------------------------------------------------


def test_separation_is_the_colour_gap_over_twice_the_reach(stage: TeamSeparator) -> None:
    gap = 1.5 * RADIUS
    result = stage.separate(lineup(far=(gap, 0.0)))
    assert result.separation == pytest.approx(gap / (2 * RADIUS))


def test_separation_is_capped_at_one(stage: TeamSeparator) -> None:
    result = stage.separate(lineup())
    assert math.dist(NEAR_JERSEY, FAR_JERSEY) > 2 * RADIUS
    assert result.separation == 1.0


def test_coverage_is_the_share_of_near_side_observations_given_a_team(
    stage: TeamSeparator,
) -> None:
    blend_obs = 2 * LONG
    explained = len(NEAR_IDS) * LONG
    result = stage.separate(lineup() + [track(7, BLEND_COLOUR, NEAR_Y, n=blend_obs)])
    assert result.coverage == pytest.approx(explained / (explained + blend_obs))


def test_far_side_tracks_do_not_count_against_coverage(stage: TeamSeparator) -> None:
    result = stage.separate(
        lineup() + [track(17, BLEND_COLOUR, FAR_Y, n=LONG), track(18, NEAR_JERSEY, FAR_Y, n=LONG)]
    )
    assert result.coverage == 1.0


def test_a_far_kit_on_the_near_side_counts_against_coverage(stage: TeamSeparator) -> None:
    conflict_obs = LONG
    explained = len(NEAR_IDS) * LONG
    result = stage.separate(lineup() + [track(7, FAR_JERSEY, NEAR_Y, n=conflict_obs)])
    assert result.coverage == pytest.approx(explained / (explained + conflict_obs))


def test_the_libero_counts_as_explained(stage: TeamSeparator) -> None:
    result = stage.separate(lineup() + [track(7, LIBERO_JERSEY, NEAR_Y, n=LONG)])
    assert result.coverage == 1.0


def test_short_tracks_do_not_count_against_coverage(stage: TeamSeparator) -> None:
    result = stage.separate(lineup() + [track(7, BLEND_COLOUR, NEAR_Y, n=MIN_OBS - 1)])
    assert result.coverage == 1.0


def test_libero_clarity_is_its_distance_off_the_line_over_twice_the_reach(
    stage: TeamSeparator,
) -> None:
    off = 1.5 * RADIUS
    result = stage.separate(lineup() + [track(7, (2 * RADIUS, off), NEAR_Y)])
    assert result.libero_tracks() == (7,)
    assert result.libero_clarity == pytest.approx(off / (2 * RADIUS))


def test_libero_clarity_is_capped_at_one(stage: TeamSeparator) -> None:
    result = stage.separate(lineup() + [track(7, LIBERO_JERSEY, NEAR_Y)])
    assert result.libero_clarity == 1.0


# --- Reporting: confidence is the smallest part, never the average ----------------------


def test_confidence_is_the_separation_when_that_is_smallest(stage: TeamSeparator) -> None:
    result = stage.separate(lineup(far=(1.5 * RADIUS, 0.0)))
    assert result.coverage == 1.0
    assert result.separation < 1.0
    assert result.confidence == result.separation


def test_confidence_is_the_coverage_when_that_is_smallest(stage: TeamSeparator) -> None:
    blend_obs = len(NEAR_IDS) * LONG // 4
    result = stage.separate(lineup() + [track(7, BLEND_COLOUR, NEAR_Y, n=blend_obs)])
    assert result.separation == 1.0
    assert result.coverage < 1.0
    assert result.confidence == result.coverage


def test_confidence_is_the_libero_clarity_when_that_is_smallest(stage: TeamSeparator) -> None:
    result = stage.separate(lineup() + [track(7, (2 * RADIUS, 1.5 * RADIUS), NEAR_Y)])
    assert (result.separation, result.coverage) == (1.0, 1.0)
    assert result.libero_clarity is not None and result.libero_clarity < 1.0
    assert result.confidence == result.libero_clarity


def test_confidence_with_every_part_below_one_is_their_minimum_not_their_mean(
    stage: TeamSeparator,
) -> None:
    gap = 1.8 * RADIUS
    libero = (gap / 2, 1.5 * RADIUS)
    blend = (gap / 2, 0.1 * RADIUS)
    tracks = lineup(far=(gap, 0.0)) + [
        track(7, libero, NEAR_Y, n=LONG),
        track(8, blend, NEAR_Y, n=LONG),
    ]
    result = stage.separate(tracks)
    parts = [result.separation, result.coverage, result.libero_clarity]
    assert all(p is not None and p < 1.0 for p in parts)
    assert len(set(parts)) == len(parts)
    assert result.confidence == min(parts)


def test_a_resolved_result_always_names_the_near_side_as_analysed(stage: TeamSeparator) -> None:
    result = stage.separate(lineup(FAR_JERSEY, NEAR_JERSEY))
    assert result.analysed_side is CourtSide.NEAR


# --- Reporting: the notes ---------------------------------------------------------------


def test_the_first_note_gives_both_team_colours_their_gap_and_the_reach(
    stage: TeamSeparator,
) -> None:
    result = stage.separate(lineup())
    gap = math.dist(NEAR_JERSEY, FAR_JERSEY)
    first = result.notes[0]
    assert f"{gap:.1f} apart against a reach of {RADIUS:g}" in first
    assert "near colour (0, 0)" in first


def test_the_overlap_note_appears_only_when_the_reaches_overlap(stage: TeamSeparator) -> None:
    apart = stage.separate(lineup())
    assert not any("in reach of both" in note for note in apart.notes)
    close = stage.separate(lineup(far=(1.5 * RADIUS, 0.0)))
    note_containing(close, "in reach of both")


def test_no_overlap_note_when_the_gap_is_exactly_twice_the_reach(stage: TeamSeparator) -> None:
    """At exactly twice the reach the two reaches only touch, and separation is 1."""
    result = stage.separate(lineup(far=(2.0 * RADIUS, 0.0)))
    assert result.separation == 1.0
    assert not any("in reach of both" in note for note in result.notes)


def test_the_overlap_note_appears_just_below_twice_the_reach(stage: TeamSeparator) -> None:
    just_below = math.nextafter(2.0 * RADIUS, 0.0)
    result = stage.separate(lineup(far=(just_below, 0.0)))
    assert result.separation < 1.0
    note_containing(result, f"less than twice {RADIUS:g} apart")


def test_with_no_off_line_track_the_no_libero_note_says_none_wears_such_a_colour(
    stage: TeamSeparator,
) -> None:
    result = stage.separate(lineup() + [track(7, BLEND_COLOUR, NEAR_Y)])
    note = note_containing(result, "no libero found")
    assert "no near-side track wears a colour off the line" in note
    assert "pooled median" not in note


def test_off_line_tracks_that_disagree_are_counted_in_the_no_libero_note(
    stage: TeamSeparator,
) -> None:
    """Two off-line colours seen equally often: their pooled median lies between
    them, out of reach of both, so no libero is named, and the note must not
    claim that nobody wore an off-line colour."""
    official = (2.0 * RADIUS, -3.0 * RADIUS)
    result = stage.separate(
        lineup() + [track(7, LIBERO_JERSEY, NEAR_Y, n=LONG), track(8, official, NEAR_Y, n=LONG)]
    )
    assert result.libero_tracks() == ()
    assert result.libero_colour is None
    assert result.libero_clarity is None
    note = note_containing(result, "no libero found")
    assert (
        f"2 near-side tracks wear colours off the line between the two teams, "
        f"but none lies within {RADIUS:g} of their pooled median"
    ) in note
    assert "no near-side track wears" not in note


def test_off_line_tracks_on_the_far_side_are_not_counted_as_libero_candidates(
    stage: TeamSeparator,
) -> None:
    result = stage.separate(lineup() + [track(17, LIBERO_JERSEY, FAR_Y)])
    note = note_containing(result, "no libero found")
    assert "no near-side track wears a colour off the line" in note


def test_the_team_counts_note_leaves_the_libero_out_of_the_near_count(
    stage: TeamSeparator,
) -> None:
    tracks = lineup() + [track(7, LIBERO_JERSEY, NEAR_Y)]
    result = stage.separate(tracks)
    note_containing(
        result, f"{len(NEAR_IDS)} near tracks and {len(FAR_IDS)} far tracks by colour, of {len(tracks)}"
    )
    note_containing(result, "on tracks [7]")


def test_each_kind_of_unexplained_track_is_counted_in_a_note(stage: TeamSeparator) -> None:
    tracks = lineup() + [
        track(7, BLEND_COLOUR, NEAR_Y),
        track(8, BLEND_COLOUR, FAR_Y),
        track(17, LIBERO_JERSEY, FAR_Y),
        track(9, NEAR_JERSEY, NEAR_Y, n=MIN_OBS - 1),
        track(18, NEAR_JERSEY, FAR_Y),
    ]
    result = stage.separate(tracks)
    note_containing(result, "2 tracks read as a blend")
    note_containing(result, "1 tracks wear a colour no team and no libero explains")
    note_containing(result, f"1 tracks had fewer than {MIN_OBS} observations")
    note_containing(result, "tracks [18] wear one team's colour")


def test_a_clean_run_has_no_notes_about_problems(stage: TeamSeparator) -> None:
    result = stage.separate(lineup())
    for text in ("blend", "no libero explains", "fewer than", "other side", "past their team's"):
        assert not any(text in note for note in result.notes), text


def test_the_last_note_states_the_coverage(stage: TeamSeparator) -> None:
    result = stage.separate(lineup() + [track(7, BLEND_COLOUR, NEAR_Y, n=len(NEAR_IDS) * LONG // 4)])
    assert result.notes[-1] == f"{result.coverage:.0%} of near-side observations were given a team"


# --- The CLI ---------------------------------------------------------------------------


def write_tracks(path: Path, tracks: Sequence[Trk]) -> Path:
    data = {
        "tracks": [
            {
                "trackId": t.track_id,
                "observations": [
                    {
                        "frameIndex": o.frame_index,
                        "courtPosition": {"x": o.court_position.x, "y": o.court_position.y},
                        "appearance": list(o.appearance),
                    }
                    for o in t.observations
                ],
            }
            for t in tracks
        ]
    }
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


def test_reading_a_tracks_file_gives_back_the_tracks(tmp_path: Path) -> None:
    path = write_tracks(tmp_path / "t.json", [track(4, (1.5, -2.0), NEAR_Y, n=2)])
    assert read_tracks(path) == [
        FileTrack(
            track_id=4,
            observations=tuple(
                FileObservation(f, Point(x=MID_X, y=NEAR_Y), (1.5, -2.0)) for f in range(2)
            ),
        )
    ]


def test_the_cli_separates_and_prints_a_summary(tmp_path: Path, config_file: Path, capsys) -> None:
    tracks = lineup() + [track(7, LIBERO_JERSEY, NEAR_Y), track(8, FAR_JERSEY, NEAR_Y)]
    path = write_tracks(tmp_path / "t.json", tracks)
    assert main([str(path), "--config", str(config_file)]) == EXIT_SEPARATED
    summary = json.loads(capsys.readouterr().out)
    assert summary["resolved"] is True
    assert summary["analysedSide"] == CourtSide.NEAR.value
    assert summary["nearColour"] == list(NEAR_JERSEY)
    assert summary["liberoTracks"] == [7]
    assert summary["sideConflicts"] == [8]
    by_id = {t["trackId"]: t for t in summary["tracks"]}
    assert by_id[7]["isLibero"] is True
    assert by_id[7]["team"] == CourtSide.NEAR.value
    assert by_id[8]["team"] is None
    assert by_id[8]["reason"] == Reason.SIDE_CONFLICT.value
    assert summary["confidence"] == min(
        summary["separation"], summary["coverage"], summary["liberoClarity"]
    )
    assert summary["notes"]


def test_the_summary_rounds_colours_to_one_decimal() -> None:
    summary = describe(TeamResult(near_colour=(1.26, -3.04)))
    assert summary["nearColour"] == [1.3, -3.0]
    assert summary["farColour"] is None
    assert summary["analysedSide"] is None


def test_the_cli_exits_two_when_the_teams_are_not_separated(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    path = write_tracks(tmp_path / "t.json", lineup()[: len(NEAR_IDS)])
    assert main([str(path), "--config", str(config_file)]) == EXIT_UNRESOLVED
    assert json.loads(capsys.readouterr().out)["resolved"] is False


def test_the_cli_reads_the_shipped_config_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    path = write_tracks(tmp_path / "t.json", lineup())
    monkeypatch.chdir(REPO_ROOT)
    assert main([str(path)]) == EXIT_SEPARATED


def test_the_cli_fails_on_a_missing_file(tmp_path: Path, config_file: Path, capsys) -> None:
    assert main([str(tmp_path / "absent.json"), "--config", str(config_file)]) == EXIT_FAILED
    assert "could not be read" in capsys.readouterr().err


def test_the_cli_fails_on_a_file_that_is_not_json(tmp_path: Path, config_file: Path, capsys) -> None:
    path = tmp_path / "t.json"
    path.write_text("{not json")
    assert main([str(path), "--config", str(config_file)]) == EXIT_FAILED
    assert "is not JSON" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content",
    (
        {"detections": []},
        {"tracks": [{"trackId": 1}]},
        {"tracks": [{"trackId": 1, "observations": [{"frameIndex": 0, "courtPosition": {"x": 1, "y": 2}, "appearance": ["red"]}]}]},
    ),
    ids=("no-tracks-key", "no-observations", "colour-not-a-number"),
)
def test_a_file_that_does_not_hold_tracks_is_refused(tmp_path: Path, content: dict) -> None:
    path = tmp_path / "t.json"
    path.write_text(json.dumps(content))
    with pytest.raises(TracksFileError, match="is not a tracks file"):
        read_tracks(path)


def test_the_cli_fails_on_a_file_that_does_not_hold_tracks(
    tmp_path: Path, config_file: Path, capsys
) -> None:
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"detections": []}))
    assert main([str(path), "--config", str(config_file)]) == EXIT_FAILED
    assert "is not a tracks file" in capsys.readouterr().err


def test_the_cli_fails_when_the_config_lacks_a_key(tmp_path: Path, capsys) -> None:
    partial = {k: v for k, v in SETTINGS.items() if k != CONFIG_KEY_MIN_OBSERVATIONS}
    config = write_config(tmp_path / "partial.yaml", partial)
    path = write_tracks(tmp_path / "t.json", lineup())
    assert main([str(path), "--config", str(config)]) == EXIT_FAILED
    assert CONFIG_KEY_MIN_OBSERVATIONS in capsys.readouterr().err


def test_the_cli_fails_on_a_wiring_fault(tmp_path: Path, config_file: Path, capsys) -> None:
    path = write_tracks(tmp_path / "t.json", lineup() + [track(1, NEAR_JERSEY, NEAR_Y)])
    assert main([str(path), "--config", str(config_file)]) == EXIT_FAILED
    assert "appears twice" in capsys.readouterr().err
