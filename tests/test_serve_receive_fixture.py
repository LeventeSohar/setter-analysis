"""
Tests for the 5-1 serve-receive fixture.

The fixture's docstring makes three claims: the formation is legal under the
overlap rule and wrong under a rank split, the decoy ends up nearer the setting
position than the setter, and the libero narrows the rotation to two candidates
that movement then separates. Those claims are the fixture's whole value, and on
2026-12-02 the second one was false while the docstring asserted it — the setter
landed on the zone centre, so identification by arrival got the right answer and
the decoy tested nothing.

So this file does not check that the fixture is self-consistent. It runs the
WRONG method against the fixture and asserts that the wrong method fails. A
fixture every method passes is indistinguishable from a fixture that works.

Needs no video, no OpenCV, no config file and no stage (NFR-R8).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from src.courtmodel.model import BACK_ROW_SLOTS, FRONT_ROW_SLOTS, SLOT_COUNT, CourtModel
from src.dataset.io import read_dataset
from src.dataset.schema import CourtSide, PlayerRole
from tests.fixtures import rotation_5_1
from tests.fixtures.rotation_5_1 import court_to_image
from tests.fixtures.serve_receive_5_1 import (
    APPROACH_LAST_FRAME,
    DECOY_SLOT,
    EXPECTED_LINEUP_ROLES,
    FRAME_INDICES,
    LINEUP_TRACK_IDS,
    SERVE_RECEIVE_NET_DISTANCE,
    SERVE_WINDOW_LAST_FRAME,
    SETTER_ARRIVAL_OFFSET,
    build_serve_receive_dataset,
    candidate_rotations_for_libero_slot,
    convergence_is_decisive,
    expected_roles_by_slot,
    expected_track_id_of_slot,
    fixture_path,
    formation_position,
    formation_violations,
    libero_slot,
    middle_slots,
    position_at_frame,
    rank_split_front_row,
    setting_zone_centre,
    slot_of_lineup_index,
)

ROTATIONS = tuple(range(1, SLOT_COUNT + 1))
SLOTS = tuple(range(1, SLOT_COUNT + 1))
POSITION_TOLERANCE = 1e-9

# The approach score a track must beat to count as having converged. Picked
# inside the gap the fixture leaves: above zero, because a stationary player
# scores exactly zero, and below the thinnest real margin, which
# test_the_thinnest_approach_margin_bounds_the_threshold pins. This is the
# fixture's statement about where `setter.ambiguity_margin` may sit.
APPROACH_THRESHOLD = 0.5


@pytest.fixture(name="court")
def court_fixture() -> CourtModel:
    return CourtModel()


def distance_to_zone(court: CourtModel, x: float, y: float) -> float:
    """Return the distance from a court position to the setting zone's centre."""
    zone = setting_zone_centre(court)
    return ((x - zone.x) ** 2 + (y - zone.y) ** 2) ** 0.5


def distances_over_clip(court: CourtModel, rotation: int, slot: int) -> list[float]:
    """Return a slot's player's distance to the setting zone in every frame."""
    return [
        distance_to_zone(court, point.x, point.y)
        for point in (
            position_at_frame(court, rotation, slot, index) for index in FRAME_INDICES
        )
    ]


def approach_score(court: CourtModel, rotation: int, slot: int) -> float:
    """Return how much closer to the setting zone a player got: the fall."""
    series = distances_over_clip(court, rotation, slot)
    return series[0] - min(series)


def arrival_distance(court: CourtModel, rotation: int, slot: int) -> float:
    """Return how near the setting zone a player ended up: the final distance."""
    return distances_over_clip(court, rotation, slot)[-1]


def ranked(court: CourtModel, rotation: int, score) -> list[tuple[int, float]]:
    """Return every slot scored by ``score``, best first."""
    scores = [(slot, score(court, rotation, slot)) for slot in SLOTS]
    return sorted(scores, key=lambda pair: -pair[1])


def resolve_rotation(court: CourtModel, rotation: int) -> int:
    """Model stage E's two routes and return the rotation they agree on.

    The libero's slot narrows the rotation to two candidates. Whichever
    candidate's setter slot shows an approach above the threshold is the answer.
    If neither does, nobody moved towards the setting zone, which happens only
    when the setter already stands there — so the candidate whose setter slot is
    the decoy's slot is the answer.
    """
    candidates = candidate_rotations_for_libero_slot(court, libero_slot(court, rotation))
    converged = [
        candidate
        for candidate in candidates
        if approach_score(court, rotation, court.setter_slot(candidate))
        > APPROACH_THRESHOLD
    ]
    if len(converged) == 1:
        return converged[0]
    if not converged:
        standing = [c for c in candidates if court.setter_slot(c) == DECOY_SLOT]
        if len(standing) == 1:
            return standing[0]
    raise AssertionError(
        f"rotation {rotation} is unresolved: candidates {candidates}, "
        f"converged {converged}"
    )


#The files on disk


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_fixture_file_exists(rotation: int) -> None:
    assert fixture_path(rotation).is_file()


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_file_matches_builder(rotation: int) -> None:
    """The committed file is what the builder produces today."""
    assert read_dataset(fixture_path(rotation)) == build_serve_receive_dataset(rotation)


def test_importing_the_fixture_does_not_pull_in_opencv() -> None:
    """NFR-R8: this fixture reaches no heavy dependency.

    Asked in a fresh interpreter, because `sys.modules` is session-wide: run
    inside the suite, `test_clip.py` has already imported cv2 through its fixture,
    so an in-process check answers a question about the session rather than about
    this module. The first version of this test did exactly that and failed in
    the full suite while passing on its own.
    """
    probe = (
        "import tests.fixtures.serve_receive_5_1, sys; "
        "print('cv2' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "False", (
        "importing tests.fixtures.serve_receive_5_1 loaded cv2, so these tests "
        "would stop running on a machine without OpenCV"
    )


#The formation is legal under the overlap rule


def test_the_formation_breaks_no_overlap_rule(court: CourtModel) -> None:
    violations = formation_violations(court)
    assert violations == (), "; ".join(violations)


def test_the_builder_refuses_an_illegal_formation(
    court: CourtModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard is a guard, not decoration: break the formation and it fires."""
    import tests.fixtures.serve_receive_5_1 as fixture

    broken = dict(SERVE_RECEIVE_NET_DISTANCE)
    broken[4] = broken[5] + 1.0
    monkeypatch.setattr(fixture, "SERVE_RECEIVE_NET_DISTANCE", broken)

    with pytest.raises(AssertionError) as error:
        fixture.build_serve_receive_dataset(1)
    assert "not legal" in str(error.value)
    assert "slot 4" in str(error.value)


@pytest.mark.parametrize("front, back", ((4, 5), (3, 6), (2, 1)))
def test_each_front_row_player_is_in_front_of_its_pair(front: int, back: int) -> None:
    assert SERVE_RECEIVE_NET_DISTANCE[front] < SERVE_RECEIVE_NET_DISTANCE[back]


def test_each_row_runs_left_to_right(court: CourtModel) -> None:
    for row in court.slot_grid():
        xs = [formation_position(court, slot).x for slot in row]
        assert xs == sorted(xs), f"row {row} is out of order at x = {xs}"


@pytest.mark.parametrize("slot", SLOTS)
def test_every_player_stands_in_the_near_half(slot: int, court: CourtModel) -> None:
    position = formation_position(court, slot)
    assert court.is_in_bounds(position)
    assert court.side_of(position) is CourtSide.NEAR


#The formation defeats a rank split, which is what stage D is for


def test_a_rank_split_gets_the_front_row_wrong(court: CourtModel) -> None:
    """The reason FR-9 needs the pairwise rule and not three-nearest-the-net."""
    assert rank_split_front_row(court) != FRONT_ROW_SLOTS, (
        "the formation is rank-separable, so it does not exercise the "
        "serve-receive extension at all"
    )


def test_a_rank_split_misplaces_exactly_two_players(court: CourtModel) -> None:
    misplaced = rank_split_front_row(court) ^ FRONT_ROW_SLOTS
    assert misplaced == {1, 4}, f"expected slots 1 and 4 misplaced, got {misplaced}"


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_court_model_slot_at_inherits_the_error(rotation: int, court: CourtModel) -> None:
    """`slot_at` decides the row with `is_front_row`, so it is wrong here too.

    Recorded as a test rather than a comment because the serve-receive extension
    has to stop using it, and a later reader needs to see that this is known and
    not an oversight.
    """
    wrong = [
        slot
        for slot in SLOTS
        if court.slot_at(formation_position(court, slot), CourtSide.NEAR) != slot
    ]
    assert len(wrong) == 2, f"expected two slots misread, got {wrong}"


#The decoy beats arrival, which is what stage E is for


def test_the_decoy_stands_inside_the_setting_zone(court: CourtModel) -> None:
    position = formation_position(court, DECOY_SLOT)
    assert distance_to_zone(court, position.x, position.y) < SETTER_ARRIVAL_OFFSET


def test_the_setter_stops_further_out_than_the_decoy_stands(court: CourtModel) -> None:
    """The coupling section 12 flags: these two numbers must stay in this order.

    Shrink `SETTER_ARRIVAL_OFFSET` below the decoy's own offset and ranking by
    arrival starts picking the setter, which is the fixture silently reverting to
    its first, useless version.
    """
    decoy = formation_position(court, DECOY_SLOT)
    assert SETTER_ARRIVAL_OFFSET > distance_to_zone(court, decoy.x, decoy.y)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_ranking_by_arrival_always_picks_the_decoy(
    rotation: int, court: CourtModel
) -> None:
    """The wrong method, run against the fixture, must get the wrong answer.

    In five states the decoy is not the setter, so arrival is simply wrong. In
    the sixth the setter IS the decoy, so arrival lands on the right player for
    the wrong reason — which is worse than failing, and is why the method is
    judged on the five and not on its hit rate.
    """
    nearest = min(SLOTS, key=lambda slot: arrival_distance(court, rotation, slot))
    assert nearest == DECOY_SLOT

    picked_the_setter = nearest == court.setter_slot(rotation)
    assert picked_the_setter is not convergence_is_decisive(court, rotation), (
        "arrival should coincide with the setter in exactly the state where the "
        "setter starts at the setting position, and in no other"
    )


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_ranking_by_approach_picks_the_setter_or_nobody(
    rotation: int, court: CourtModel
) -> None:
    """The right method, run against the same fixture.

    Either it names the setter, or it names nobody at all — and naming nobody
    happens only in the state the libero route exists to cover. It never names
    the wrong player.
    """
    best, score = ranked(court, rotation, approach_score)[0]

    if convergence_is_decisive(court, rotation):
        assert best == court.setter_slot(rotation)
        assert score > APPROACH_THRESHOLD
    else:
        assert score == 0.0, (
            f"slot {best} scored {score:.2f} in a state where nobody should move"
        )


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_only_the_setter_approaches_at_all(rotation: int, court: CourtModel) -> None:
    movers = [slot for slot in SLOTS if approach_score(court, rotation, slot) > 0.0]
    assert movers in ([court.setter_slot(rotation)], [])


def test_the_thinnest_approach_margin_bounds_the_threshold(court: CourtModel) -> None:
    """`setter.ambiguity_margin` has to sit under the worst state's margin.

    Measured, not assumed: the thinnest is the setter in slot 1, whose formation
    position is already in the right band and close to the net.
    """
    margins = {}
    for rotation in ROTATIONS:
        if not convergence_is_decisive(court, rotation):
            continue
        scores = ranked(court, rotation, approach_score)
        margins[rotation] = scores[0][1] - scores[1][1]

    thinnest = min(margins.values())
    assert min(margins, key=margins.get) == 1, f"margins were {margins}"
    assert 0.0 < APPROACH_THRESHOLD < thinnest
    assert thinnest == pytest.approx(0.90, abs=0.05), (
        f"the thinnest margin moved to {thinnest:.2f} m; CONTEXT.md records the "
        f"ceiling on setter.ambiguity_margin as 0.90 m and needs updating"
    )


#Convergence is decisive in every state but one


def test_convergence_fails_in_exactly_one_state(court: CourtModel) -> None:
    undecidable = [r for r in ROTATIONS if not convergence_is_decisive(court, r)]
    assert len(undecidable) == 1, f"expected one undecidable state, got {undecidable}"


def test_the_undecidable_state_is_the_one_whose_setter_is_the_decoy(
    court: CourtModel,
) -> None:
    undecidable = next(r for r in ROTATIONS if not convergence_is_decisive(court, r))
    assert court.setter_slot(undecidable) == DECOY_SLOT


def test_nobody_moves_in_the_undecidable_state(court: CourtModel) -> None:
    rotation = next(r for r in ROTATIONS if not convergence_is_decisive(court, r))
    assert all(approach_score(court, rotation, slot) == 0.0 for slot in SLOTS)


#The libero


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_libero_is_in_the_back_row(rotation: int, court: CourtModel) -> None:
    assert libero_slot(court, rotation) in BACK_ROW_SLOTS


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_libero_stands_in_a_middles_slot(rotation: int, court: CourtModel) -> None:
    assert libero_slot(court, rotation) in middle_slots(court, rotation)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_exactly_one_middle_is_in_the_back_row(rotation: int, court: CourtModel) -> None:
    """Why `libero_slot` needs no tie-break: the two middles are three apart."""
    back = [s for s in middle_slots(court, rotation) if s in BACK_ROW_SLOTS]
    assert len(back) == 1


def test_the_libero_visits_every_back_row_slot(court: CourtModel) -> None:
    slots = sorted(libero_slot(court, rotation) for rotation in ROTATIONS)
    assert slots == sorted(sorted(BACK_ROW_SLOTS) * 2)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_a_libero_slot_leaves_two_candidate_rotations(
    rotation: int, court: CourtModel
) -> None:
    """The correction of 2026-12-02: the back-row constraint eliminates neither."""
    candidates = candidate_rotations_for_libero_slot(court, libero_slot(court, rotation))
    assert len(candidates) == 2
    assert rotation in candidates


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_two_candidates_are_three_slots_apart(
    rotation: int, court: CourtModel
) -> None:
    first, second = candidate_rotations_for_libero_slot(
        court, libero_slot(court, rotation)
    )
    assert court.rotate(first, 3) == second or court.rotate(second, 3) == first


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_one_candidate_is_a_front_row_setter_and_one_is_not(
    rotation: int, court: CourtModel
) -> None:
    """What makes the pair cheap to separate: the two start rows apart."""
    candidates = candidate_rotations_for_libero_slot(court, libero_slot(court, rotation))
    front = [c for c in candidates if court.is_front_row_setter(c)]
    assert len(front) == 1, f"candidates {candidates} are both in the same row"


#The two routes together, which is the design claim


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_two_routes_resolve_every_state(rotation: int, court: CourtModel) -> None:
    """The libero narrows to two and movement picks one, in all six states."""
    assert resolve_rotation(court, rotation) == rotation


def test_neither_route_resolves_every_state_alone(court: CourtModel) -> None:
    """Both routes are load-bearing, so neither may be dropped as redundant."""
    libero_alone = {
        len(candidate_rotations_for_libero_slot(court, libero_slot(court, r)))
        for r in ROTATIONS
    }
    assert libero_alone == {2}, "the libero route alone would be enough"

    undecidable = [r for r in ROTATIONS if not convergence_is_decisive(court, r)]
    assert undecidable, "the convergence route alone would be enough"


#Roles derived from the offset, which is what stage F produces


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_every_slot_gets_a_role(rotation: int, court: CourtModel) -> None:
    roles = expected_roles_by_slot(court, rotation)
    assert sorted(roles) == list(SLOTS)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_roles_on_court_are_the_lineup_with_one_middle_replaced(
    rotation: int, court: CourtModel
) -> None:
    roles = sorted(expected_roles_by_slot(court, rotation).values())
    assert roles == sorted(["SETTER", "OUTSIDE", "OUTSIDE", "MIDDLE", "OPPOSITE", "LIBERO"])


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_setter_and_opposite_are_three_slots_apart(
    rotation: int, court: CourtModel
) -> None:
    roles = expected_roles_by_slot(court, rotation)
    setter = next(slot for slot, role in roles.items() if role == "SETTER")
    opposite = next(slot for slot, role in roles.items() if role == "OPPOSITE")
    assert court.rotate(setter, 3) == opposite


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_setters_role_slot_is_the_rotation(rotation: int, court: CourtModel) -> None:
    roles = expected_roles_by_slot(court, rotation)
    setter = next(slot for slot, role in roles.items() if role == "SETTER")
    assert setter == court.setter_slot(rotation)


def test_the_lineup_order_pairs_each_role_with_its_partner() -> None:
    """The structural fact the whole of stage F rests on.

    Three apart in the lineup order is three slots apart on court, so these
    pairings are what let one identified player name the other five.
    """
    partner = {
        "SETTER": "OPPOSITE",
        "OPPOSITE": "SETTER",
        "OUTSIDE": "OUTSIDE",
        "MIDDLE": "MIDDLE",
    }
    assert len(EXPECTED_LINEUP_ROLES) == SLOT_COUNT
    for index, role in enumerate(EXPECTED_LINEUP_ROLES):
        opposite_index = (index + 3) % SLOT_COUNT
        assert EXPECTED_LINEUP_ROLES[opposite_index] == partner[role], (
            f"lineup index {index} holds {role} but index {opposite_index} holds "
            f"{EXPECTED_LINEUP_ROLES[opposite_index]}, not {partner[role]}"
        )


#Movement over the clip


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_formation_is_held_through_the_serve_window(
    rotation: int, court: CourtModel
) -> None:
    """Stage C reads a stationary arrangement, so it has to be stationary."""
    for slot in SLOTS:
        start = formation_position(court, slot)
        for index in (i for i in FRAME_INDICES if i <= SERVE_WINDOW_LAST_FRAME):
            held = position_at_frame(court, rotation, slot, index)
            assert held.x == pytest.approx(start.x, abs=POSITION_TOLERANCE)
            assert held.y == pytest.approx(start.y, abs=POSITION_TOLERANCE)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_positions_are_held_once_the_approach_ends(
    rotation: int, court: CourtModel
) -> None:
    for slot in SLOTS:
        end = position_at_frame(court, rotation, slot, APPROACH_LAST_FRAME)
        last = position_at_frame(court, rotation, slot, FRAME_INDICES[-1])
        assert last.x == pytest.approx(end.x, abs=POSITION_TOLERANCE)
        assert last.y == pytest.approx(end.y, abs=POSITION_TOLERANCE)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_nobody_leaves_the_near_half(rotation: int, court: CourtModel) -> None:
    for slot in SLOTS:
        for index in FRAME_INDICES:
            position = position_at_frame(court, rotation, slot, index)
            assert court.side_of(position) is CourtSide.NEAR
            assert court.is_in_bounds(position)


#The dataset the fixture writes


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_dataset_holds_six_players_on_the_near_side(rotation: int) -> None:
    dataset = read_dataset(fixture_path(rotation))
    assert len(dataset.players) == SLOT_COUNT
    assert all(player.team is CourtSide.NEAR for player in dataset.players)
    assert sorted(p.track_id for p in dataset.players) == sorted(LINEUP_TRACK_IDS)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_every_player_is_observed_in_every_frame(rotation: int) -> None:
    dataset = read_dataset(fixture_path(rotation))
    assert len(dataset.frames) == len(FRAME_INDICES)
    assert len(dataset.observations) == len(FRAME_INDICES) * SLOT_COUNT
    for player in dataset.players:
        observations = dataset.observations_for_track(player.track_id)
        assert len(observations) == len(FRAME_INDICES)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_near_team_is_the_analysed_one(rotation: int) -> None:
    dataset = read_dataset(fixture_path(rotation))
    assert dataset.analysed_team().side is CourtSide.NEAR


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_file_carries_every_role(rotation: int, court: CourtModel) -> None:
    """Schema 0.2.0 holds all six, so the file is the stage's expected output."""
    dataset = read_dataset(fixture_path(rotation))
    roles = sorted(player.role for player in dataset.players)
    assert roles == sorted(
        [
            PlayerRole.SETTER,
            PlayerRole.OUTSIDE,
            PlayerRole.OUTSIDE,
            PlayerRole.MIDDLE,
            PlayerRole.OPPOSITE,
            PlayerRole.LIBERO,
        ]
    )
    assert PlayerRole.OTHER not in roles
    assert PlayerRole.UNKNOWN not in roles


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_file_agrees_with_the_role_derivation(
    rotation: int, court: CourtModel
) -> None:
    """What is on disk is what stage F must produce, slot by slot."""
    dataset = read_dataset(fixture_path(rotation))
    on_disk = {player.slot: player.role for player in dataset.players}
    assert on_disk == expected_roles_by_slot(court, rotation)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_every_track_carries_the_slot_it_stands_in(
    rotation: int, court: CourtModel
) -> None:
    dataset = read_dataset(fixture_path(rotation))
    for player in dataset.players:
        assert player.slot is not None
        assert player.track_id == expected_track_id_of_slot(court, rotation, player.slot)
    assert sorted(dataset.players_by_slot()) == list(SLOTS)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_file_knows_its_own_rotation(rotation: int, court: CourtModel) -> None:
    """`Dataset.rotation()` derives it from the setter's slot; see schema 0.2.0."""
    assert read_dataset(fixture_path(rotation)).rotation() == court.setter_slot(rotation)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_stored_slot_disagrees_with_slot_at_for_two_players(
    rotation: int, court: CourtModel
) -> None:
    """The rank-split failure, now assertable from the file itself.

    `CourtModel.slot_at` decides the row with `is_front_row`, so on a spread
    serve receive it misreads exactly two players. Before schema 0.2.0 this could
    only be checked against the fixture module; now the truth is on disk, which
    is the form the serve-receive extension will be tested in.
    """
    dataset = read_dataset(fixture_path(rotation))
    disagreements = [
        player.slot
        for player in dataset.players
        if court.slot_at(
            dataset.observations_for_track(player.track_id)[0].court_position,
            CourtSide.NEAR,
        )
        != player.slot
    ]
    assert len(disagreements) == 2, (
        f"expected slot_at to misread exactly two players, it misread "
        f"{sorted(disagreements)}"
    )


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_setter_track_is_the_one_in_the_setters_slot(
    rotation: int, court: CourtModel
) -> None:
    dataset = read_dataset(fixture_path(rotation))
    setter = next(p for p in dataset.players if p.role is PlayerRole.SETTER)
    expected = expected_track_id_of_slot(court, rotation, court.setter_slot(rotation))
    assert setter.track_id == expected


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_bounding_boxes_sit_under_their_court_position(
    rotation: int, court: CourtModel
) -> None:
    """Bottom-centre is the reference point, as both fixtures assume."""
    dataset = read_dataset(fixture_path(rotation))
    for observation in dataset.observations:
        foot = court_to_image(observation.court_position)
        box = observation.bounding_box
        assert box.x + box.width / 2.0 == pytest.approx(foot.x, abs=1e-6)
        assert box.y + box.height == pytest.approx(foot.y, abs=1e-6)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_source_file_is_visibly_not_a_path(rotation: int) -> None:
    dataset = read_dataset(fixture_path(rotation))
    assert dataset.clip.source_file.startswith("synthetic:")


#The mapping direction, which is the one thing structure cannot pin

# The roles in the conventional starting rotation, with the setter in slot 1.
# This comes from serve order and not from the arithmetic: the player in slot 1
# serves, the team rotates, and the player who was in slot 2 serves next — so a
# lineup written S, OH, MB, OPP, OH, MB fills slots 1 to 6 in that order. Slot 6
# holds the back-row middle, so that is where the libero stands.
#
# Every test above passes with the mapping direction reversed, because reversing
# it swaps outsides with middles while leaving the setter put and the opposite
# three slots away. This table is the only thing in the file that notices, and it
# is what to check against a real lineup sheet.
EXPECTED_ROLES_WITH_SETTER_IN_SLOT_ONE = {
    1: "SETTER",
    2: "OUTSIDE",
    3: "MIDDLE",
    4: "OPPOSITE",
    5: "OUTSIDE",
    6: "LIBERO",
}


def test_roles_in_the_conventional_rotation(court: CourtModel) -> None:
    """Pins the direction of the lineup-to-slot mapping to one worked lineup."""
    assert expected_roles_by_slot(court, 1) == EXPECTED_ROLES_WITH_SETTER_IN_SLOT_ONE


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_slot_arithmetic_matches_the_rotation_fixture(
    rotation: int, court: CourtModel
) -> None:
    """The two fixtures must assign slots identically.

    `rotation_5_1`'s own suite already pins its direction against the convention
    that tracks 1-6 fill slots 1-6 when the setter starts in slot 1, so agreeing
    with it inherits that evidence instead of restating it.
    """
    for index in range(SLOT_COUNT):
        assert slot_of_lineup_index(court, rotation, index) == (
            rotation_5_1.slot_of_lineup_index(court, rotation, index)
        ), f"the fixtures disagree for lineup index {index} in rotation {rotation}"


#The slot arithmetic agrees with the other fixture


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_lineup_fills_every_slot_once(rotation: int, court: CourtModel) -> None:
    slots = [slot_of_lineup_index(court, rotation, i) for i in range(SLOT_COUNT)]
    assert sorted(slots) == list(SLOTS)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_slot_lookup_round_trips(rotation: int, court: CourtModel) -> None:
    for slot in SLOTS:
        track = expected_track_id_of_slot(court, rotation, slot)
        index = LINEUP_TRACK_IDS.index(track)
        assert slot_of_lineup_index(court, rotation, index) == slot
