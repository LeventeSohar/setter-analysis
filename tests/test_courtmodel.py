from collections import Counter

import pytest

from src.courtmodel.model import (
    BACK_ROW_SLOTS,
    CORNER_LINES,
    FRONT_ROW_SLOTS,
    LINEUP_ROLES,
    SLOT_COUNT,
    AttackZone,
    CourtLine,
    CourtModel,
)

from src.dataset.schema import CourtSide, PlayerRole, Point

NEAR = CourtSide.NEAR
FAR = CourtSide.FAR

@pytest.fixture
def court() -> CourtModel:
    return CourtModel()

#dimensions

def test_default_dimensions_are_official(court):
    assert court.width == pytest.approx(9.0)
    assert court.length == pytest.approx(18.0)
    assert court.net_y == pytest.approx(9.0)
    assert court.attack_line_distance == pytest.approx(3.0)
    assert court.zone_width == pytest.approx(3.0)

def test_rows_partition_the_slots():
    assert FRONT_ROW_SLOTS.isdisjoint(BACK_ROW_SLOTS)
    assert FRONT_ROW_SLOTS | BACK_ROW_SLOTS == set(range(1, SLOT_COUNT + 1))


#containment and sides

@pytest.mark.parametrize(
    "point, expected",
    [
        (Point(4.5, 9.0), True),
        (Point(0.0, 0.0), True),
        (Point(9.0, 18.0), True),
        (Point(-0.1, 4.0), False),
        (Point(4.5, 18.5), False),
    ],
)
def test_is_in_bounds(court, point, expected):
    assert court.is_in_bounds(point) is expected

def test_side_of_each_half(court):
    assert court.side_of(Point(4.5, 3.0)) is NEAR
    assert court.side_of(Point(4.5, 15.0)) is FAR


def test_side_of_is_undecided_on_the_net_line(court):
    assert court.side_of(Point(4.5, 9.0)) is None


def test_side_of_works_behind_the_baseline(court):
    assert court.side_of(Point(4.5, -1.0)) is NEAR
    assert court.side_of(Point(4.5, 19.0)) is FAR


def test_distance_to_net(court):
    assert court.distance_to_net(Point(4.5, 6.0)) == pytest.approx(3.0)
    assert court.distance_to_net(Point(4.5, 12.0)) == pytest.approx(3.0)


def test_is_front_row_uses_the_attack_line(court):
    assert court.is_front_row(Point(4.5, 7.0)) is True
    assert court.is_front_row(Point(4.5, 6.0)) is True
    assert court.is_front_row(Point(4.5, 5.9)) is False
    assert court.is_front_row(Point(4.5, 11.0)) is True


#attack zones
@pytest.mark.parametrize(
    "x, expected",
    [
        (0.0, AttackZone.LEFT),
        (2.9, AttackZone.LEFT),
        (3.0, AttackZone.MIDDLE),
        (5.9, AttackZone.MIDDLE),
        (6.0, AttackZone.RIGHT),
        (9.0, AttackZone.RIGHT),
    ],
)
def test_zone_of_near_side(court, x, expected):
    assert court.zone_of(Point(x, 7.0), NEAR) is expected


@pytest.mark.parametrize(
    "x, expected",
    [
        (0.0, AttackZone.RIGHT),
        (3.0, AttackZone.MIDDLE),
        (9.0, AttackZone.LEFT),
    ],
)
def test_zone_of_far_side_is_mirrored(court, x, expected):
    assert court.zone_of(Point(x, 11.0), FAR) is expected


def test_zone_of_clamps_positions_outside_the_side_lines(court):
    assert court.zone_of(Point(-2.0, 7.0), NEAR) is AttackZone.LEFT
    assert court.zone_of(Point(11.0, 7.0), NEAR) is AttackZone.RIGHT


#distance from a team's own left sideline

ZONES_FROM_LEFT = (AttackZone.LEFT, AttackZone.MIDDLE, AttackZone.RIGHT)
# Fractions of the way across a band; none on a band's edge, where the far
# side's banding and a floor of its distance round the opposite ways.
INSIDE_BAND = (0.1, 0.5, 0.9)


def _sideline_x(court, line):
    start, end = court.line_endpoints(line)
    assert start.x == end.x
    return start.x


def test_the_near_team_s_left_sideline_is_zero_from_its_left(court):
    x = _sideline_x(court, CourtLine.LEFT_SIDELINE)
    assert court.distance_from_team_left(Point(x, 4.0), NEAR) == pytest.approx(0.0)


def test_the_near_team_s_right_sideline_is_the_width_from_its_left(court):
    x = _sideline_x(court, CourtLine.RIGHT_SIDELINE)
    assert court.distance_from_team_left(Point(x, 4.0), NEAR) == pytest.approx(court.width)


def test_the_far_team_s_left_sideline_is_the_camera_s_right(court):
    """The far team faces the camera, so its left is at x = width."""
    x = _sideline_x(court, CourtLine.RIGHT_SIDELINE)
    assert court.distance_from_team_left(Point(x, 14.0), FAR) == pytest.approx(0.0)
    left = _sideline_x(court, CourtLine.LEFT_SIDELINE)
    assert court.distance_from_team_left(Point(left, 14.0), FAR) == pytest.approx(court.width)


@pytest.mark.parametrize("past", [0.4, 2.0])
def test_past_the_team_s_left_sideline_is_negative_not_clamped(court, past):
    assert court.distance_from_team_left(Point(-past, 4.0), NEAR) == pytest.approx(-past)
    assert court.distance_from_team_left(Point(court.width + past, 14.0), FAR) == pytest.approx(-past)


@pytest.mark.parametrize("past", [0.4, 2.0])
def test_past_the_team_s_right_sideline_is_more_than_the_width(court, past):
    assert court.distance_from_team_left(Point(court.width + past, 4.0), NEAR) == pytest.approx(
        court.width + past
    )
    assert court.distance_from_team_left(Point(-past, 14.0), FAR) == pytest.approx(court.width + past)


@pytest.mark.parametrize("x", [-1.0, 0.0, 2.2, 4.5, 8.1, 9.0, 10.5])
def test_the_two_sides_distances_are_mirror_images(court, x):
    """One point measured from both teams' lefts spans the whole width."""
    position = Point(x, 9.5)
    near = court.distance_from_team_left(position, NEAR)
    far = court.distance_from_team_left(position, FAR)
    assert near + far == pytest.approx(court.width)


@pytest.mark.parametrize("side", [NEAR, FAR])
def test_the_distance_from_the_left_ignores_depth(court, side):
    """Across the court only: the side is the team asked about, not the half
    the point stands in, and a point behind either baseline counts the same."""
    readings = {
        court.distance_from_team_left(Point(2.7, y), side)
        for y in (-3.0, 0.0, 4.0, court.net_y, 14.0, court.length + 3.0)
    }
    assert len(readings) == 1


@pytest.mark.parametrize("side", [NEAR, FAR])
@pytest.mark.parametrize("band", range(3))
@pytest.mark.parametrize("fraction", INSIDE_BAND)
def test_the_distance_falls_in_the_band_zone_of_names(court, side, band, fraction):
    """Inside the court, the band zone_of gives is the distance from the team's
    left divided by the zone width, rounded down, for both teams."""
    from_left = (band + fraction) * court.zone_width
    x = from_left if side is NEAR else court.width - from_left
    position = Point(x, 4.0 if side is NEAR else 14.0)
    distance = court.distance_from_team_left(position, side)
    assert distance == pytest.approx(from_left)
    assert ZONES_FROM_LEFT[int(distance // court.zone_width)] is court.zone_of(position, side)


def test_the_distance_follows_the_court_it_is_asked_of():
    """The far side mirrors about the court's own width, not 9 m."""
    narrow = CourtModel(width=6.0)
    assert narrow.distance_from_team_left(Point(1.0, 14.0), FAR) == pytest.approx(5.0)
    assert narrow.distance_from_team_left(Point(1.0, 4.0), NEAR) == pytest.approx(1.0)


#Rotation slots 


@pytest.mark.parametrize(
    "point, expected",
    [
        (Point(1.5, 7.5), 4),
        (Point(4.5, 7.5), 3),
        (Point(7.5, 7.5), 2),
        (Point(1.5, 3.0), 5),
        (Point(4.5, 3.0), 6),
        (Point(7.5, 3.0), 1),
    ],
)
def test_slot_at_near_side(court, point, expected):
    assert court.slot_at(point, NEAR) == expected


@pytest.mark.parametrize(
    "point, expected",
    [
        (Point(7.5, 10.5), 4),
        (Point(4.5, 10.5), 3),
        (Point(1.5, 10.5), 2),
        (Point(7.5, 15.0), 5),
        (Point(4.5, 15.0), 6),
        (Point(1.5, 15.0), 1),
    ],
)
def test_slot_at_far_side(court, point, expected):
    assert court.slot_at(point, FAR) == expected


@pytest.mark.parametrize("side", [NEAR, FAR])
@pytest.mark.parametrize("slot", range(1, SLOT_COUNT + 1))
def test_nominal_position_round_trips_through_slot_at(court, slot, side):
    assert court.slot_at(court.nominal_position(slot, side), side) == slot


@pytest.mark.parametrize("side", [NEAR, FAR])
@pytest.mark.parametrize("slot", range(1, SLOT_COUNT + 1))
def test_nominal_positions_are_inside_the_court(court, slot, side):
    assert court.is_in_bounds(court.nominal_position(slot, side))


@pytest.mark.parametrize("side", [NEAR, FAR])
def test_nominal_positions_sit_on_the_correct_side(court, side):
    for slot in range(1, SLOT_COUNT + 1):
        assert court.side_of(court.nominal_position(slot, side)) is side


def test_nominal_position_near_slot_four(court):
    point = court.nominal_position(4, NEAR)
    assert point.x == pytest.approx(1.5)
    assert point.y == pytest.approx(7.5)


def test_nominal_position_far_slot_four_is_mirrored(court):
    point = court.nominal_position(4, FAR)
    assert point.x == pytest.approx(7.5)
    assert point.y == pytest.approx(10.5)


@pytest.mark.parametrize("side", [NEAR, FAR])
@pytest.mark.parametrize("slot", range(1, SLOT_COUNT + 1))
def test_nominal_position_row_matches_the_slot(court, slot, side):
    point = court.nominal_position(slot, side)
    assert court.is_front_row(point) is (slot in FRONT_ROW_SLOTS)


@pytest.mark.parametrize("slot", [0, 7, -1, 1.5, "1", None])
def test_nominal_position_rejects_bad_slots(court, slot):
    with pytest.raises(ValueError):
        court.nominal_position(slot, NEAR)

@pytest.mark.parametrize(
    "slot, expected",
    [(1, 6), (6, 5), (5, 4), (4, 3), (3, 2), (2, 1)],
)
def test_rotate_is_clockwise(court, slot, expected):
    assert court.rotate(slot) == expected


@pytest.mark.parametrize("slot", range(1, SLOT_COUNT + 1))
def test_rotate_full_cycle_is_identity(court, slot):
    assert court.rotate(slot, SLOT_COUNT) == slot


def test_rotate_multiple_and_negative_steps(court):
    assert court.rotate(1, 2) == 5
    assert court.rotate(6, -1) == 1
    assert court.rotate(3, 7) == court.rotate(3, 1)


def test_rotate_rejects_bad_slots(court):
    with pytest.raises(ValueError):
        court.rotate(0)


@pytest.mark.parametrize("rotation", range(1, SLOT_COUNT + 1))
def test_setter_slot_is_the_rotation_index(court, rotation):
    assert court.setter_slot(rotation) == rotation


def test_front_row_setter_rotations(court):
    front = {r for r in range(1, SLOT_COUNT + 1) if court.is_front_row_setter(r)}
    assert front == set(FRONT_ROW_SLOTS)


def test_setter_slot_rejects_bad_rotations(court):
    with pytest.raises(ValueError):
        court.setter_slot(7)

def test_star_import_names_resolve():
    """__all__ is inert until something stars the module, so assert it directly."""
    import src.courtmodel as courtmodel

    for name in courtmodel.__all__:
        assert hasattr(courtmodel, name), name



# -- court lines (FR-4) -------------------------------------------------------


def test_cross_lines_are_ordered_from_the_camera():
    """A detector labels them by this order alone, before any homography."""
    assert CourtModel().cross_lines() == (
        CourtLine.NEAR_BASELINE,
        CourtLine.NEAR_ATTACK_LINE,
        CourtLine.CENTRE_LINE,
        CourtLine.FAR_ATTACK_LINE,
        CourtLine.FAR_BASELINE,
    )


def test_side_lines_are_ordered_from_the_cameras_left():
    assert CourtModel().side_lines() == (
        CourtLine.LEFT_SIDELINE,
        CourtLine.RIGHT_SIDELINE,
    )


def test_court_lines_is_every_line():
    court = CourtModel()
    assert set(court.court_lines()) == set(CourtLine)
    assert len(court.court_lines()) == 7


def test_cross_line_distances_increase_from_the_camera():
    court = CourtModel()
    distances = [court.line_distance(line) for line in court.cross_lines()]
    assert distances == sorted(distances)


def test_the_near_baseline_is_the_origin():
    assert CourtModel().line_distance(CourtLine.NEAR_BASELINE) == 0.0


def test_the_centre_line_is_at_the_net():
    court = CourtModel()
    assert court.line_distance(CourtLine.CENTRE_LINE) == court.net_y


def test_the_far_baseline_is_a_full_court_away():
    court = CourtModel()
    assert court.line_distance(CourtLine.FAR_BASELINE) == court.length


def test_attack_lines_sit_either_side_of_the_net():
    court = CourtModel()
    near = court.line_distance(CourtLine.NEAR_ATTACK_LINE)
    far = court.line_distance(CourtLine.FAR_ATTACK_LINE)
    assert court.net_y - near == pytest.approx(court.attack_line_distance)
    assert far - court.net_y == pytest.approx(court.attack_line_distance)


def test_a_sideline_has_no_distance_across_the_court():
    with pytest.raises(ValueError):
        CourtModel().line_distance(CourtLine.LEFT_SIDELINE)


def test_cross_line_endpoints_span_the_width():
    court = CourtModel()
    start, end = court.line_endpoints(CourtLine.CENTRE_LINE)
    assert (start.x, end.x) == (0.0, court.width)
    assert start.y == end.y == court.net_y


def test_side_line_endpoints_span_the_length():
    court = CourtModel()
    start, end = court.line_endpoints(CourtLine.RIGHT_SIDELINE)
    assert (start.y, end.y) == (0.0, court.length)
    assert start.x == end.x == court.width


def test_the_left_sideline_is_at_x_zero():
    """Low x is the camera's left, as the coordinate system declares."""
    start, _ = CourtModel().line_endpoints(CourtLine.LEFT_SIDELINE)
    assert start.x == 0.0


def test_the_four_corner_lines_bound_the_court():
    court = CourtModel()
    corners = [line for line in court.court_lines() if court.is_corner_line(line)]
    assert set(corners) == CORNER_LINES
    assert len(corners) == 4


def test_the_attack_and_centre_lines_are_not_corner_lines():
    court = CourtModel()
    for line in (
        CourtLine.NEAR_ATTACK_LINE,
        CourtLine.CENTRE_LINE,
        CourtLine.FAR_ATTACK_LINE,
    ):
        assert not court.is_corner_line(line)


def test_every_line_endpoint_is_in_bounds():
    court = CourtModel()
    for line in court.court_lines():
        for point in court.line_endpoints(line):
            assert court.is_in_bounds(point)

# -- the 5-1 lineup (FR-10 stage F) -------------------------------------------

ROTATIONS = range(1, SLOT_COUNT + 1)
HALF_ROUND = SLOT_COUNT // 2

# A 5-1 lineup sheet as a coach writes it, setter in position I and the rest in
# serving order: setter, outside, middle, opposite, outside, middle. With the
# libero in for the back-row middle, rotation 1 therefore stands like this.
# Stated from outside the code: reversing the lineup-to-slot direction swaps
# every outside with a middle and leaves the setter where it is, which no
# structural property below can see (CONTEXT.md section 11).
ROTATION_1_ROLES = {
    1: PlayerRole.SETTER,
    2: PlayerRole.OUTSIDE,
    3: PlayerRole.MIDDLE,
    4: PlayerRole.OPPOSITE,
    5: PlayerRole.OUTSIDE,
    6: PlayerRole.LIBERO,
}


def lineup_indices(role):
    return [index for index, held in enumerate(LINEUP_ROLES) if held is role]


def test_the_lineup_is_one_setter_one_opposite_two_outsides_and_two_middles():
    assert len(LINEUP_ROLES) == SLOT_COUNT
    assert Counter(LINEUP_ROLES) == Counter({
        PlayerRole.SETTER: 1, PlayerRole.OPPOSITE: 1,
        PlayerRole.OUTSIDE: 2, PlayerRole.MIDDLE: 2,
    })


def test_the_lineup_is_written_setter_first(court):
    assert court.lineup_roles() == LINEUP_ROLES
    assert court.lineup_roles()[0] is PlayerRole.SETTER


@pytest.mark.parametrize(
    "first, second",
    [(PlayerRole.SETTER, PlayerRole.OPPOSITE),
     (PlayerRole.OUTSIDE, PlayerRole.OUTSIDE),
     (PlayerRole.MIDDLE, PlayerRole.MIDDLE)],
    ids=["setter-opposite", "outsides", "middles"],
)
def test_paired_roles_sit_half_a_rotation_apart_in_the_lineup(first, second):
    a = lineup_indices(first)[0]
    b = lineup_indices(second)[-1]
    assert abs(a - b) == HALF_ROUND


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_setter_s_lineup_member_holds_the_rotation_s_slot(court, rotation):
    setter_index = lineup_indices(PlayerRole.SETTER)[0]
    assert court.slot_of_lineup_index(rotation, setter_index) == court.setter_slot(rotation)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_a_rotation_puts_each_lineup_member_in_a_different_slot(court, rotation):
    slots = {court.slot_of_lineup_index(rotation, i) for i in range(len(LINEUP_ROLES))}
    assert slots == set(ROTATIONS)


@pytest.mark.parametrize("rotation", ROTATIONS)
@pytest.mark.parametrize("index", range(SLOT_COUNT))
def test_the_lineup_rotates_together(court, rotation, index):
    """One rotation on, every member has moved one slot on with the setter."""
    after = court.rotate(court.setter_slot(rotation))
    assert court.slot_of_lineup_index(after, index) == court.rotate(
        court.slot_of_lineup_index(rotation, index)
    )


def test_the_lineup_maps_onto_rotation_1_as_a_lineup_sheet_is_written(court):
    assert court.roles_by_slot(1) == ROTATION_1_ROLES


@pytest.mark.parametrize("index", [-1, SLOT_COUNT])
def test_a_lineup_index_off_the_sheet_is_refused(court, index):
    with pytest.raises(ValueError, match=rf"lineup index must be 0-{SLOT_COUNT - 1}, got {index}"):
        court.slot_of_lineup_index(1, index)


@pytest.mark.parametrize("method", ["libero_slot", "roles_by_slot"])
@pytest.mark.parametrize("rotation", [0, SLOT_COUNT + 1, 1.5, None])
def test_a_rotation_that_is_not_a_slot_is_refused(court, method, rotation):
    with pytest.raises(ValueError, match=rf"rotation slot must be an integer 1-{SLOT_COUNT}"):
        getattr(court, method)(rotation)


def test_slot_of_lineup_index_refuses_a_rotation_that_is_not_a_slot(court):
    with pytest.raises(ValueError, match=rf"rotation slot must be an integer 1-{SLOT_COUNT}"):
        court.slot_of_lineup_index(SLOT_COUNT + 1, 0)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_libero_holds_the_back_row_middle_s_slot(court, rotation):
    middles = {court.slot_of_lineup_index(rotation, i) for i in lineup_indices(PlayerRole.MIDDLE)}
    libero = court.libero_slot(rotation)
    assert libero in middles
    assert libero in BACK_ROW_SLOTS
    assert (middles - {libero}) <= FRONT_ROW_SLOTS


@pytest.mark.parametrize("slot", sorted(BACK_ROW_SLOTS))
def test_a_back_row_libero_slot_leaves_two_rotations_half_a_round_apart(court, slot):
    candidates = court.candidate_rotations_for_libero_slot(slot)
    assert len(candidates) == 2
    first, second = candidates
    assert court.rotate(first, HALF_ROUND) == second
    rows = {court.is_front_row_setter(rotation) for rotation in candidates}
    assert rows == {True, False}


@pytest.mark.parametrize("slot", sorted(BACK_ROW_SLOTS))
def test_the_candidate_rotations_are_exactly_those_whose_libero_stands_there(court, slot):
    expected = tuple(r for r in ROTATIONS if court.libero_slot(r) == slot)
    assert court.candidate_rotations_for_libero_slot(slot) == expected


def test_a_libero_in_slot_6_means_the_setter_is_in_slot_1_or_slot_4(court):
    """CONTEXT.md section 6, checked by hand against CourtModel.rotate."""
    assert court.candidate_rotations_for_libero_slot(6) == (1, 4)


@pytest.mark.parametrize("slot", sorted(FRONT_ROW_SLOTS))
def test_a_front_row_libero_slot_leaves_no_rotation(court, slot):
    assert court.candidate_rotations_for_libero_slot(slot) == ()


def test_every_rotation_is_a_candidate_for_exactly_one_libero_slot(court):
    every = [r for slot in BACK_ROW_SLOTS for r in court.candidate_rotations_for_libero_slot(slot)]
    assert sorted(every) == list(ROTATIONS)


@pytest.mark.parametrize("slot", [0, SLOT_COUNT + 1, "1"])
def test_candidate_rotations_refuse_a_slot_that_is_not_one(court, slot):
    with pytest.raises(ValueError, match=rf"rotation slot must be an integer 1-{SLOT_COUNT}"):
        court.candidate_rotations_for_libero_slot(slot)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_roles_by_slot_fills_every_slot_once_with_the_libero_for_a_middle(court, rotation):
    roles = court.roles_by_slot(rotation)
    assert set(roles) == set(ROTATIONS)
    assert Counter(roles.values()) == Counter({
        PlayerRole.SETTER: 1, PlayerRole.OPPOSITE: 1, PlayerRole.OUTSIDE: 2,
        PlayerRole.MIDDLE: 1, PlayerRole.LIBERO: 1,
    })


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_roles_by_slot_puts_the_setter_in_the_rotation_s_slot_and_the_opposite_across(
    court, rotation
):
    roles = court.roles_by_slot(rotation)
    setter = court.setter_slot(rotation)
    assert roles[setter] is PlayerRole.SETTER
    assert roles[court.rotate(setter, HALF_ROUND)] is PlayerRole.OPPOSITE
    assert roles[court.libero_slot(rotation)] is PlayerRole.LIBERO


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_roles_by_slot_is_the_lineup_sheet_rotated(court, rotation):
    """Each rotation is rotation 1's sheet moved round with the setter.

    The libero does not travel with the sheet: it stands in for whichever middle
    is in the back row, so the comparison reads it as the middle it replaced.
    """
    def sheet(roles):
        return {s: PlayerRole.MIDDLE if r is PlayerRole.LIBERO else r for s, r in roles.items()}

    steps = court.setter_slot(rotation) - 1  # rotate() steps clockwise, slot 2 to 1
    roles = sheet(court.roles_by_slot(rotation))
    assert {court.rotate(slot, steps): role for slot, role in roles.items()} == sheet(
        ROTATION_1_ROLES
    )


# -- the setting zone (FR-10 stage E) -----------------------------------------


@pytest.mark.parametrize("side", [NEAR, FAR])
def test_the_setting_zone_is_on_its_own_side_its_distance_from_the_net(court, side):
    centre = court.setting_zone_centre(side)
    assert court.side_of(centre) is side
    assert court.distance_to_net(centre) == pytest.approx(court.setting_zone_net_distance)
    assert court.is_in_bounds(centre)
    assert court.is_front_row(centre)


@pytest.mark.parametrize("side", [NEAR, FAR])
def test_the_setting_zone_is_in_the_team_s_right_band(court, side):
    centre = court.setting_zone_centre(side)
    assert court.zone_of(centre, side) is AttackZone.RIGHT
    assert court.slot_at(centre, side) == 2


@pytest.mark.parametrize("side", [NEAR, FAR])
def test_the_setting_zone_is_centred_across_its_band(court, side):
    centre = court.setting_zone_centre(side)
    band_start = int(centre.x / court.zone_width) * court.zone_width
    assert centre.x - band_start == pytest.approx(court.zone_width / 2)


def test_the_far_setting_zone_is_the_near_one_turned_through_the_court_centre(court):
    near = court.setting_zone_centre(NEAR)
    far = court.setting_zone_centre(FAR)
    assert far.x == pytest.approx(court.width - near.x)
    assert far.y == pytest.approx(court.length - near.y)


def test_the_near_setting_zone_is_at_the_camera_s_right(court):
    """Low x is the near team's left (CONTEXT.md section 6), so its right is high x."""
    assert court.setting_zone_centre(NEAR).x > court.width / 2


@pytest.mark.parametrize("side", [NEAR, FAR])
def test_the_setting_zone_follows_the_court_it_is_asked_of(side):
    court = CourtModel(width=12.0, half_length=10.0, setting_zone_net_distance=2.5)
    centre = court.setting_zone_centre(side)
    assert court.distance_to_net(centre) == pytest.approx(court.setting_zone_net_distance)
    assert court.side_of(centre) is side
    assert court.zone_of(centre, side) is AttackZone.RIGHT
    assert court.slot_at(centre, side) == 2
    assert centre != CourtModel().setting_zone_centre(side)


# -- behind the baseline (FR-29) ----------------------------------------------
# Where a server stands. Every position is placed relative to the model's own
# baselines, at a distance STEP small enough to sit inside any free zone.

STEP = 0.01


def test_behind_the_near_baseline_is_below_zero(court):
    assert court.is_behind_baseline(Point(court.width / 2, -STEP), NEAR) is True
    assert court.is_behind_baseline(Point(court.width / 2, STEP), NEAR) is False


def test_behind_the_far_baseline_is_beyond_the_court_s_length(court):
    assert court.is_behind_baseline(Point(court.width / 2, court.length + STEP), FAR) is True
    assert court.is_behind_baseline(Point(court.width / 2, court.length - STEP), FAR) is False


@pytest.mark.parametrize("side", [NEAR, FAR])
def test_a_position_on_the_baseline_is_not_behind_it(court, side):
    on_line = 0.0 if side is NEAR else court.length
    assert court.is_behind_baseline(Point(court.width / 2, on_line), side) is False


def test_behind_one_baseline_is_not_behind_the_other(court):
    behind_near = Point(court.width / 2, -STEP)
    behind_far = Point(court.width / 2, court.length + STEP)
    assert court.is_behind_baseline(behind_near, FAR) is False
    assert court.is_behind_baseline(behind_far, NEAR) is False


@pytest.mark.parametrize("side", [NEAR, FAR])
def test_the_middle_of_the_court_is_behind_neither_baseline(court, side):
    assert court.is_behind_baseline(Point(court.width / 2, court.net_y), side) is False


@pytest.mark.parametrize("wide_of", ["left", "right"])
def test_behind_the_baseline_ignores_the_sidelines(court, wide_of):
    """A server may stand anywhere along the end line, even wide of the court."""
    x = -1.0 if wide_of == "left" else court.width + 1.0
    assert court.is_behind_baseline(Point(x, -STEP), NEAR) is True
    assert court.is_behind_baseline(Point(x, court.length + STEP), FAR) is True
    assert court.is_behind_baseline(Point(x, court.net_y), NEAR) is False


def test_behind_the_far_baseline_follows_the_court_it_is_asked_of():
    """The far baseline is ``length``, not a number of metres."""
    shorter = CourtModel(half_length=6.0)
    position = Point(4.5, shorter.length + STEP)
    assert shorter.is_behind_baseline(position, FAR) is True
    assert CourtModel().is_behind_baseline(position, FAR) is False


# -- distance behind the baseline (FR-29) -------------------------------------
# Metres beyond a side's own baseline: positive behind it, negative on the court
# side, zero on the line. DEPTH is an arbitrary distance, not a court dimension.

DEPTH = 1.75


@pytest.mark.parametrize("side", [NEAR, FAR])
def test_a_position_on_the_baseline_is_zero_metres_behind_it(court, side):
    on_line = 0.0 if side is NEAR else court.length
    assert court.distance_behind_baseline(Point(court.width / 2, on_line), side) == 0.0


def test_distance_behind_the_near_baseline_grows_towards_the_camera(court):
    assert court.distance_behind_baseline(Point(court.width / 2, -DEPTH), NEAR) == pytest.approx(DEPTH)


def test_distance_behind_the_far_baseline_grows_away_from_the_camera(court):
    position = Point(court.width / 2, court.length + DEPTH)
    assert court.distance_behind_baseline(position, FAR) == pytest.approx(DEPTH)


@pytest.mark.parametrize("side", [NEAR, FAR])
def test_a_position_on_the_court_side_is_a_negative_distance_behind(court, side):
    inside = DEPTH if side is NEAR else court.length - DEPTH
    assert court.distance_behind_baseline(Point(court.width / 2, inside), side) == pytest.approx(-DEPTH)


def test_behind_one_baseline_is_a_whole_court_in_front_of_the_other(court):
    """Each side is measured from its own baseline, never from the other's."""
    behind_near = Point(court.width / 2, -DEPTH)
    behind_far = Point(court.width / 2, court.length + DEPTH)
    assert court.distance_behind_baseline(behind_near, FAR) == pytest.approx(-(court.length + DEPTH))
    assert court.distance_behind_baseline(behind_far, NEAR) == pytest.approx(-(court.length + DEPTH))


@pytest.mark.parametrize("side", [NEAR, FAR])
def test_the_net_is_half_a_court_in_front_of_either_baseline(court, side):
    net = Point(court.width / 2, court.net_y)
    assert court.distance_behind_baseline(net, side) == pytest.approx(-court.half_length)


def test_distance_behind_the_baseline_ignores_x(court):
    """A server may stand wide of the sidelines; only depth matters."""
    for x in (-1.0, court.width / 2, court.width + 1.0):
        assert court.distance_behind_baseline(Point(x, court.length + DEPTH), FAR) == pytest.approx(DEPTH)


@pytest.mark.parametrize("side", [NEAR, FAR])
@pytest.mark.parametrize("offset", [-DEPTH, -0.01, 0.0, 0.01, DEPTH])
def test_distance_behind_agrees_in_sign_with_is_behind_baseline(court, side, offset):
    y = -offset if side is NEAR else court.length + offset
    position = Point(court.width / 2, y)
    assert court.is_behind_baseline(position, side) is (court.distance_behind_baseline(position, side) > 0)


def test_distance_behind_the_far_baseline_follows_the_court_it_is_asked_of():
    """The far baseline is ``length``, not a number of metres."""
    shorter = CourtModel(half_length=6.0)
    position = Point(4.5, shorter.length + DEPTH)
    assert shorter.distance_behind_baseline(position, FAR) == pytest.approx(DEPTH)
    assert CourtModel().distance_behind_baseline(position, FAR) == pytest.approx(
        shorter.length + DEPTH - CourtModel().length
    )
