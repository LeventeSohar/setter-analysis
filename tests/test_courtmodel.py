import pytest

from src.courtmodel.model import (
    BACK_ROW_SLOTS,
    CORNER_LINES,
    FRONT_ROW_SLOTS,
    SLOT_COUNT,
    AttackZone,
    CourtLine,
    CourtModel,
)

from src.dataset.schema import CourtSide, Point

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