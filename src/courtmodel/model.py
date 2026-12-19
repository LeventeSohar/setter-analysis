"""
this file defines the geometry of the court sizes in volleyball

every court dimension, zone boundary and rotation rule is only in this file. no other module defiens them

Coordinate system
-----------------
All court positions are defined in meters as produced by CourtCalibration
 
 Origin is the court corner on the left of the camera
 x runs across the court from 0 to width increasing to the cameras right side
 y runs along the court from 0 to lenght increasing away from the camrea
 the net is at y == net_y. The near half is at y < net_y. The far half is y > net_y

 Sider are NEAR and FAR to match with the dataset schema


LEFT and RIGHT side
-------------------
AttackZone and rotation slots are expressed from the perspective of that teams side facing the net
The camera sits in the near half so what is on the left for the NEAR team is mirrored for the FAR team resulting in as right side. Every method that needs to resolve this takes a side argument

Rotation slots
--------------
Slots are numbered as according to official volleyball rules, 1 to 6 facing the net 

FAR team

1  6  5   FAR back row
2  3  4   FAR front row
-------   net
4  3  2   NEAR front row
5  6  1   NEAR back row

NEAR team

Rotation is clockwise: 1 -> 6 -> 5 -> 4 ...
"""


from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from src.dataset.schema import CourtSide, PlayerRole, Point

SLOT_COUNT = 6
FRONT_ROW_SLOTS = frozenset({2, 3, 4})
BACK_ROW_SLOTS = frozenset({1, 5, 6})

# Slot numbers indexed by band from the team's left, per row.
_FRONT_ROW_BY_BAND = (4, 3, 2)
_BACK_ROW_BY_BAND = (5, 6, 1)

# The fixed 5-1 lineup order, as a coach writes the lineup sheet. Setter and
# opposite three apart, the two outsides three apart, the two middles three
# apart. Only the rotation offset varies between clips, which is what lets one
# identified player name all six.
LINEUP_ROLES = (
    PlayerRole.SETTER,
    PlayerRole.OUTSIDE,
    PlayerRole.MIDDLE,
    PlayerRole.OPPOSITE,
    PlayerRole.OUTSIDE,
    PlayerRole.MIDDLE,
)

class CourtLine(Enum):
    """The painted lines of a volleyball court.

    Named rather than numbered because every later stage refers to them by
    role: CourtCalibration intersects the four corner lines for a homography,
    and a reader of the thesis should not have to decode an index.
    """

    NEAR_BASELINE = "NEAR_BASELINE"
    NEAR_ATTACK_LINE = "NEAR_ATTACK_LINE"
    CENTRE_LINE = "CENTRE_LINE"
    FAR_ATTACK_LINE = "FAR_ATTACK_LINE"
    FAR_BASELINE = "FAR_BASELINE"
    LEFT_SIDELINE = "LEFT_SIDELINE"
    RIGHT_SIDELINE = "RIGHT_SIDELINE"


# The lines that run across the court, ordered from the camera outwards. A
# detector working in image space can label them by this order alone, without
# a homography, because an end camera never reorders them.
CROSS_LINES = (
    CourtLine.NEAR_BASELINE,
    CourtLine.NEAR_ATTACK_LINE,
    CourtLine.CENTRE_LINE,
    CourtLine.FAR_ATTACK_LINE,
    CourtLine.FAR_BASELINE,
)

# The lines that run along the court, ordered from the camera's left.
SIDE_LINES = (CourtLine.LEFT_SIDELINE, CourtLine.RIGHT_SIDELINE)

# The four lines whose intersections are the court corners. These are the ones
# CourtCalibration needs; the rest are useful but not required.
CORNER_LINES = frozenset(
    {
        CourtLine.NEAR_BASELINE,
        CourtLine.FAR_BASELINE,
        CourtLine.LEFT_SIDELINE,
        CourtLine.RIGHT_SIDELINE,
    }
)


class AttackZone(Enum):
    LEFT = "LEFT"
    MIDDLE = "MIDDLE"
    RIGHT = "RIGHT"


def _clamp(value: float, low: float, high: float) -> float:
    """Return ``value`` restricted to the inclusive range ``[low, high]``."""
    return max(low, min(high, value))


@dataclass(frozen=True)
class CourtModel:
    width: float = 9.0
    half_length: float = 9.0
    attack_line_distance: float = 3.0
    zone_count: int = 3
    setting_zone_net_distance: float = 1.0

    @property
    def length(self) -> float:
        return self.half_length * 2.0

    @property
    def net_y(self) -> float:
        return self.half_length

    @property
    def zone_width(self) -> float:
        return self.width / self.zone_count

    #Containment and sides

    def is_in_bounds(self, position: Point) -> bool:
        return 0.0 <= position.x <= self.width and 0.0 <= position.y <= self.length

    def side_of(self, position: Point) -> Optional[CourtSide]:
        if position.y < self.net_y:
            return CourtSide.NEAR
        if position.y > self.net_y:
            return CourtSide.FAR
        return None

    def distance_to_net(self, position: Point) -> float:
        return abs(position.y - self.net_y)

    def is_behind_baseline(self, position: Point, side: CourtSide) -> bool:
        """Return whether a position lies beyond a side's own baseline.

        Where a server stands: behind the near baseline is ``y < 0``, behind the
        far one ``y > length``. A position on the line is not behind it.
        """
        if side is CourtSide.NEAR:
            return position.y < 0.0
        return position.y > self.length

    def distance_behind_baseline(self, position: Point, side: CourtSide) -> float:
        """Return how far a position lies beyond a side's own baseline, in metres.

        Negative on the court side of the line. Where a server takes off from.
        """
        if side is CourtSide.NEAR:
            return -position.y
        return position.y - self.length

    def is_front_row(self, position: Point) -> bool:
        return self.distance_to_net(position) <= self.attack_line_distance

    #Zones and slots 

    def zone_of(self, position: Point, side: CourtSide) -> AttackZone:
        band = self._band_from_team_left(position.x, side)
        return (AttackZone.LEFT, AttackZone.MIDDLE, AttackZone.RIGHT)[band]

    def distance_from_team_left(self, position: Point, side: CourtSide) -> float:
        """Return metres across the court from a side's own left sideline.

        The team's left faces the net: the camera's left for the near side,
        its right for the far side. Not clamped: past the left sideline is
        negative, past the right more than ``width``.
        """
        if side is CourtSide.NEAR:
            return position.x
        return self.width - position.x

    def slot_at(self, position: Point, side: CourtSide) -> int:
        band = self._band_from_team_left(position.x, side)
        row = _FRONT_ROW_BY_BAND if self.is_front_row(position) else _BACK_ROW_BY_BAND
        return row[band]
    
    def slot_grid(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """return the slot layout as the front row then the back row.
        each row runs left to right from the teams perspective facing the net"""
        return (_FRONT_ROW_BY_BAND, _BACK_ROW_BY_BAND)

    def nominal_position(self, slot: int, side: CourtSide) -> Point:
        band = self._band_of_slot(slot)
        camera_band = band if side is CourtSide.NEAR else self.zone_count - 1 - band
        x = (camera_band + 0.5) * self.zone_width

        if slot in FRONT_ROW_SLOTS:
            offset = self.attack_line_distance / 2.0
        else:
            offset = (self.half_length + self.attack_line_distance) / 2.0
        y = self.net_y - offset if side is CourtSide.NEAR else self.net_y + offset

        return Point(x=x, y=y)

        #Court lines

    def cross_lines(self) -> tuple[CourtLine, ...]:
        """Return the lines running across the court, ordered from the camera.

        An end camera behind the near baseline sees these in this order and
        never reorders them, which is what lets a detector label them from
        image position alone, before any homography exists.
        """
        return CROSS_LINES

    def side_lines(self) -> tuple[CourtLine, ...]:
        """Return the lines running along the court, ordered from the camera's left."""
        return SIDE_LINES

    def court_lines(self) -> tuple[CourtLine, ...]:
        """Return every painted line, cross lines first then side lines."""
        return CROSS_LINES + SIDE_LINES

    def is_corner_line(self, line: CourtLine) -> bool:
        """Return whether this line bounds the court, and so forms a corner."""
        return line in CORNER_LINES

    def line_endpoints(self, line: CourtLine) -> tuple[Point, Point]:
        """Return a line's two ends in court metres."""
        if line in SIDE_LINES:
            x = 0.0 if line is CourtLine.LEFT_SIDELINE else self.width
            return (Point(x=x, y=0.0), Point(x=x, y=self.length))
        y = self.line_distance(line)
        return (Point(x=0.0, y=y), Point(x=self.width, y=y))

    def line_distance(self, line: CourtLine) -> float:
        """Return a cross line's distance in metres from the near baseline."""
        distances = {
            CourtLine.NEAR_BASELINE: 0.0,
            CourtLine.NEAR_ATTACK_LINE: self.net_y - self.attack_line_distance,
            CourtLine.CENTRE_LINE: self.net_y,
            CourtLine.FAR_ATTACK_LINE: self.net_y + self.attack_line_distance,
            CourtLine.FAR_BASELINE: self.length,
        }
        if line not in distances:
            raise ValueError(f"{line} does not run across the court")
        return distances[line]


    # -- Rotation rules -------------------------------------------------------

    def rotate(self, slot: int, steps: int = 1) -> int:
        self._check_slot(slot)
        return (slot - 1 - steps) % SLOT_COUNT + 1

    def setter_slot(self, rotation: int) -> int:
        self._check_slot(rotation)
        return rotation

    def is_front_row_setter(self, rotation: int) -> bool:
        return self.setter_slot(rotation) in FRONT_ROW_SLOTS

    def setting_zone_centre(self, side: CourtSide) -> Point:
        """Return the point a side's setter sets from, in court metres.

        The centre of the team's right band, ``setting_zone_net_distance`` from
        the net. The team's right is the camera's right for the near side and
        the camera's left for the far side, which is why the side is asked for.
        """
        right = self.zone_count - 1
        camera_band = right if side is CourtSide.NEAR else self.zone_count - 1 - right
        x = (camera_band + 0.5) * self.zone_width
        if side is CourtSide.NEAR:
            return Point(x=x, y=self.net_y - self.setting_zone_net_distance)
        return Point(x=x, y=self.net_y + self.setting_zone_net_distance)

    # -- The 5-1 lineup -------------------------------------------------------

    def lineup_roles(self) -> tuple[PlayerRole, ...]:
        """Return the 5-1 lineup order, setter first, as a lineup sheet is written."""
        return LINEUP_ROLES

    def slot_of_lineup_index(self, rotation: int, lineup_index: int) -> int:
        """Return the slot one lineup member holds in a rotation.

        The lineup rotates together, so every member sits a fixed number of
        steps from the setter, whose slot is the rotation.
        """
        if not 0 <= lineup_index < len(LINEUP_ROLES):
            raise ValueError(
                f"lineup index must be 0-{len(LINEUP_ROLES) - 1}, got {lineup_index!r}"
            )
        setter_index = LINEUP_ROLES.index(PlayerRole.SETTER)
        return self.rotate(self.setter_slot(rotation), setter_index - lineup_index)

    def libero_slot(self, rotation: int) -> int:
        """Return the slot the libero holds in a rotation.

        The libero replaces the back-row middle. The two middles are three slots
        apart and the front/back pairs are (1, 4), (2, 5) and (3, 6), so exactly
        one middle is in the back row and this resolves without a choice.
        """
        middles = [
            self.slot_of_lineup_index(rotation, index)
            for index, role in enumerate(LINEUP_ROLES)
            if role is PlayerRole.MIDDLE
        ]
        back = [slot for slot in middles if slot in BACK_ROW_SLOTS]
        if len(back) != 1:
            raise AssertionError(
                f"rotation {rotation} puts {len(back)} middles in the back row, "
                f"expected exactly one: middles at {middles}"
            )
        return back[0]

    def candidate_rotations_for_libero_slot(self, slot: int) -> tuple[int, ...]:
        """Return every rotation whose libero stands in ``slot``.

        Two for a back-row slot, three apart, because the libero could be
        standing in for either middle; one has a front-row setter and the other a
        back-row setter. None for a front-row slot, where the libero may not be.
        """
        self._check_slot(slot)
        return tuple(
            rotation
            for rotation in range(1, SLOT_COUNT + 1)
            if self.libero_slot(rotation) == slot
        )

    def roles_by_slot(self, rotation: int) -> dict[int, PlayerRole]:
        """Return the role in every slot of a rotation, the libero included.

        The lineup order mapped onto the slots by the offset, with LIBERO in the
        back-row middle's slot: that is the player on court, not the middle on
        the sheet. All six roles are derived, never looked up — there is no
        roster.
        """
        roles = {
            self.slot_of_lineup_index(rotation, index): role
            for index, role in enumerate(LINEUP_ROLES)
        }
        roles[self.libero_slot(rotation)] = PlayerRole.LIBERO
        return roles

    # -- Internals ------------------------------------------------------------

    def _band_from_team_left(self, x: float, side: CourtSide) -> int:
        """Return the across-court band index, 0 at the team's left."""
        clamped = _clamp(x, 0.0, self.width)
        camera_band = min(int(clamped / self.zone_width), self.zone_count - 1)
        if side is CourtSide.NEAR:
            return camera_band
        return self.zone_count - 1 - camera_band

    def _band_of_slot(self, slot: int) -> int:
        """Return the band index, 0 at the team's left, holding ``slot``."""
        self._check_slot(slot)
        row = _FRONT_ROW_BY_BAND if slot in FRONT_ROW_SLOTS else _BACK_ROW_BY_BAND
        return row.index(slot)

    @staticmethod
    def _check_slot(slot: int) -> None:
        """Raise ``ValueError`` unless ``slot`` is a rotation slot 1-6."""
        if not isinstance(slot, int) or not 1 <= slot <= SLOT_COUNT:
            raise ValueError(f"rotation slot must be an integer 1-{SLOT_COUNT}, got {slot!r}")


def main() -> int:
    """Print the court geometry this module defines. Entry point for the CLI."""
    court = CourtModel()
    print(f"court: {court.width:.1f} m wide x {court.length:.1f} m long")
    print(f"net at y = {court.net_y:.1f} m, attack lines at "
          f"y = {court.net_y - court.attack_line_distance:.1f} m and "
          f"y = {court.net_y + court.attack_line_distance:.1f} m")
    print(f"attack zones: {court.zone_count} bands of {court.zone_width:.1f} m")
    for side in (CourtSide.NEAR, CourtSide.FAR):
        print(f"\n{side.value} side - nominal slot centres (x, y in metres):")
        for slot in range(1, SLOT_COUNT + 1):
            point = court.nominal_position(slot, side)
            row = "front" if slot in FRONT_ROW_SLOTS else "back"
            zone = court.zone_of(point, side).value
            print(f"  slot {slot}: ({point.x:.2f}, {point.y:.2f})  {row:5s}  {zone}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())