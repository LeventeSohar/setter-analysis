"""
Hand-built 5-1 serve-receive fixtures.

Six datasets, one per rotational state, used to develop the RotationClassifier
serve-receive extension and SetterIdentifier without waiting for the computer
vision stages. Court positions come from CourtModel.nominal_position for the
across-court bands and slot arithmetic from CourtModel.rotate, so no rotation
rule and no court dimension is restated here.

This fixture exists because rotation_5_1.py cannot test what it needs to test.
There every player stands at its slot's nominal centre, which is a tidy
arrangement no team ever adopts and which every method of assigning slots gets
right. Serve receive is the arrangement that matters, and it is the one where
the cheap method fails.

Three things are deliberately built in.

1. The formation is legal under the overlap rule and illegal under a rank split.
   The rule is pairwise: slot 4 nearer the net than 5, 3 than 6, 2 than 1. It
   does not say the three front-row players are the three nearest the net, and
   at serve receive they are not, because a front-row outside hitter drops deep
   to pass. Here slot 1 stands shallower than slot 4, so splitting rows by rank
   puts slot 1 in the front row and slot 4 in the back row. rank_split_front_row
   returns what a rank split produces, so a test can assert it differs from
   FRONT_ROW_SLOTS rather than take this paragraph's word for it.

2. One player is already standing where the setter is going, and is NEARER the
   setting position than the setter ever gets. That is slot 2, the front-row
   player in the right band, whose formation position falls inside the setting
   zone without being moved there. The setter stops short of the zone centre,
   because a setter arrives at the setting position rather than on a surveyed
   point, so the decoy ends up the closest player to it. Ranking players by how
   near the setting zone they end up therefore picks the DECOY, and only ranking
   them by how far they travelled towards it picks the setter. The first version
   of this fixture had the setter land exactly on the zone centre, which let
   arrival get the right answer and quietly tested nothing.

   In the one state where the setter *is* in slot 2 there is no decoy and no
   movement: the setter already stands at the setting position, so no player's
   distance to it falls and convergence cannot decide. convergence_is_decisive
   reports that, so the stage's tests can assert it rather than discover it. That
   state is where the libero route has to carry the answer alone.

3. The libero is marked, in whichever slot the rules put it in. The libero
   replaces the back-row middle, and since the two middles are three slots apart
   exactly one of them is in the back row, so libero_slot resolves without a
   choice. Inverting it does not: candidate_rotations_for_libero_slot returns
   the TWO rotations consistent with a libero slot, because the libero could be
   standing in for either middle. The two are always three slots apart, which
   means one has a front-row setter and the other a back-row setter, and telling
   those apart is the job left for the movement comparison.

Roles and slots are written to the dataset. Schema 0.2.0 gave PlayerRole all six
court roles and gave Player a slot, so the fixture no longer has to hold five of
the six roles outside the file — which also means `Dataset.rotation()` answers on
these files, and a stage can be tested against the file rather than against this
module. Under 0.1.0 the files carried SETTER and OTHER only.

Jersey colour is not written either. The schema has no appearance field, and the
colour clustering that finds the libero on real footage has to be tested against
real pixels. This fixture gives the libero's identity, not its appearance.
"""

from __future__ import annotations

from pathlib import Path

from src.courtmodel.model import (
    BACK_ROW_SLOTS,
    FRONT_ROW_SLOTS,
    SLOT_COUNT,
    CourtModel,
)
from src.dataset.io import write_dataset
from src.dataset.schema import (
    Calibration,
    ClipMetadata,
    CourtSide,
    Dataset,
    Frame,
    Player,
    PlayerObservation,
    PlayerRole,
    Point,
    Size,
    Team,
)

# The synthetic image projection is shared with rotation_5_1 rather than
# restated, so the two fixtures describe the same imaginary camera and a test
# may compare them. A fixture importing a fixture is not the inter-stage import
# NFR-R6 forbids.
from tests.fixtures.rotation_5_1 import (
    bounding_box_for,
    image_to_court_transform,
)

FIXTURE_DIR = Path(__file__).resolve().parent / "data"
FILENAME_TEMPLATE = "serve_receive_5_1_setter_slot_{rotation}.json"

SOURCE_FILE = "synthetic:5-1-serve-receive-fixture"
RESOLUTION = Size(width=1280, height=720)
FRAME_RATE = 30.0
CALIBRATION_CONFIDENCE = 1.0

# Track identities in serve order, as a lineup sheet is written.
LINEUP_TRACK_IDS = (1, 2, 3, 4, 5, 6)

# The fixed 5-1 lineup order. Setter and opposite three apart, the two outsides
# three apart, the two middles three apart. Only the rotation offset varies
# between clips, which is what lets one identified player name all six.
EXPECTED_LINEUP_ROLES = (
    PlayerRole.SETTER,
    PlayerRole.OUTSIDE,
    PlayerRole.MIDDLE,
    PlayerRole.OPPOSITE,
    PlayerRole.OUTSIDE,
    PlayerRole.MIDDLE,
)

SETTER_LINEUP_INDEX = 0
OPPOSITE_LINEUP_INDEX = 3
MIDDLE_LINEUP_INDICES = (2, 5)

# Frames. 61 frames at 30 fps is just over two seconds, which is the span from
# serve contact to the set. Sampled every fifth frame: enough to see a
# trajectory, few enough that a fixture file stays readable.
FRAME_STRIDE = 5
LAST_FRAME_INDEX = 60
FRAME_INDICES = tuple(range(0, LAST_FRAME_INDEX + 1, FRAME_STRIDE))

# The serve-receive formation is held until the serve, so stage C's window finds
# a stationary arrangement at the start. The setter then moves, and holds the
# setting position before the set.
SERVE_WINDOW_LAST_FRAME = 10
APPROACH_LAST_FRAME = 45

# Distance from the net, in metres, for each slot at serve contact. A spread
# three-passer receive: the front-row middle and the right-side front hold the
# net, the two outsides and the libero sit deep.
#
# Legal: 4 (6.0) nearer than 5 (7.5), 3 (0.8) nearer than 6 (7.0),
#        2 (1.2) nearer than 1 (2.5).
# Not rank-separable: 1 (2.5) is shallower than 4 (6.0).
#
# formation_violations() checks the legality rather than trusting this comment,
# so these numbers cannot be edited into an illegal shape unnoticed.
SERVE_RECEIVE_NET_DISTANCE = {
    1: 2.5,
    2: 1.2,
    3: 0.8,
    4: 6.0,
    5: 7.5,
    6: 7.0,
}

# The slot whose formation position sits in the setting zone, and so stands
# where the setter is going. See point 2 in the module docstring.
DECOY_SLOT = 2

# The setting zone. Right band, close to the net, expressed through CourtModel's
# zone_width and net_y so it moves with the court rather than being a pair of
# coordinates. This is the one piece of sport geometry the fixture derives
# itself, and it moves onto CourtModel when SetterIdentifier is built (NFR-R5);
# keeping it in one function is what makes that move a one-line change.
SETTING_ZONE_NET_DISTANCE = 1.0

# How far short of the zone centre the setter stops. A setter arrives at the
# setting position, not at a point, and this is what makes the decoy the nearest
# player to the centre at the end of the clip. Larger than the decoy's own 0.2 m
# offset on purpose: see point 2 in the module docstring.
SETTER_ARRIVAL_OFFSET = 0.6


def setting_zone_centre(court: CourtModel) -> Point:
    """Return the point the setter sets from, in court metres, NEAR side.

    The right band for the near team is the band at high ``x``: the camera sits
    behind the near half, so the near team's right is the camera's right.
    """
    band = court.zone_count - 1
    return Point(
        x=(band + 0.5) * court.zone_width,
        y=court.net_y - SETTING_ZONE_NET_DISTANCE,
    )


def formation_position(court: CourtModel, slot: int) -> Point:
    """Return a slot's serve-receive position, in court metres, NEAR side.

    The across-court band comes from ``CourtModel.nominal_position`` so the
    left-to-right order inside each row is the model's and not this file's. Only
    the depth is replaced, which is the whole difference between a nominal
    arrangement and a serve-receive one.
    """
    nominal = court.nominal_position(slot, CourtSide.NEAR)
    return Point(x=nominal.x, y=court.net_y - SERVE_RECEIVE_NET_DISTANCE[slot])


def slot_of_lineup_index(court: CourtModel, rotation: int, lineup_index: int) -> int:
    """Return the slot one lineup member holds in a rotation.

    Identical to ``rotation_5_1.slot_of_lineup_index`` with the conventional
    setter index: the lineup rotates together, so every member sits a fixed
    number of steps from the setter.
    """
    return court.rotate(rotation, SETTER_LINEUP_INDEX - lineup_index)


def lineup_index_of_slot(court: CourtModel, rotation: int, slot: int) -> int:
    """Return which lineup member holds ``slot`` in a rotation."""
    for lineup_index in range(SLOT_COUNT):
        if slot_of_lineup_index(court, rotation, lineup_index) == slot:
            return lineup_index
    raise ValueError(f"no lineup member holds slot {slot!r} in rotation {rotation!r}")


def middle_slots(court: CourtModel, rotation: int) -> tuple[int, int]:
    """Return the slots held by the two middles, in lineup order."""
    return tuple(
        slot_of_lineup_index(court, rotation, index)
        for index in MIDDLE_LINEUP_INDICES
    )


def libero_slot(court: CourtModel, rotation: int) -> int:
    """Return the slot holding the libero.

    The libero replaces the back-row middle. The two middles are three slots
    apart and the front/back pairs are (1, 4), (2, 5) and (3, 6), so exactly one
    middle is in the back row and this resolves without a choice.
    """
    back = [slot for slot in middle_slots(court, rotation) if slot in BACK_ROW_SLOTS]
    if len(back) != 1:
        raise AssertionError(
            f"rotation {rotation} puts {len(back)} middles in the back row, "
            f"expected exactly one: middles at {middle_slots(court, rotation)}"
        )
    return back[0]


def candidate_rotations_for_libero_slot(court: CourtModel, slot: int) -> tuple[int, ...]:
    """Return every rotation whose libero stands in ``slot``.

    Two, always, and three apart: the libero could be standing in for either
    middle, and nothing about its appearance says which. One of the two has a
    front-row setter and the other a back-row setter, so this is what the
    movement comparison is left to decide between.
    """
    return tuple(
        rotation
        for rotation in range(1, SLOT_COUNT + 1)
        if libero_slot(court, rotation) == slot
    )


def rank_split_front_row(court: CourtModel) -> frozenset[int]:
    """Return the three slots a rank split calls the front row.

    Kept so a test can assert this differs from ``FRONT_ROW_SLOTS`` rather than
    take the module docstring's word for it. This is the behaviour the
    RotationClassifier serve-receive extension has to replace.
    """
    by_depth = sorted(SERVE_RECEIVE_NET_DISTANCE, key=SERVE_RECEIVE_NET_DISTANCE.get)
    return frozenset(by_depth[: len(FRONT_ROW_SLOTS)])


def formation_violations(court: CourtModel) -> tuple[str, ...]:
    """Return a description of every way the formation breaks the overlap rule.

    Empty means legal. Checked rather than asserted in a comment, because the
    formation's whole purpose is to be legal and rank-inseparable at once, and
    an edit that lost the first property would leave the fixture testing that a
    stage accepts an arrangement no referee would.
    """
    problems: list[str] = []
    front_row, back_row = court.slot_grid()

    for front, back in zip(front_row, back_row):
        front_depth = SERVE_RECEIVE_NET_DISTANCE[front]
        back_depth = SERVE_RECEIVE_NET_DISTANCE[back]
        if front_depth >= back_depth:
            problems.append(
                f"slot {front} is {front_depth} m from the net and slot {back} "
                f"is {back_depth} m, so the front-row player is not in front of "
                f"the back-row player it is paired with"
            )

    for row_name, row in (("front", front_row), ("back", back_row)):
        xs = [formation_position(court, slot).x for slot in row]
        for left, right, left_x, right_x in zip(row, row[1:], xs, xs[1:]):
            if left_x >= right_x:
                problems.append(
                    f"in the {row_name} row slot {left} is at x={left_x:.2f} and "
                    f"slot {right} at x={right_x:.2f}, so they are out of "
                    f"left-to-right order"
                )

    for slot, depth in SERVE_RECEIVE_NET_DISTANCE.items():
        if not 0.0 < depth <= court.half_length:
            problems.append(
                f"slot {slot} is {depth} m from the net, which is not inside "
                f"the near half"
            )

    return tuple(problems)


def target_position(court: CourtModel, rotation: int, slot: int) -> Point:
    """Return where a slot's player is standing by the time the set happens.

    Only the setter moves. Everyone else holding still is what makes the
    convergence signal unambiguous, and it is also what leaves the decoy
    standing in the setting zone rather than passing through it.

    The setter stops ``SETTER_ARRIVAL_OFFSET`` short of the zone centre, along
    the line she approaches on. A setter already inside that distance does not
    move at all, which is the case that makes convergence undecidable.
    """
    if slot != court.setter_slot(rotation):
        return formation_position(court, slot)

    start = formation_position(court, slot)
    zone = setting_zone_centre(court)
    dx, dy = start.x - zone.x, start.y - zone.y
    span = (dx * dx + dy * dy) ** 0.5
    if span <= SETTER_ARRIVAL_OFFSET:
        return start
    scale = SETTER_ARRIVAL_OFFSET / span
    return Point(x=zone.x + dx * scale, y=zone.y + dy * scale)


def convergence_is_decisive(court: CourtModel, rotation: int) -> bool:
    """Return whether any player's distance to the setting zone falls in a state.

    False in exactly the state whose setter starts at the setting position, where
    nobody approaches and the movement comparison has no signal to read. Exposed
    so SetterIdentifier's tests can assert which states each route resolves,
    instead of a comment claiming it.
    """
    setter_slot_number = court.setter_slot(rotation)
    start = formation_position(court, setter_slot_number)
    end = target_position(court, rotation, setter_slot_number)
    return (start.x, start.y) != (end.x, end.y)


def position_at_frame(court: CourtModel, rotation: int, slot: int, frame_index: int) -> Point:
    """Return a slot's player's position in one frame, in court metres.

    Held in formation through the serve window, moved at a constant rate to the
    target, then held again. A straight line is not how anyone runs, but the
    stage under test measures how far a player's distance to the setting zone
    falls and how long it stays low, and a straight line exercises both.
    """
    start = formation_position(court, slot)
    end = target_position(court, rotation, slot)

    if frame_index <= SERVE_WINDOW_LAST_FRAME:
        return start
    if frame_index >= APPROACH_LAST_FRAME:
        return end

    span = APPROACH_LAST_FRAME - SERVE_WINDOW_LAST_FRAME
    travelled = (frame_index - SERVE_WINDOW_LAST_FRAME) / span
    return Point(
        x=start.x + (end.x - start.x) * travelled,
        y=start.y + (end.y - start.y) * travelled,
    )


def build_serve_receive_dataset(rotation: int, court: CourtModel | None = None) -> Dataset:
    """Build the dataset for the serve-receive state with the setter in ``rotation``."""
    court = CourtModel() if court is None else court
    setter_slot = court.setter_slot(rotation)

    problems = formation_violations(court)
    if problems:
        raise AssertionError(
            "the serve-receive formation is not legal: " + "; ".join(problems)
        )

    frames = [
        Frame(index=index, timestamp=index / FRAME_RATE, ball_position=None)
        for index in FRAME_INDICES
    ]

    players: list[Player] = []
    observations: list[PlayerObservation] = []

    roles = expected_roles_by_slot(court, rotation)

    for lineup_index, track_id in enumerate(LINEUP_TRACK_IDS):
        slot = slot_of_lineup_index(court, rotation, lineup_index)
        players.append(
            Player(
                track_id=track_id,
                team=CourtSide.NEAR,
                slot=slot,
                role=roles[slot],
            )
        )
        for frame in frames:
            position = position_at_frame(court, rotation, slot, frame.index)
            observations.append(
                PlayerObservation(
                    frame_index=frame.index,
                    track_id=track_id,
                    bounding_box=bounding_box_for(position),
                    court_position=position,
                )
            )

    clip = ClipMetadata(
        id=f"fixture-5-1-serve-receive-setter-slot-{setter_slot}",
        source_file=SOURCE_FILE,
        duration=(LAST_FRAME_INDEX + 1) / FRAME_RATE,
        frame_rate=FRAME_RATE,
        resolution=RESOLUTION,
    )
    calibration = Calibration(
        transform=image_to_court_transform(),
        court_lines=[],
        confidence=CALIBRATION_CONFIDENCE,
    )
    teams = [
        Team(side=CourtSide.NEAR, is_analysed=True),
        Team(side=CourtSide.FAR, is_analysed=False),
    ]

    return Dataset(
        clip=clip,
        calibration=calibration,
        frames=frames,
        observations=observations,
        players=players,
        teams=teams,
    )


def expected_roles_by_slot(court: CourtModel, rotation: int) -> dict[int, PlayerRole]:
    """Return the role in every slot, which is what role derivation must produce.

    The whole of stage F in one expression: the lineup order mapped onto the
    slots by the offset. LIBERO replaces MIDDLE in the back-row middle's slot,
    because that is the player on court rather than the middle on the sheet.

    This is also what `build_serve_receive_dataset` writes into the file, so the
    fixture has exactly one definition of the expected roles and a test cannot
    accidentally compare the file against a second copy of the same arithmetic.
    """
    roles = {
        slot_of_lineup_index(court, rotation, index): EXPECTED_LINEUP_ROLES[index]
        for index in range(SLOT_COUNT)
    }
    roles[libero_slot(court, rotation)] = PlayerRole.LIBERO
    return roles


def expected_track_id_of_slot(court: CourtModel, rotation: int, slot: int) -> int:
    """Return the track standing in ``slot``, for asserting a slot assignment."""
    return LINEUP_TRACK_IDS[lineup_index_of_slot(court, rotation, slot)]


def fixture_path(rotation: int) -> Path:
    """Return the on-disk path of one state's dataset file."""
    return FIXTURE_DIR / FILENAME_TEMPLATE.format(rotation=rotation)


def write_all(directory: Path | None = None) -> list[Path]:
    """Write all six states and return the paths written."""
    target = FIXTURE_DIR if directory is None else Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for rotation in range(1, SLOT_COUNT + 1):
        path = target / FILENAME_TEMPLATE.format(rotation=rotation)
        write_dataset(build_serve_receive_dataset(rotation), path)
        written.append(path)
    return written


def main() -> int:
    """Regenerate the six fixture files and print what each one holds."""
    court = CourtModel()

    problems = formation_violations(court)
    if problems:
        for problem in problems:
            print(f"ILLEGAL FORMATION: {problem}")
        return 1

    rank_split = rank_split_front_row(court)
    print(f"front row by the rules:      {sorted(FRONT_ROW_SLOTS)}")
    print(f"front row by a rank split:   {sorted(rank_split)}")
    if rank_split == FRONT_ROW_SLOTS:
        print("  the formation is rank-separable, so it does not test the extension")
        return 1
    wrong = sorted(rank_split ^ FRONT_ROW_SLOTS)
    print(f"  a rank split misplaces slots {wrong}, which is the point")

    zone = setting_zone_centre(court)

    def distance_to_zone(point: Point) -> float:
        return ((point.x - zone.x) ** 2 + (point.y - zone.y) ** 2) ** 0.5

    for path in write_all():
        rotation = int(path.stem.rsplit("_", 1)[1])
        setter = court.setter_slot(rotation)
        row = "front" if court.is_front_row_setter(rotation) else "back"
        libero = libero_slot(court, rotation)
        candidates = candidate_rotations_for_libero_slot(court, libero)
        decoy = "none, the setter starts there" if setter == DECOY_SLOT else str(DECOY_SLOT)

        final = {
            slot: distance_to_zone(position_at_frame(court, rotation, slot, LAST_FRAME_INDEX))
            for slot in range(1, SLOT_COUNT + 1)
        }
        nearest = min(final, key=final.get)

        print(
            f"\nwrote {path.name}"
            f"\n  setter slot {setter} ({row} row), libero slot {libero}, decoy slot {decoy}"
            f"\n  libero slot {libero} is consistent with setter slots {list(candidates)}"
            f"\n  convergence decisive: {convergence_is_decisive(court, rotation)}"
            f"\n  nearest the setting zone at the end: slot {nearest} "
            f"({final[nearest]:.2f} m), setter at {final[setter]:.2f} m"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
