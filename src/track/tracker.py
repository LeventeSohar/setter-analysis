"""
Player tracking (FR-5).

Joins FR-2's per-frame detections into tracks: one identity per player, held
from frame to frame, with every observation keeping the court position FR-2
computed. Section 13's stage A.

The unit of association: box heights, not metres
------------------------------------------------
Every comparison *between* players is made in court metres, and that is what a
track's observations carry. Matching a player to himself one frame later is a
different operation, and metres are the wrong unit for it: a player who leaves
the floor is off the plane the homography maps, so a jump throws his projected
feet several metres up the court in a fraction of a second, where a sprint moves
them a fraction of a metre per frame.

Box heights survive that. A player's box height and his pixel displacement both
scale as one over his distance from the camera, so a displacement divided by box
height means the same thing at both ends of the court — and a jump, measured in
it, is about as large as a few frames of running rather than a teleport. So the
gate and the cost are both in box heights per second.

Matching against where the motion says the player will be
---------------------------------------------------------
Box heights fix a jump's size but not its direction. This camera compresses
depth several times against lateral distance, so a jumper's box rises toward a
teammate standing metres further up the court. Two players doing different
things — one rising, one standing — are told apart by matching each track
against where its own recent motion predicts it, not against where it was last
seen. The prediction is constant velocity of the box centre, clamped to the
gate, so a velocity read off a clipped box cannot aim a track somewhere it could
never reach.

The assignment is optimal (``assignment.solve_assignment``), never greedy: two
players crossing produce frames where the cheapest single pair is the wrong one.

Confirmed tracks are matched before tentative ones
--------------------------------------------------
Decided by the developer 2026-12-15, the matching cascade of DeepSORT and
ByteTrack: each frame the confirmed tracks are assigned first, optimally among
themselves, and the tentative tracks then optimally among the detections left.
On rally_0001 the server's arm-raised reading at take-off (frame 121) is
refused on colour and opens a track; the frame after, that track, predicted in
place, cost less than his own, whose prediction still carried the jump, took
him, and his track died. A tentative track is therefore never a competitor of a
confirmed one, for the margin or for the colour-refusal count.

Colour refuses a match; it never prices one
-------------------------------------------
Motion alone swaps identities where near and far players overlap at the net:
their boxes coincide in the image while their feet are metres apart, and on
rally_0001 about ten of 31 tracks began in one team's jersey and ended in the
other's. Every detection therefore carries its torso colour
(``appearance.TorsoColour``), and each track keeps a reference colour, the
per-axis median of every colour it has been matched with. A pair whose colour
lies further than ``track.max_colour_distance`` from the track's reference is
forbidden, exactly as one out of motion reach is. The cost stays motion alone:
a weight trading box heights against colour units would be a threshold with no
measurement behind it, and a gate needs none.

A gate also fails the right way. A colour read through an overlapping body can
refuse a genuine match, which leaves a gap, and a long enough gap closes the
track: a visible break, where a swap is silent.

Continuations extend a track; they never start one
--------------------------------------------------
FR-2 returns, apart from its detections, boxes cut off by a board behind the
far baseline: on rally_0011 the airborne server's box ends at the board's top
edge, among seated spectators whose boxes end on the same row. One frame cannot
tell them apart; a track can. So after a frame's detections are matched, a
live track still unmatched in that frame may take one of the frame's
continuations, through the same reach and colour gates and the same optimal
assignment, provided it is confirmed and its last detection stood behind the far
baseline: a person the board cuts off was behind it when last seen whole. A
tentative track is not yet one; on rally_0011 the server's arm-raised frame,
refused on colour, opened one that sat nearer his continuations, took them all
and was discarded with them. A continuation left over
is discarded, and none starts a track. A track closes
``track.max_missing_seconds`` after its last detection, not its last
continuation, so a continuation carries a track and never keeps one alive.

The server's colour is also matched against his team's
--------------------------------------------------------
Decided by the developer 2026-12-14: the server wears his team's jersey and
stands a little behind the far baseline. His torso band reads differently
standing, airborne and with his arm raised — on rally_0011 (-6, 18), then
(-11, 44) to (-8, 47), 24-31 from his own reference — so his track broke at
take-off. So for a track whose last detection stood behind the far baseline, a
box is colour-legal within ``track.max_colour_distance`` of either the track's
reference or the far half's colour: the per-axis median of every detection
standing between the net and the far baseline, (-5, 30) on rally_0011, against
which every server box from frame 98 to 147 lies within 20 except the two with
the arm raised (35-36). This is a pooled colour of a half, not a team: teams
stay FR-8's. It widens the match for anyone last detected behind the far
baseline, not only the server — a retriever or official standing there gets it
too — because nothing earlier than FR-8 knows who serves.

Both continuation rules were learnt the hard way on rally_0011. Without them 38 tracks took
5263 continuations, none of them last seen behind the far baseline: a track
missing a few frames reaches a seated spectator's cut-off box, and a spectator,
being one in every frame, then kept it alive to the end of the clip. The
libero's track took 302, and FR-8's far-team colour moved from (-5, 31) to
(-1, -5).

A continuation's colour does not enter the track's reference: its torso band
reads shoulders and head, and letting it in would walk the reference, the slow
swap the reference exists to prevent. Its court position is the board's edge,
not a foot, and its observation is flagged ``continuation``.

What it deliberately does not do
--------------------------------
It does not assign teams or sides; that is FR-8, which clusters the same colours
FR-5 only compares. It does not re-identify a player across a death: a track
unseen for longer than ``track.max_missing_seconds`` is closed, and a
reappearance is a new identity. It never fills a gap:
an interpolated observation cannot be told from a real one. It does not correct
a jumping player's court position; the observation keeps what FR-2 projected,
so the jump stays visible in the data rather than corrupting the identity. And it
does not act on its own confidence: deciding what is trustworthy enough is the
runner's (FR-21).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median
from typing import Any, Mapping, Optional, Protocol, Sequence

from src.courtmodel.model import CourtModel
from src.dataset.schema import CourtSide, Point, Rect
from src.track.assignment import solve_assignment

CONFIG_KEY_MAX_SPEED = "track.max_speed_box_heights_per_second"
CONFIG_KEY_MIN_CONFIRM = "track.min_confirm_observations"
CONFIG_KEY_MAX_MISSING = "track.max_missing_seconds"
CONFIG_KEY_MAX_COLOUR = "track.max_colour_distance"


class TrackError(Exception):
    """Raised when the stage cannot run at all, not when it finds nothing."""


class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""

    def get(self, key: str) -> Any:
        """Return the value for a dotted config key."""
        ...


class DetectionLike(Protocol):
    """The only part of a detection this stage uses.

    FR-2's ``Detection`` supplies the first three with no conversion and no
    import (NFR-R6). ``appearance`` is not FR-2's: the composition root measures
    it with ``appearance.TorsoColour`` from the frame FR-2 detected in.
    """

    @property
    def frame_index(self) -> int:
        """Return the frame the person was found in."""
        ...

    @property
    def box(self) -> Rect:
        """Return the person's bounding box, in image pixels."""
        ...

    @property
    def court_position(self) -> Point:
        """Return the person's feet in court metres."""
        ...

    @property
    def appearance(self) -> Sequence[float]:
        """Return the person's torso colour, compared by straight-line distance."""
        ...


@dataclass(frozen=True)
class TrackedObservation:
    """One player, in one frame: where the box was, where the feet stood, and
    the torso colour the match was checked against.

    ``continuation`` marks a box FR-2 found cut off by an occluding edge: its
    court position is the edge, not the feet.
    """

    frame_index: int
    timestamp: float
    box: Rect
    court_position: Point
    appearance: tuple[float, ...]
    continuation: bool = False

    @property
    def centre(self) -> Point:
        """Return the box centre in pixels, which is the point matched on.

        Bottom-centre is what is projected to metres, because the feet are what
        touch the plane. The centre is what is matched, because it moves with
        the whole body and a raised foot does not drag it.
        """
        return Point(x=self.box.x + self.box.width / 2.0, y=self.box.y + self.box.height / 2.0)


@dataclass(frozen=True)
class Track:
    """One identity across the clip: every frame a player was matched in.

    Frames with no observation are absent, never filled. A gap is evidence and
    an interpolated point would hide it.
    """

    track_id: int
    observations: tuple[TrackedObservation, ...]

    @property
    def first_frame(self) -> int:
        """Return the frame the track was first seen in."""
        return self.observations[0].frame_index

    @property
    def last_frame(self) -> int:
        """Return the frame the track was last seen in."""
        return self.observations[-1].frame_index

    def court_positions(self) -> tuple[Point, ...]:
        """Return the track's court positions in metres, in frame order."""
        return tuple(observation.court_position for observation in self.observations)

    def reference_position(
        self, start_frame: Optional[int] = None, end_frame: Optional[int] = None
    ) -> Optional[Point]:
        """Return the per-axis median court position over ``[start, end)``.

        The median absorbs a bad frame — a jump, a clipped box — without letting
        it move the player. Either bound may be omitted. ``None`` when the track
        has no observation inside the window.
        """
        inside = [
            observation.court_position
            for observation in self.observations
            if (start_frame is None or observation.frame_index >= start_frame)
            and (end_frame is None or observation.frame_index < end_frame)
        ]
        if not inside:
            return None
        return Point(
            x=float(median(point.x for point in inside)),
            y=float(median(point.y for point in inside)),
        )


@dataclass(frozen=True)
class TrackingResult:
    """The confirmed tracks, and an account of everything else.

    Both the worst and the median match margin are reported: one close pass in a
    long clip and ambiguity throughout look identical in a single number.
    """

    tracks: tuple[Track, ...] = ()
    frame_count: int = 0
    detection_count: int = 0
    empty_frames: int = 0
    discarded_tracks: int = 0
    discarded_observations: int = 0
    closed_stale: int = 0
    colour_refusals: int = 0
    continuations_used: int = 0
    worst_margin: float = 0.0
    worst_margin_frame: Optional[int] = None
    median_margin: float = 0.0
    confidence: float = 0.0
    notes: tuple[str, ...] = ()

    def track(self, track_id: int) -> Optional[Track]:
        """Return the track with this id, or None."""
        for track in self.tracks:
            if track.track_id == track_id:
                return track
        return None

    def tracks_in_frame(self, frame_index: int) -> tuple[Track, ...]:
        """Return every track holding an observation in one frame."""
        return tuple(
            track
            for track in self.tracks
            if any(observation.frame_index == frame_index for observation in track.observations)
        )


class _Building:
    """A track while the stage is still running: mutable, possibly unconfirmed."""

    def __init__(self, observation: TrackedObservation) -> None:
        self.observations = [observation]
        self.track_id: Optional[int] = None

    @property
    def last(self) -> TrackedObservation:
        """Return the most recent observation."""
        return self.observations[-1]

    @property
    def last_detected(self) -> TrackedObservation:
        """Return the most recent observation that was a detection.

        A track always starts from a detection, so there is one.
        """
        return next(o for o in reversed(self.observations) if not o.continuation)

    def detected(self) -> int:
        """Return how many observations were detections, not continuations.

        What confirms a track: continuations extend one and never make one.
        """
        return sum(1 for observation in self.observations if not observation.continuation)

    def reference_colour(self) -> tuple[float, ...]:
        """Return the per-axis median of every colour this track was matched with.

        Over the whole track, not a recent window: a window would let a run of
        readings through an overlapping body walk the reference toward the
        other team, which is the swap again, only slower. Continuations are left
        out for the same reason; a track always starts from a detection, so
        there is one to take the median of.
        """
        whole = [o for o in self.observations if not o.continuation]
        return tuple(
            float(median(observation.appearance[axis] for observation in whole))
            for axis in range(len(whole[0].appearance))
        )


class PlayerTracker:
    """Join per-frame detections into one track per player (FR-5)."""

    def __init__(self, config: ConfigLike, court: Optional[CourtModel] = None) -> None:
        """Read and validate every threshold, so an unset key fails here."""
        self._court = CourtModel() if court is None else court
        self._max_speed = self._read_number(config, CONFIG_KEY_MAX_SPEED)
        self._max_missing = self._read_number(config, CONFIG_KEY_MAX_MISSING)
        self._min_confirm = self._read_count(config, CONFIG_KEY_MIN_CONFIRM)
        self._max_colour = self._read_number(config, CONFIG_KEY_MAX_COLOUR)

    @property
    def max_colour_distance(self) -> float:
        """Return how far a detection's colour may lie from a track's reference."""
        return self._max_colour

    @property
    def max_speed(self) -> float:
        """Return the fastest a player may move, in box heights per second."""
        return self._max_speed

    @property
    def max_missing_seconds(self) -> float:
        """Return how long a track may go unseen before it is closed."""
        return self._max_missing

    @property
    def min_confirm_observations(self) -> int:
        """Return how many observations make a track real rather than noise."""
        return self._min_confirm

    def track(
        self,
        detections: Sequence[DetectionLike],
        timestamps: Mapping[int, float],
        continuations: Sequence[DetectionLike] = (),
    ) -> TrackingResult:
        """Join detections into tracks.

        ``timestamps`` maps every frame index to its time in seconds, and it is
        what defines the frames: a frame where nobody was found is evidence about
        the tracks expected in it, so the frame list cannot come from the
        detections. Taking times rather than a frame rate also keeps the stage
        right on variable-frame-rate footage.

        Raises ``TrackError`` only for wiring faults: no frames, times that do
        not increase with the frame index, a detection in a frame with no time,
        a box with no height, or colours that are empty, not finite, or not all
        the same length. Footage in which nobody is tracked comes back as an
        empty result with a note.

        ``continuations`` are FR-2's boxes cut off by an occluding edge. Each
        may only extend a live track left unmatched in its frame, and is
        validated as a detection is.
        """
        frames = self._validate(list(detections) + list(continuations), timestamps)

        by_frame: dict[int, list[DetectionLike]] = {index: [] for index, _ in frames}
        for detection in detections:
            by_frame[detection.frame_index].append(detection)
        far_colour = self._half_colour(detections)
        cut_by_frame: dict[int, list[DetectionLike]] = {index: [] for index, _ in frames}
        for continuation in continuations:
            cut_by_frame[continuation.frame_index].append(continuation)
        continuations_used = 0

        live: list[_Building] = []
        finished: list[_Building] = []
        margins: list[tuple[float, int]] = []
        closed_stale = 0
        colour_refusals = 0
        empty_frames = 0
        next_id = 1

        for frame_index, time in frames:
            # Stale tracks close BEFORE matching. The gate grows with the time
            # since a track was last seen, so a track left open across a long gap
            # is allowed a step several box heights wide and adopts a stranger.
            still_live = []
            for building in live:
                if time - building.last_detected.timestamp > self._max_missing:
                    finished.append(building)
                    closed_stale += 1
                else:
                    still_live.append(building)
            live = still_live

            found = [
                TrackedObservation(
                    frame_index=frame_index,
                    timestamp=time,
                    box=detection.box,
                    court_position=detection.court_position,
                    appearance=tuple(float(value) for value in detection.appearance),
                )
                for detection in by_frame[frame_index]
            ]
            if not found:
                empty_frames += 1
                taken, cut_margins, refused = self._extend(
                    live, cut_by_frame[frame_index], frame_index, time, far_colour
                )
                continuations_used += taken
                margins.extend((margin, frame_index) for margin in cut_margins)
                colour_refusals += refused
                continue

            # Confirmed tracks are matched first and tentative ones take what
            # is left, so a track opened on one refused frame can never win a
            # player back from the track that was following him. On rally_0001
            # the server's arm-raised reading at take-off (frame 121) is refused on colour,
            # opens a track, and the frame after, that track — predicted in
            # place — beat his own, whose prediction still carried the jump.
            matched_detections: set[int] = set()
            for tier in (
                [b for b in live if b.track_id is not None],
                [b for b in live if b.track_id is None],
            ):
                left = [column for column in range(len(found)) if column not in matched_detections]
                matches, frame_margins, refused = self._match(
                    tier, [found[column] for column in left], time, far_colour
                )
                margins.extend((margin, frame_index) for margin in frame_margins)
                colour_refusals += refused
                promoted = []
                for row, column in matches:
                    building = tier[row]
                    building.observations.append(found[left[column]])
                    matched_detections.add(left[column])
                    if building.track_id is None and building.detected() >= self._min_confirm:
                        promoted.append(building)
                # Ids are handed out after the tier, in match order as before.
                for building in promoted:
                    building.track_id = next_id
                    next_id += 1

            # Continuations go only to tracks this frame's detections left
            # unmatched, and before new tracks are opened, so a new track is
            # never offered one.
            taken, cut_margins, refused = self._extend(
                live, cut_by_frame[frame_index], frame_index, time, far_colour
            )
            continuations_used += taken
            margins.extend((margin, frame_index) for margin in cut_margins)
            colour_refusals += refused

            for column, observation in enumerate(found):
                if column in matched_detections:
                    continue
                building = _Building(observation)
                if self._min_confirm <= len(building.observations):
                    building.track_id = next_id
                    next_id += 1
                live.append(building)

        finished.extend(live)

        confirmed = sorted(
            (building for building in finished if building.track_id is not None),
            key=lambda building: building.track_id,
        )
        discarded = [building for building in finished if building.track_id is None]
        tracks = tuple(
            Track(track_id=building.track_id, observations=tuple(building.observations))
            for building in confirmed
            if building.track_id is not None
        )

        worst, worst_frame, middle = self._summarise(margins)
        confidence = worst if tracks else 0.0
        return TrackingResult(
            tracks=tracks,
            frame_count=len(frames),
            detection_count=len(detections),
            empty_frames=empty_frames,
            discarded_tracks=len(discarded),
            discarded_observations=sum(len(building.observations) for building in discarded),
            closed_stale=closed_stale,
            colour_refusals=colour_refusals,
            continuations_used=continuations_used,
            worst_margin=worst,
            worst_margin_frame=worst_frame,
            median_margin=middle,
            confidence=confidence,
            notes=self._notes(
                frames, detections, tracks, discarded, empty_frames,
                closed_stale, colour_refusals, worst, worst_frame, middle,
            )
            + (
                (
                    f"{continuations_used} of {len(continuations)} continuations "
                    f"extended a track a detection had started; the rest were "
                    f"dropped, as a continuation never starts one",
                )
                if continuations
                else ()
            ),
        )

    def _extend(
        self,
        live: Sequence[_Building],
        cut: Sequence[DetectionLike],
        frame_index: int,
        time: float,
        far_colour: Optional[tuple[float, ...]],
    ) -> tuple[int, list[float], int]:
        """Extend live tracks unmatched in this frame with its continuations.

        The same gates and assignment as for detections; a continuation left
        over is dropped. Returns how many were taken, their match margins and
        how many pairs colour refused: a continuation won in a close tie is as
        doubtful as a detection, so it caps the confidence the same way.
        """
        waiting = [
            building
            for building in live
            if building.last.frame_index != frame_index
            and building.track_id is not None
            and self._court.is_behind_baseline(
                building.last_detected.court_position, CourtSide.FAR
            )
        ]
        if not cut or not waiting:
            return 0, [], 0
        offered = [
            TrackedObservation(
                frame_index=frame_index,
                timestamp=time,
                box=item.box,
                court_position=item.court_position,
                appearance=tuple(float(value) for value in item.appearance),
                continuation=True,
            )
            for item in cut
        ]
        pairs, margins, refused = self._match(waiting, offered, time, far_colour)
        for row, column in pairs:
            waiting[row].observations.append(offered[column])
        return len(pairs), margins, refused

    def _match(
        self,
        live: Sequence[_Building],
        found: Sequence[TrackedObservation],
        time: float,
        far_colour: Optional[tuple[float, ...]] = None,
    ) -> tuple[list[tuple[int, int]], list[float], int]:
        """Return the legal (track, detection) pairs, each one's margin, and how
        many pairs within motion reach were refused on colour.

        A pair is legal when the detection is within reach of where the track
        was last seen — ``max_speed`` box heights per second for the time since —
        and its colour is within ``max_colour_distance`` of the track's
        reference. Its cost is the distance from where the track's motion
        predicts it, in box heights. Illegal pairs cost more than every legal
        pair together, so one illegal pair always costs more than rearranging
        all the legal ones, and they are discarded from the answer.
        """
        if not live:
            return [], [], 0

        legal: list[list[Optional[float]]] = []
        gates: list[float] = []
        refused = 0
        for building in live:
            elapsed = time - building.last.timestamp
            gate = self._max_speed * elapsed
            gates.append(gate)
            predicted = self._predict(building, elapsed, gate)
            colours = [building.reference_colour()]
            if far_colour is not None and self._court.is_behind_baseline(
                building.last_detected.court_position, CourtSide.FAR
            ):
                colours.append(far_colour)
            row: list[Optional[float]] = []
            for observation in found:
                scale = self._scale(building.last, observation)
                reach = _distance(building.last.centre, observation.centre) / scale
                if reach > gate:
                    row.append(None)
                elif min(math.dist(colour, observation.appearance) for colour in colours) > self._max_colour:
                    row.append(None)
                    refused += 1
                else:
                    row.append(_distance(predicted, observation.centre) / scale)
            legal.append(row)

        total = sum(cost for row in legal for cost in row if cost is not None)
        forbidden = total + 1.0
        costs = [[forbidden if cost is None else cost for cost in row] for row in legal]

        pairs = [
            (row, column)
            for row, column in solve_assignment(costs)
            if legal[row][column] is not None
        ]
        margins = [self._margin(legal, gates, row, column) for row, column in pairs]
        return pairs, margins, refused

    def _half_colour(self, detections: Sequence[DetectionLike]) -> Optional[tuple[float, ...]]:
        """Return the per-axis median colour of detections in the far half, or None.

        Between the net and the far baseline, where the server's team stands;
        None when nobody was detected there.
        """
        inside = [
            tuple(float(value) for value in detection.appearance)
            for detection in detections
            if self._court.side_of(detection.court_position) is CourtSide.FAR
            and not self._court.is_behind_baseline(detection.court_position, CourtSide.FAR)
        ]
        if not inside:
            return None
        return tuple(
            float(median(colour[axis] for colour in inside)) for axis in range(len(inside[0]))
        )

    def _predict(self, building: _Building, elapsed: float, gate: float) -> Point:
        """Return where the track's box centre should be after ``elapsed``.

        Constant velocity from the last two observations, clamped to the gate:
        without the clamp, a velocity read off a clipped box aims the track
        somewhere it can never reach and the track loses itself rather than
        coasting. A track seen once has no velocity and is predicted in place.
        """
        last = building.last
        if len(building.observations) < 2:
            return last.centre
        before = building.observations[-2]
        interval = last.timestamp - before.timestamp
        dx = (last.centre.x - before.centre.x) / interval * elapsed
        dy = (last.centre.y - before.centre.y) / interval * elapsed
        step = math.hypot(dx, dy) / last.box.height
        if step > gate:
            shrink = gate / step
            dx *= shrink
            dy *= shrink
        return Point(x=last.centre.x + dx, y=last.centre.y + dy)

    @staticmethod
    def _scale(previous: TrackedObservation, current: TrackedObservation) -> float:
        """Return the box height a displacement is measured in.

        The mean of the two boxes, so neither a clipped box nor a newly whole
        one decides the unit alone.
        """
        return (previous.box.height + current.box.height) / 2.0

    @staticmethod
    def _margin(
        legal: Sequence[Sequence[Optional[float]]],
        gates: Sequence[float],
        row: int,
        column: int,
    ) -> float:
        """Return how clearly one match beat its nearest competitor, 0 to 1.

        The competitor is the cheapest other legal option on either side: another
        detection this track could have taken, or another track of the same tier
        that could have taken this detection. A tentative track is no competitor
        of a confirmed one, which is matched first, and a detection a confirmed
        track took is not offered to the tentative ones. A pair refused on colour
        is no competitor: colour has already told the two apart. The gap is measured as a fraction of
        this track's gate and capped at 1. With no competitor at all the margin is a full 1,
        not zero: there was genuinely nothing to confuse the player with, which
        is the opposite of FR-6/7's missing evidence.
        """
        chosen = legal[row][column]
        if chosen is None:
            return 0.0
        rivals = [
            cost for index, cost in enumerate(legal[row]) if index != column and cost is not None
        ] + [
            legal[other][column]
            for other in range(len(legal))
            if other != row and legal[other][column] is not None
        ]
        if not rivals:
            return 1.0
        gate = gates[row]
        gap = min(cost for cost in rivals if cost is not None) - chosen
        return max(0.0, min(1.0, gap / gate))

    @staticmethod
    def _summarise(margins: Sequence[tuple[float, int]]) -> tuple[float, Optional[int], float]:
        """Return the worst margin, the frame it was in, and the median margin."""
        if not margins:
            return 0.0, None, 0.0
        worst, frame = min(margins)
        return worst, frame, float(median(margin for margin, _ in margins))

    def _notes(
        self,
        frames: Sequence[tuple[int, float]],
        detections: Sequence[DetectionLike],
        tracks: Sequence[Track],
        discarded: Sequence[_Building],
        empty_frames: int,
        closed_stale: int,
        colour_refusals: int,
        worst: float,
        worst_frame: Optional[int],
        middle: float,
    ) -> tuple[str, ...]:
        """Describe the result, including every reason to distrust it."""
        notes: list[str] = []
        if not detections:
            notes.append(
                f"no detections across {len(frames)} frames, so there is nobody to track"
            )
            return tuple(notes)
        if not tracks:
            notes.append(
                f"no track reached {self._min_confirm} observations; every one of "
                f"{len(detections)} detections stayed unconfirmed. Frames too far "
                f"apart for a {self._max_speed:g} box-heights-per-second gate look "
                f"like this"
            )
        else:
            notes.append(
                f"{len(tracks)} tracks from {len(detections)} detections across "
                f"{len(frames)} frames"
            )
        if discarded:
            notes.append(
                f"{len(discarded)} tracks never reached {self._min_confirm} "
                f"observations and were discarded as noise"
            )
        if empty_frames:
            notes.append(f"{empty_frames} frames held no detection at all")
        if closed_stale:
            notes.append(
                f"{closed_stale} tracks went unseen for more than "
                f"{self._max_missing:g}s and were closed; a reappearance after that "
                f"is a new identity"
            )
        if colour_refusals:
            notes.append(
                f"{colour_refusals} pairs within motion reach were refused because "
                f"the colour lay more than {self._max_colour:g} from the track's "
                f"reference; each one is a swap prevented or a genuine match read "
                f"through an overlapping body"
            )
        if tracks and worst_frame is not None:
            notes.append(
                f"worst match margin {worst:.2f} in frame {worst_frame}, median "
                f"{middle:.2f}; a low worst with a high median is one close pass, "
                f"a low median is ambiguity throughout"
            )
        return tuple(notes)

    @staticmethod
    def _validate(
        detections: Sequence[DetectionLike], timestamps: Mapping[int, float]
    ) -> list[tuple[int, float]]:
        """Return the frames in order, raising on any wiring fault."""
        if not timestamps:
            raise TrackError("no frame timestamps were given, so there are no frames to track across")
        frames = sorted(timestamps.items())
        for index, time in frames:
            if isinstance(time, bool) or not isinstance(time, (int, float)) or not math.isfinite(time):
                raise TrackError(f"frame {index} has timestamp {time!r}, not a finite number")
        for (index, time), (later_index, later_time) in zip(frames, frames[1:]):
            if later_time <= time:
                raise TrackError(
                    f"frame {later_index} is at {later_time}s, not after frame "
                    f"{index} at {time}s; timestamps must increase with the frame index"
                )
        for detection in detections:
            if detection.frame_index not in timestamps:
                raise TrackError(
                    f"a detection is in frame {detection.frame_index}, which has "
                    f"no timestamp"
                )
            if not detection.box.height > 0.0:
                raise TrackError(
                    f"a detection in frame {detection.frame_index} has box height "
                    f"{detection.box.height}; distances are measured in box "
                    f"heights, so a box must have one"
                )
        length: Optional[int] = None
        for detection in detections:
            colour = tuple(detection.appearance)
            if not colour:
                raise TrackError(
                    f"a detection in frame {detection.frame_index} has no colour; "
                    f"every detection needs one to be matched"
                )
            for value in colour:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise TrackError(
                        f"a detection in frame {detection.frame_index} has colour "
                        f"{colour!r}; every component must be a finite number"
                    )
            if length is None:
                length = len(colour)
            elif len(colour) != length:
                raise TrackError(
                    f"a detection in frame {detection.frame_index} has a colour of "
                    f"{len(colour)} components where the first had {length}; colours "
                    f"measured differently cannot be compared"
                )
        return [(index, float(time)) for index, time in frames]

    @staticmethod
    def _read_number(config: ConfigLike, key: str) -> float:
        """Read one positive number, turning any failure into this stage's error."""
        try:
            value = config.get(key)
        except Exception as error:
            raise TrackError(f"{key} is not available: {error}") from error
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TrackError(f"{key} must be a number, got {value!r}")
        if not math.isfinite(value) or value <= 0:
            raise TrackError(f"{key} must be a positive number, got {value!r}")
        return float(value)

    @staticmethod
    def _read_count(config: ConfigLike, key: str) -> int:
        """Read one whole number of at least 1."""
        try:
            value = config.get(key)
        except Exception as error:
            raise TrackError(f"{key} is not available: {error}") from error
        if isinstance(value, bool) or not isinstance(value, int):
            raise TrackError(f"{key} must be a whole number, got {value!r}")
        if value < 1:
            raise TrackError(f"{key} must be at least 1, got {value!r}")
        return value


def _distance(first: Point, second: Point) -> float:
    """Return the straight-line distance between two points."""
    return math.hypot(first.x - second.x, first.y - second.y)
