"""
Serve contact from the server's jump, or else the ball's (FR-29).

Finds the frame in which the serving team's server strikes the ball. Built
first from the server's body alone, when YOLO found the ball too rarely: a jump
serve leaves the floor from behind the baseline, and the hand is highest at
contact. When no such jump is found, the ball's flight from FR-3 is read
instead (below).

Reads a dataset whose tracks carry FR-8's team. The serving side is the one not
analysed: only the far team serves in these clips (section 1), and the analysed
team is the receiving one. Writes ``Dataset.serve_contact`` (schema 0.3.0) for
FR-10 to time the setter's run from.

The jump
--------
A player who leaves the floor is off the plane the homography maps, so his
projected court position jumps metres backwards and cannot show the jump. His
box can: the foot edge rises in the image. It is measured in box heights, the
unit FR-5 already uses for one player compared with himself, which is depth
invariant. No comparison here is between players.

An observation's rise is how far its box's foot edge sits above the lowest foot
edge the track showed in the preceding ``serve.standing_window_seconds``, over
that standing box's height. Walking towards the camera lowers the foot edge, so
the standing level follows a server walking up to the line. A jump is a run of
at least two consecutive observations rising more than
``serve.min_jump_box_heights``; one observation is not evidence of anything.
The run counts the track's observations, not frames, so a frame the track was
not seen in neither breaks nor extends it.

Only a jump taken off from behind the serving side's baseline counts — the
standing observation the rise is measured against must lie there — so a
spiker's jump at the net is never a serve.

Contact
-------
Within the jump, the observation whose box top is highest (the earliest, on a
tie): the box top is the
raised hand, and it is highest when it strikes. On rally_0001 the feet are
highest at frame 124 and the hand at 130, which is the contact seen by eye.

Which jump is the serve
-----------------------
A server's routine has jumps of its own: he hops and bounces the ball well
behind the baseline, then steps up and serves from just behind it. On five clips
the serve took off 0.2-1.3 m behind the baseline and every other jump 2.7-5.3 m
behind. So a jump is a serve candidate only when it takes off within
``serve.max_take_off_metres`` of the baseline. Candidates are grouped in time —
one that starts within ``serve.max_jump_gap_seconds`` of the last one's end joins
its group — and the serve is the last jump of the first group: a run-up hop
comes just before the serve (0.17 s on rotation_5), while the far team plays
again only well after it (1.8 s or more), so a later group is the rally.

When the analysed team serves
-----------------------------
Section 1 says only the far team serves, and about half the corpus breaks it
(2026-12-15). Before looking for a jump, the stage asks whether an analysed-side
track stood cut off by the frame's bottom edge -- behind the near baseline, out
of the picture, where the near team's server waits with the ball -- for at least
``serve.min_near_server_seconds`` in one run of its observations, starting
within ``serve.near_server_window_seconds`` of the first frame. A box ending
within ``serve.frame_edge_tolerance_pixels`` of the bottom row is cut off. If
so the result is unresolved, serving side the analysed team's (the near side
in every clip), and nothing after this stage
has anything to analyse. On 48 clips labelled by eye it flagged 28 of 29 near
serves and none of 19 far ones; players chasing the ball off the bottom do it
6.7 s or more into the clip, after the serve.

When no jump is found: the ball (2026-12-15)
--------------------------------------------
A server FR-2 dropped or FR-5 lost shows no jump: 30 of 64 USA - Brazil clips.
Then the stage reads FR-3's ``frames[].ballPosition`` (image pixels), so FR-3
must run first. Positions no more than ``serve.max_ball_gap_seconds`` apart form
one flight. Along a flight the ball's highest point so far (smallest row; the
later frame on a tie) is the apex; once the ball has fallen
``serve.min_ball_drop_pixels`` below it, the apex is a candidate: the toss, or
the hit, after which the ball travels towards the camera and down the image.
A candidate is the serve when some observation behind the serving baseline, in
the ``serve.ball_server_window_seconds`` up to the apex, has its box top at
least ``serve.min_ball_above_head_box_heights`` of its height below the ball:
the ball is above the head of the player waiting behind the back line. A
rejected candidate restarts the apex at the ball's current point, and the
first accepted one is the contact. Box heights again, so no pixel comparison is
made between players.

Measured on 13 USA - Brazil serves labelled by eye: all 13 within 10 frames,
the apex usually 1-6 frames before the hand meets the ball. On the 34 clips the
jump finds, the two agree within 10 frames on 30. Without the server gate, three
near serves the check above misses and a ball held at chest height were taken.
Japan - Oman's ball is rarely detected near the serve, and nothing is found there.

What it reports
---------------
No jump and no ball candidate reports unresolved: a standing float serve whose
ball was not seen, or a server not detected, tracked or found under the ball.

Confidence is how far the chosen jump's highest rise cleared the threshold, as
a fraction of the threshold, capped at 1. From the ball, the smaller of the same
for the drop and for the height above the head. Every jump found is listed in the
result, those set aside included, so the choice can be inspected.

Stages report; only wiring raises. A dataset with no analysed team raises
``ServeError``.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Optional, Protocol, Sequence

from src.courtmodel.model import CourtModel
from src.dataset.schema import CourtSide, Dataset, PlayerObservation, Point

CONFIG_KEY_MIN_JUMP = "serve.min_jump_box_heights"
CONFIG_KEY_STANDING_WINDOW = "serve.standing_window_seconds"
CONFIG_KEY_MAX_TAKE_OFF = "serve.max_take_off_metres"
CONFIG_KEY_MAX_JUMP_GAP = "serve.max_jump_gap_seconds"
CONFIG_KEY_EDGE_TOLERANCE = "serve.frame_edge_tolerance_pixels"
CONFIG_KEY_MIN_NEAR_SERVER = "serve.min_near_server_seconds"
CONFIG_KEY_NEAR_SERVER_WINDOW = "serve.near_server_window_seconds"
CONFIG_KEY_MAX_BALL_GAP = "serve.max_ball_gap_seconds"
CONFIG_KEY_MIN_BALL_DROP = "serve.min_ball_drop_pixels"
CONFIG_KEY_BALL_SERVER_WINDOW = "serve.ball_server_window_seconds"
CONFIG_KEY_MIN_BALL_ABOVE_HEAD = "serve.min_ball_above_head_box_heights"


class ServeError(Exception):
    """Raised when the stage is wired wrongly: bad config, or no analysed team."""


class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""

    def get(self, key: str) -> Any:
        """Return the value stored under a dotted key."""
        ...


@dataclass(frozen=True)
class Jump:
    """One track's run of observations off the floor, taken from behind the baseline.

    ``first`` and ``last`` are the frames of the run's first and last airborne
    observation; ``contact`` the frame whose box top is highest. ``take_off`` is
    the court position of the standing observation the rise is measured
    against, and ``peak_rise`` the largest rise in box heights.
    """

    track_id: int
    first: int
    last: int
    contact: int
    peak_rise: float
    take_off: Point


@dataclass(frozen=True)
class ServeResult:
    """Serve contact for one clip, or why it could not be found."""

    serving_side: Optional[CourtSide]
    is_resolved: bool
    confidence: float
    notes: tuple[str, ...]
    contact_frame: Optional[int] = None
    server_track: Optional[int] = None
    jumps: tuple[Jump, ...] = ()


class ServeDetector:
    """Finds serve contact from the server's jump, or else the ball's flight (FR-29)."""

    def __init__(self, config: ConfigLike, court: Optional[CourtModel] = None) -> None:
        """Read every threshold up front so an unset key fails here, not mid-clip."""
        self._court = CourtModel() if court is None else court
        self._min_jump = _read_number(config, CONFIG_KEY_MIN_JUMP)
        self._standing_window = _read_number(config, CONFIG_KEY_STANDING_WINDOW)
        self._max_take_off = _read_number(config, CONFIG_KEY_MAX_TAKE_OFF)
        self._max_jump_gap = _read_number(config, CONFIG_KEY_MAX_JUMP_GAP)
        self._edge_tolerance = _read_number(config, CONFIG_KEY_EDGE_TOLERANCE)
        self._min_near_server = _read_number(config, CONFIG_KEY_MIN_NEAR_SERVER)
        self._near_server_window = _read_number(config, CONFIG_KEY_NEAR_SERVER_WINDOW)
        self._max_ball_gap = _read_number(config, CONFIG_KEY_MAX_BALL_GAP)
        self._min_ball_drop = _read_number(config, CONFIG_KEY_MIN_BALL_DROP)
        self._ball_server_window = _read_number(config, CONFIG_KEY_BALL_SERVER_WINDOW)
        self._min_ball_above_head = _read_number(config, CONFIG_KEY_MIN_BALL_ABOVE_HEAD)

    @property
    def court(self) -> CourtModel:
        """Return the court model this stage reads geometry from."""
        return self._court

    # -- Public API -----------------------------------------------------------

    def detect(self, dataset: Dataset) -> ServeResult:
        """Return the serve contact frame for one clip."""
        team = dataset.analysed_team()
        if team is None:
            raise ServeError(
                "dataset has no team marked as analysed; team separation must "
                "run before serve detection"
            )
        serving = CourtSide.FAR if team.side is CourtSide.NEAR else CourtSide.NEAR
        times = {frame.index: frame.timestamp for frame in dataset.frames}

        waiting = self._analysed_server(dataset, team.side, times)
        if waiting is not None:
            track_id, first, last = waiting
            return ServeResult(
                serving_side=team.side,
                is_resolved=False,
                confidence=0.0,
                notes=(
                    f"the analysed team serves: track {track_id} stands cut off by "
                    f"the frame's bottom edge, behind its baseline, frames "
                    f"{first}-{last}; only clips where the other team serves are "
                    f"analysed (section 1)",
                ),
            )

        jumps = []
        for player in dataset.players:
            if player.team is not serving:
                continue
            observations = [
                o for o in dataset.observations_for_track(player.track_id) if o.frame_index in times
            ]
            jumps.extend(self._jumps(player.track_id, observations, times, serving))
        jumps.sort(key=lambda jump: (jump.first, jump.track_id))
        near = [
            jump
            for jump in jumps
            if self._court.distance_behind_baseline(jump.take_off, serving) <= self._max_take_off
        ]
        far = [jump for jump in jumps if jump not in near]
        aside = (
            [
                f"{len(far)} jump(s) took off more than {self._max_take_off:g} m behind "
                f"the baseline, the server's routine rather than a serve: "
                + "; ".join(_describe(jump) for jump in far)
            ]
            if far
            else []
        )

        if not near:
            no_jump = (
                f"no {serving.value} track jumps more than {self._min_jump:g} "
                f"box heights taking off within {self._max_take_off:g} m behind "
                f"its baseline"
            )
            found = self._ball_serve(dataset, times, serving)
            if found is not None:
                contact, track_id, drop, above = found
                return ServeResult(
                    serving_side=serving,
                    is_resolved=True,
                    confidence=min(
                        _clip(drop / self._min_ball_drop - 1.0),
                        _clip(above / self._min_ball_above_head - 1.0),
                    ),
                    notes=(
                        f"from the ball: highest at frame {contact}, then falling "
                        f"{drop:.0f} px, {above:.2f} box heights above the head of "
                        f"track {track_id} behind the baseline; {no_jump}",
                        *aside,
                    ),
                    contact_frame=contact,
                    server_track=track_id,
                    jumps=tuple(jumps),
                )
            return ServeResult(
                serving_side=serving,
                is_resolved=False,
                confidence=0.0,
                notes=(
                    f"{no_jump}, and no ball rises above the head of a player "
                    f"behind it and falls {self._min_ball_drop:g} px: a standing "
                    f"serve whose ball was not seen, or a server that was not "
                    f"detected or tracked",
                    *aside,
                ),
                jumps=tuple(jumps),
            )

        group = [near[0]]
        for jump in near[1:]:
            if times[jump.first] - times[group[-1].last] > self._max_jump_gap:
                break
            group.append(jump)
        jump = group[-1]
        before = group[:-1]
        later = near[len(group):]
        if before:
            aside.append(
                f"{len(before)} jump(s) just before it, within {self._max_jump_gap:g} s, "
                f"taken as the run-up: " + "; ".join(_describe(j) for j in before)
            )
        if later:
            aside.append(
                f"{len(later)} later jump(s) from behind the baseline, after a gap of "
                f"more than {self._max_jump_gap:g} s, taken as the rally: "
                + "; ".join(_describe(j) for j in later)
            )
        return ServeResult(
            serving_side=serving,
            is_resolved=True,
            confidence=_clip(jump.peak_rise / self._min_jump - 1.0),
            notes=(_describe(jump), *aside),
            contact_frame=jump.contact,
            server_track=jump.track_id,
            jumps=tuple(jumps),
        )

    # -- Internals ------------------------------------------------------------

    def _jumps(
        self,
        track_id: int,
        observations: Sequence[PlayerObservation],
        times: dict[int, float],
        serving: CourtSide,
    ) -> list[Jump]:
        """Return every jump one track takes off for from behind the baseline."""
        runs: list[list[tuple[PlayerObservation, float, PlayerObservation]]] = []
        current: list[tuple[PlayerObservation, float, PlayerObservation]] = []
        for index, observation in enumerate(observations):
            standing = self._standing(observations, index, times)
            rise = None
            if standing is not None:
                rise = (_foot(standing) - _foot(observation)) / standing.bounding_box.height
            if rise is not None and rise > self._min_jump:
                current.append((observation, rise, standing))
                continue
            if current:
                runs.append(current)
            current = []
        if current:
            runs.append(current)

        jumps = []
        for run in runs:
            if len(run) < 2:
                continue
            take_off = run[0][2]
            if not self._court.is_behind_baseline(take_off.court_position, serving):
                continue
            contact = min(run, key=lambda item: (item[0].bounding_box.y, item[0].frame_index))
            jumps.append(
                Jump(
                    track_id=track_id,
                    first=run[0][0].frame_index,
                    last=run[-1][0].frame_index,
                    contact=contact[0].frame_index,
                    peak_rise=max(rise for _, rise, _ in run),
                    take_off=take_off.court_position,
                )
            )
        return jumps

    def _ball_serve(
        self, dataset: Dataset, times: dict[int, float], serving: CourtSide
    ) -> Optional[tuple[int, Optional[int], float, float]]:
        """Return the serve read off the ball's flight, or None.

        As ``(apex_frame, track_id, drop_pixels, above_head_box_heights)``: the
        first apex the ball falls ``serve.min_ball_drop_pixels`` from while
        above the head of a player behind the serving baseline. ``track_id`` is
        that player's track, the one the ball is highest above; the drop is the
        whole fall to the flight's lowest point after the apex, not the fall at
        the moment the threshold was crossed, which would sit at the threshold
        by construction.
        """
        positions = sorted(
            (frame.index, frame.ball_position)
            for frame in dataset.frames
            if frame.ball_position is not None and frame.index in times
        )
        behind = [
            o
            for o in dataset.observations
            if o.frame_index in times
            and self._court.is_behind_baseline(o.court_position, serving)
        ]
        flight = 0
        flights = []
        for index, (frame_index, _) in enumerate(positions):
            if index and times[frame_index] - times[positions[index - 1][0]] > self._max_ball_gap:
                flight += 1
            flights.append(flight)

        apex: Optional[tuple[int, Point]] = None
        for index, (frame_index, ball) in enumerate(positions):
            if apex is None or flights[index] != flights[index - 1] or ball.y <= apex[1].y:
                apex = (frame_index, ball)
                continue
            if ball.y - apex[1].y < self._min_ball_drop:
                continue
            top, top_point = apex
            now = times[top]
            heads = [
                ((o.bounding_box.y - top_point.y) / o.bounding_box.height, o.track_id)
                for o in behind
                if 0.0 <= now - times[o.frame_index] <= self._ball_server_window
            ]
            best = max(heads, key=lambda item: item[0], default=None)
            if best is not None and best[0] >= self._min_ball_above_head:
                # The whole fall, to the flight's lowest point after the apex.
                drop = max(
                    point.y - top_point.y
                    for (_, point), number in zip(positions[index:], flights[index:])
                    if number == flights[index]
                )
                return top, best[1], drop, best[0]
            apex = (frame_index, ball)
        return None

    def _analysed_server(
        self, dataset: Dataset, side: CourtSide, times: dict[int, float]
    ) -> Optional[tuple[int, int, int]]:
        """Return the analysed-side track waiting to serve out of the picture, if any.

        As ``(track_id, first_frame, last_frame)`` of the first run of a track's
        observations cut off by the frame's bottom edge that lasts at least
        ``serve.min_near_server_seconds`` and starts within
        ``serve.near_server_window_seconds`` of the first frame. A frame the
        track was not seen in neither breaks nor extends a run.
        """
        if not times:
            return None
        start = min(times.values())
        bottom = dataset.clip.resolution.height - self._edge_tolerance
        for player in dataset.players:
            if player.team is not side:
                continue
            run: list[PlayerObservation] = []
            observations = [
                o for o in dataset.observations_for_track(player.track_id) if o.frame_index in times
            ]
            for observation in [*observations, None]:
                if observation is not None and _foot(observation) >= bottom:
                    run.append(observation)
                    continue
                if (
                    run
                    and times[run[0].frame_index] - start <= self._near_server_window
                    and times[run[-1].frame_index] - times[run[0].frame_index]
                    >= self._min_near_server
                ):
                    return player.track_id, run[0].frame_index, run[-1].frame_index
                run = []
        return None

    def _standing(
        self,
        observations: Sequence[PlayerObservation],
        index: int,
        times: dict[int, float],
    ) -> Optional[PlayerObservation]:
        """Return the lowest-footed observation in the window before ``index``.

        The window is ``serve.standing_window_seconds`` long and ends just
        before the observation itself. None when nothing precedes it inside
        the window, which leaves a track's first observation unmeasured.
        """
        now = times[observations[index].frame_index]
        earlier = [
            o
            for o in observations[:index]
            if now - times[o.frame_index] <= self._standing_window
        ]
        if not earlier:
            return None
        return max(earlier, key=lambda o: (_foot(o), o.frame_index))


def apply_serve(dataset: Dataset, result: ServeResult) -> Dataset:
    """Return a new dataset with ``serve_contact`` set from the result.

    The new dataset shares its records and lists with the old one, as
    ``dataclasses.replace`` does; only ``serve_contact`` differs. Unresolved
    clears it: a contact frame left from an earlier run would be a
    claim this run did not make.
    """
    return dataclasses.replace(dataset, serve_contact=result.contact_frame)


def _foot(observation: PlayerObservation) -> float:
    """Return a box's foot edge in image rows; larger is lower in the frame."""
    box = observation.bounding_box
    return box.y + box.height


def _describe(jump: Jump) -> str:
    """Return one line describing a jump."""
    return (
        f"track {jump.track_id} off the floor frames {jump.first}-{jump.last}, "
        f"rising {jump.peak_rise:.2f} box heights from ({jump.take_off.x:.1f}, "
        f"{jump.take_off.y:.1f}) m, hand highest at frame {jump.contact}"
    )


def _read_number(config: ConfigLike, key: str) -> float:
    """Read one positive, finite number, turning any failure into this stage's error."""
    try:
        value = config.get(key)
    except Exception as error:
        raise ServeError(f"{key} is not available: {error}") from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ServeError(f"{key} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ServeError(f"{key} must be a positive number, got {value!r}")
    return float(value)


def _clip(value: float) -> float:
    """Return a value clipped to [0, 1]."""
    return min(1.0, max(0.0, value))
