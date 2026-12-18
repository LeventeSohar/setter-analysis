"""
The attack after the set (FR-31).

Reads FR-30's set contact, FR-3's ball path and FR-8 and FR-10's roles from a
dataset and says where the set went: the frame the ball reaches an attacker's
hands, which track he is, and the attack zone, LEFT, MIDDLE or RIGHT from the
attacking team's view. Added 2026-12-15 so the corpus can be labelled: the
runner proposes the zone in ``clips.csv`` and the developer approves it.

The attacker is the first player the ball reaches after the set's apex
----------------------------------------------------------------------
The ball leaves the setter rising, turns, and falls into the attacker's hands.
Before the apex the ball passes over players near the setter, a middle running
a quick among them, so only frames from the apex on count. The apex is the
highest point of the set's flight that the ball later falls
``attack.min_apex_drop_pixels`` below; positions further apart than
``attack.max_ball_gap_seconds`` start a new flight, and the apex restarts there.
The drop that confirms it may be the spike itself: on a quick set the ball is
hit at its apex.

From the apex on, the ball is at a player's hands when it lies within
``attack.max_reach_box_widths`` of his box's centre line and between
``attack.max_above_box_top`` box heights above the box's top and
``attack.max_below_box_top`` below it, in the same frame; of several, the one
nearest his box's centre line, a tie to the lower track id. Candidates are the
analysed side's tracks but the setter's and the libero's. A candidate whose
projected feet lie more than ``attack.max_short_of_net_metres`` short of the
net on his side is standing in the back court under a ball at the net, which
the image alone cannot tell apart: an airborne attacker's feet project past the
net, the floor homography mapping a raised point further away. The search ends
``attack.window_seconds`` after the set, or once the ball has fallen
``attack.max_fall_pixels`` below the apex.

Measured on the 18 USA - Brazil clips where FR-30 found a set, each checked by
eye: 15 attacks found, 14 in the right zone and one (rally_0101) on the
LEFT/MIDDLE line; nothing on 3: rally_0001, whose attacker's track FR-8 gave
no team, 0085, the back-court player set aside, and 0127, whose only player in
reach (one across the net FR-8 gave our team) comes past the fall limit.

The zone is the attacker's, not the ball's
------------------------------------------
The ball at the attack is about 3 m up, where the floor homography places it
metres off. The attacker's court position, from his box's bottom-centre, is
used instead, through ``CourtModel.zone_of``. Airborne, his feet project away
from the camera, which also moves them sideways away from the camera's line by
about an eighth: a hitter 0.4 m inside a zone boundary can read across it.

What it reports
---------------
- An attacker: resolved, ``attack_contact``, ``attack_track`` and
  ``attack_zone``, with the ball's place against his box in the notes.
- Unresolved, saying why: the setter did not touch the second ball or FR-30
  could not decide, no ball path after the set, no apex, or nobody's hands.

Confidence is not computed: the decision is a containment, as FR-30's. Stages
report; only wiring raises: a dataset with no analysed team raises
``AttackError``.

What it deliberately does not do
--------------------------------
It does not find the set (FR-30), the ball (FR-3) or the setter (FR-10). It
does not judge the attack, and does not follow a second ball the setter
attacks himself; a set taken by another player is not followed, because FR-30
reports no setter contact there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Optional, Protocol

from src.courtmodel.model import CourtModel
from src.dataset.schema import Dataset, PlayerObservation, PlayerRole, Point

CONFIG_KEY_WINDOW = "attack.window_seconds"
CONFIG_KEY_MAX_BALL_GAP = "attack.max_ball_gap_seconds"
CONFIG_KEY_MIN_APEX_DROP = "attack.min_apex_drop_pixels"
CONFIG_KEY_MAX_FALL = "attack.max_fall_pixels"
CONFIG_KEY_MAX_REACH = "attack.max_reach_box_widths"
CONFIG_KEY_MAX_ABOVE = "attack.max_above_box_top"
CONFIG_KEY_MAX_BELOW = "attack.max_below_box_top"
CONFIG_KEY_MAX_SHORT_OF_NET = "attack.max_short_of_net_metres"


class AttackError(Exception):
    """Raised when the stage is wired wrongly: bad config, or no analysed team."""


class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""

    def get(self, key: str) -> Any:
        """Return the value stored under a dotted key."""
        ...


@dataclass(frozen=True)
class AttackResult:
    """The attack after the set in one clip, or why it was not found.

    ``across`` is the ball's offset from the attacker box's centre line in box
    widths, ``below_top`` its distance below the box's top in box heights
    (negative above it), ``short_of_net`` how far his projected feet lie short
    of the net on his side in metres (negative past it).
    """

    is_resolved: bool
    notes: tuple[str, ...]
    attack_contact: Optional[int] = None
    attack_track: Optional[int] = None
    attack_zone: Optional[str] = None
    apex_frame: Optional[int] = None
    across: Optional[float] = None
    below_top: Optional[float] = None
    short_of_net: Optional[float] = None


class AttackDetector:
    """Finds the attacker the set reaches and his attack zone (FR-31)."""

    def __init__(self, config: ConfigLike, court: Optional[CourtModel] = None) -> None:
        """Read every threshold up front so an unset key fails here, not mid-clip."""
        self._window = _read_number(config, CONFIG_KEY_WINDOW)
        self._max_ball_gap = _read_number(config, CONFIG_KEY_MAX_BALL_GAP)
        self._min_apex_drop = _read_number(config, CONFIG_KEY_MIN_APEX_DROP)
        self._max_fall = _read_number(config, CONFIG_KEY_MAX_FALL)
        self._max_reach = _read_number(config, CONFIG_KEY_MAX_REACH)
        self._max_above = _read_number(config, CONFIG_KEY_MAX_ABOVE)
        self._max_below = _read_number(config, CONFIG_KEY_MAX_BELOW)
        self._max_short = _read_number(config, CONFIG_KEY_MAX_SHORT_OF_NET)
        self._court = CourtModel() if court is None else court

    def detect(self, dataset: Dataset) -> AttackResult:
        """Find the attack after the set in one clip."""
        team = dataset.analysed_team()
        if team is None:
            raise AttackError(
                "dataset has no team marked as analysed; team separation must "
                "run before the attack"
            )
        if dataset.setter_touched is False:
            return _unresolved("the setter did not touch the second ball: no set to follow")
        if dataset.set_contact is None:
            return _unresolved("no set contact: FR-30 has not run or could not decide")
        setters = [
            player.track_id
            for player in dataset.players
            if player.team is team.side and player.role is PlayerRole.SETTER
        ]
        if len(setters) != 1:
            return _unresolved(
                f"{len(setters)} analysed-side tracks are marked SETTER; FR-10 "
                f"names exactly one when it resolves"
            )
        times = {frame.index: frame.timestamp for frame in dataset.frames}
        if dataset.set_contact not in times:
            return _unresolved(f"set contact frame {dataset.set_contact} is not in this clip")
        start = times[dataset.set_contact]
        path = sorted(
            (frame.index, frame.ball_position)
            for frame in dataset.frames
            if frame.ball_position is not None
            and 0.0 < frame.timestamp - start <= self._window
        )
        if not path:
            return _unresolved(
                f"no ball position within {self._window:g} s after the set at frame "
                f"{dataset.set_contact}"
            )
        apex = self._apex(path, times)
        if apex is None:
            return _unresolved(
                f"the ball never falls {self._min_apex_drop:g} px below a highest point "
                f"within {self._window:g} s after the set: no apex"
            )

        excluded = {setters[0]} | {
            player.track_id
            for player in dataset.players
            if player.role is PlayerRole.LIBERO
        }
        candidates = {
            player.track_id
            for player in dataset.players
            if player.team is team.side and player.track_id not in excluded
        }
        by_frame: dict[int, list[PlayerObservation]] = {}
        for observation in dataset.observations:
            if observation.track_id in candidates:
                by_frame.setdefault(observation.frame_index, []).append(observation)

        apex_frame, apex_point = apex
        set_aside = []
        for frame_index, ball in path:
            if frame_index < apex_frame:
                continue
            if ball.y - apex_point.y > self._max_fall:
                break
            reached = []
            for observation in by_frame.get(frame_index, []):
                box = observation.bounding_box
                across = (ball.x - (box.x + box.width / 2.0)) / box.width
                below_top = (ball.y - box.y) / box.height
                if abs(across) > self._max_reach:
                    continue
                if not -self._max_above <= below_top <= self._max_below:
                    continue
                short = self._short_of_net(observation.court_position, team.side)
                if short > self._max_short:
                    set_aside.append(
                        f"track {observation.track_id} at frame {frame_index}, "
                        f"{short:.2f} m short of the net"
                    )
                    continue
                reached.append((abs(across), observation.track_id, across, below_top, short, observation))
            if reached:
                # Nearest the box's centre line; a tie goes to the lower track id.
                # Keyed so two equal entries never compare observations.
                _, track, across, below_top, short, observation = min(
                    reached, key=lambda item: item[:2]
                )
                zone = self._court.zone_of(observation.court_position, team.side).value
                aside = f"; set aside: {', '.join(set_aside)}" if set_aside else ""
                return AttackResult(
                    is_resolved=True,
                    notes=(
                        f"the ball reaches track {track} at frame {frame_index}, "
                        f"{across:+.2f} box widths across and {below_top:+.2f} box "
                        f"heights below his box's top, after the apex at frame "
                        f"{apex_frame}; his feet project to x {observation.court_position.x:.2f} m, "
                        f"{zone}{aside}",
                    ),
                    attack_contact=frame_index,
                    attack_track=track,
                    attack_zone=zone,
                    apex_frame=apex_frame,
                    across=across,
                    below_top=below_top,
                    short_of_net=short,
                )
        aside = f"; set aside: {', '.join(set_aside)}" if set_aside else ""
        return AttackResult(
            is_resolved=False,
            notes=(
                f"from the apex at frame {apex_frame} the ball reaches no analysed-side "
                f"player but the setter and the libero within {self._window:g} s of the "
                f"set or {self._max_fall:g} px of fall{aside}",
            ),
            apex_frame=apex_frame,
        )

    # -- Internals ------------------------------------------------------------

    def _apex(
        self, path: list[tuple[int, Point]], times: dict[int, float]
    ) -> Optional[tuple[int, Point]]:
        """Return the first highest point the ball later falls far enough below.

        Image rows grow downwards, so the highest point is the smallest row; the
        later frame wins a tie. A gap longer than the flight gap restarts it.
        """
        apex: Optional[tuple[int, Point]] = None
        previous: Optional[int] = None
        for frame_index, ball in path:
            gap = previous is not None and times[frame_index] - times[previous] > self._max_ball_gap
            previous = frame_index
            if apex is None or gap or ball.y <= apex[1].y:
                apex = (frame_index, ball)
                continue
            if ball.y - apex[1].y >= self._min_apex_drop:
                return apex
        return None

    def _short_of_net(self, position: Point, side: Any) -> float:
        """Return metres short of the net on the side's own half; negative past it."""
        distance = self._court.distance_to_net(position)
        return distance if self._court.side_of(position) is side else -distance


def apply_attack(dataset: Dataset, result: AttackResult) -> Dataset:
    """Return a copy of the dataset with the attack's contact, track and zone set.

    Unresolved clears all three: a value from an earlier run would be a claim
    this run did not make.
    """
    return replace(
        dataset,
        attack_contact=result.attack_contact,
        attack_track=result.attack_track,
        attack_zone=result.attack_zone,
    )


def _unresolved(note: str) -> AttackResult:
    """Return a result reporting that the attack could not be found."""
    return AttackResult(is_resolved=False, notes=(note,))


def _read_number(config: ConfigLike, key: str) -> float:
    """Read one positive, finite number, turning any failure into this stage's error."""
    try:
        value = config.get(key)
    except Exception as error:
        raise AttackError(f"{key} is not available: {error}") from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AttackError(f"{key} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise AttackError(f"{key} must be a positive number, got {value!r}")
    return float(value)
