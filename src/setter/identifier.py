"""
Setter identification (FR-10), from movement alone.

Reads a dataset whose tracks carry FR-8's team and libero and FR-29's serve
contact, and names the analysed team's setter: the player who goes to the
setting zone and takes the second ball.

Why movement alone
------------------
Until 2025 the receiving team had to stand in rotation order at the serve, so
FR-9 could slot the receivers by the overlap rule and the libero's slot narrowed
the setter to two candidates (section 13, stages D and E). The FIVB rule changed:
the receiving team can no longer commit a positional fault, and receivers stand
anywhere. On rally_0011 (VNL 2026) the setter, #11, is in the back row and
stands at the net, nearer it than every front-row player, which the old rule
would have called a fault. Slots read from receivers no longer mean anything, so
this stage reads none (decided by the developer 2026-12-14).

What the setter does is still fixed: after the serve he goes to the setting zone
and stays near it until he sets. So every analysed-side track except the
libero's that is seen in at least ``setter.min_seen_fraction`` of the frames in
the ``setter.convergence_window_seconds`` after serve contact is a candidate,
and candidates are ranked by their median distance to the setting zone over
that window. The median absorbs a jump and a bad frame. The first is the setter
when it leads its nearest rival by at least ``setter.ambiguity_margin``.

A rival must be seen in at least one frame of the window together with the
first. FR-5 splits one player into several tracks, one after another: on
rotation_3 #11 is track 13 until frame 165 and track 18 from 166, both near the
zone, and ranked as rivals they made the lead 0.19 m. Two tracks that never
share a frame may be one player; two that do are two. Candidates nearer than
the rival that never share a frame with the first are named in the note and
given no role but UNKNOWN.

Measured over 1.5 s: on rally_0001 the setter's median is 1.73 m and the next
candidate's 6.72 m; on rally_0011, 2.06 m and 3.13 m (#17, at the net on the
right).

What it reports
---------------
Unresolved, with every candidate named, when there is no serve contact, the
contact frame is not in the clip, fewer than two candidates qualify (nothing
could contradict one), or the lead is under the margin. Confidence is how far
the lead cleared the margin, as a fraction of it, capped at 1.

Roles: the setter is SETTER and every other analysed-side track except the
libero's UNKNOWN, because the stage ran and placed none of them. The rotation
and the other roles are not derived: without slots there is nothing to derive
them from.

Every court dimension comes from CourtModel (NFR-R5) and every threshold from
the config object (NFR-R4), duck-typed on ``get(key)`` so this module imports
no other stage (NFR-R6). Stages report; only wiring raises: a dataset with no
analysed team raises ``SetterError``.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Optional, Protocol

from src.courtmodel.model import CourtModel
from src.dataset.schema import CourtSide, Dataset, PlayerRole, Point

CONFIG_KEY_CONVERGENCE_WINDOW = "setter.convergence_window_seconds"
CONFIG_KEY_AMBIGUITY_MARGIN = "setter.ambiguity_margin"
CONFIG_KEY_MIN_SEEN_FRACTION = "setter.min_seen_fraction"


class SetterError(Exception):
    """Raised when the stage is wired wrongly: bad config, or no analysed team."""


class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""

    def get(self, key: str) -> Any:
        """Return the value stored under a dotted key."""
        ...


@dataclass(frozen=True)
class Candidate:
    """One analysed-side track seen through enough of the window after contact.

    ``distance`` is the median of its distances to the setting zone over the
    window, in metres; ``seen`` how many of the window's frames it was observed
    in, and ``frames`` which.
    """

    track_id: int
    distance: float
    seen: int
    frames: frozenset[int] = frozenset()


@dataclass(frozen=True)
class SetterResult:
    """The setter and the analysed side's roles for one clip, or why not."""

    side: Optional[CourtSide]
    is_resolved: bool
    confidence: float
    notes: tuple[str, ...]
    setter_track: Optional[int] = None
    candidates: tuple[Candidate, ...] = ()
    roles: dict[int, PlayerRole] = field(default_factory=dict)
    window: Optional[tuple[int, int]] = None

    def role_of(self, track_id: int) -> Optional[PlayerRole]:
        """Return the role given to a track, or None when it was given none."""
        return self.roles.get(track_id)


class SetterIdentifier:
    """Names the analysed side's setter from movement after serve contact (FR-10)."""

    def __init__(self, config: ConfigLike, court: Optional[CourtModel] = None) -> None:
        """Read every threshold up front so an unset key fails here, not mid-clip."""
        self._court = CourtModel() if court is None else court
        self._window_seconds = _read_number(config, CONFIG_KEY_CONVERGENCE_WINDOW)
        self._margin = _read_number(config, CONFIG_KEY_AMBIGUITY_MARGIN)
        self._min_seen = _read_number(config, CONFIG_KEY_MIN_SEEN_FRACTION)
        if self._min_seen > 1.0:
            raise SetterError(
                f"{CONFIG_KEY_MIN_SEEN_FRACTION} must be at most 1, got {self._min_seen!r}"
            )

    @property
    def court(self) -> CourtModel:
        """Return the court model this stage reads geometry from."""
        return self._court

    # -- Public API -----------------------------------------------------------

    def identify(self, dataset: Dataset) -> SetterResult:
        """Name the setter of the analysed side of one clip."""
        team = dataset.analysed_team()
        if team is None:
            raise SetterError(
                "dataset has no team marked as analysed; team separation must "
                "run before setter identification"
            )
        side = team.side
        if dataset.serve_contact is None:
            return _unresolved(
                side,
                "no serve contact: the setter is found by where he goes after "
                "the serve, and FR-29 has not found one",
            )
        times = {frame.index: frame.timestamp for frame in dataset.frames}
        if dataset.serve_contact not in times:
            return _unresolved(
                side,
                f"serve contact frame {dataset.serve_contact} is not a frame of this clip",
            )
        moment = times[dataset.serve_contact]
        window = sorted(
            index
            for index, timestamp in times.items()
            if moment < timestamp
            and (
                timestamp - moment < self._window_seconds
                or math.isclose(timestamp - moment, self._window_seconds)
            )
        )
        if not window:
            return _unresolved(side, "no frame follows serve contact in this clip")
        span = (window[0], window[-1])
        inside = set(window)
        zone = self._court.setting_zone_centre(side)

        candidates = []
        for player in dataset.players:
            if player.team is not side or player.role is PlayerRole.LIBERO:
                continue
            seen = [
                observation
                for observation in dataset.observations_for_track(player.track_id)
                if observation.frame_index in inside
            ]
            if seen and len(seen) >= self._min_seen * len(window):
                candidates.append(
                    Candidate(
                        track_id=player.track_id,
                        distance=float(
                            median(_distance(o.court_position, zone) for o in seen)
                        ),
                        seen=len(seen),
                        frames=frozenset(o.frame_index for o in seen),
                    )
                )
        candidates.sort(key=lambda candidate: (candidate.distance, candidate.track_id))
        ranked = tuple(candidates)
        listed = "; ".join(_describe(candidate, len(window)) for candidate in ranked)
        others = self._others(dataset, side)

        if len(ranked) < 2:
            return _unresolved(
                side,
                f"{len(ranked)} track(s) seen in at least {self._min_seen:.0%} of frames "
                f"{span[0]}-{span[1]}: the setter is named only against a rival, and "
                f"there is none" + (f" ({listed})" if listed else ""),
                candidates=ranked,
                window=span,
                roles={track_id: PlayerRole.UNKNOWN for track_id in others},
            )
        first = ranked[0]
        second = next((c for c in ranked[1:] if c.frames & first.frames), None)
        # Everything ranked ahead of the rival was skipped for sharing no frame.
        ahead = ranked[1:] if second is None else ranked[1 : ranked.index(second)]
        apart = [c.track_id for c in ahead]
        aside = (
            f"; tracks {apart} are never seen with track {first.track_id} and may be "
            f"the same player"
            if apart
            else ""
        )
        if second is None:
            return _unresolved(
                side,
                f"track {first.track_id} is nearest the setting zone after serve "
                f"contact, but no other candidate is seen in a frame with it, so "
                f"nothing shows a rival: {listed}{aside}",
                candidates=ranked,
                window=span,
                roles={track_id: PlayerRole.UNKNOWN for track_id in others},
            )
        lead = second.distance - first.distance
        if lead < self._margin:
            return _unresolved(
                side,
                f"track {first.track_id} is nearest the setting zone after serve "
                f"contact but leads track {second.track_id} by {lead:.2f} m, under "
                f"the {self._margin:g} m margin: {listed}{aside}",
                candidates=ranked,
                window=span,
                roles={track_id: PlayerRole.UNKNOWN for track_id in others},
            )
        roles = {track_id: PlayerRole.UNKNOWN for track_id in others}
        roles[first.track_id] = PlayerRole.SETTER
        return SetterResult(
            side=side,
            is_resolved=True,
            confidence=_clip(lead / self._margin - 1.0),
            notes=(
                f"track {first.track_id} stays nearest the setting zone over frames "
                f"{span[0]}-{span[1]} after serve contact, leading track "
                f"{second.track_id} by {lead:.2f} m: {listed}{aside}",
            ),
            setter_track=first.track_id,
            candidates=ranked,
            roles=roles,
            window=span,
        )

    # -- Internals ------------------------------------------------------------

    @staticmethod
    def _others(dataset: Dataset, side: CourtSide) -> list[int]:
        """Return every analysed-side track but the libero's."""
        return [
            player.track_id
            for player in dataset.players
            if player.team is side and player.role is not PlayerRole.LIBERO
        ]


def apply_roles(dataset: Dataset, result: SetterResult) -> Dataset:
    """Return a copy of the dataset with the result's roles written to its players.

    Only analysed-side players named in the result change; the libero and the
    other team keep theirs, whatever the result says. Resolved, the setter is
    SETTER and the rest UNKNOWN. Unresolved after measuring, all of them
    UNKNOWN: the stage ran and could not decide, which is not the same as not
    having run. Unresolved before measuring anything (no serve contact, or no
    frame after it) the result names no role, and nothing changes.
    """
    players = []
    for player in dataset.players:
        if (
            result.side is not None
            and player.team is result.side
            and player.role is not PlayerRole.LIBERO
            and player.track_id in result.roles
        ):
            players.append(dataclasses.replace(player, role=result.roles[player.track_id]))
        else:
            players.append(player)
    return dataclasses.replace(dataset, players=players)


def _unresolved(
    side: Optional[CourtSide],
    *notes: str,
    candidates: tuple[Candidate, ...] = (),
    window: Optional[tuple[int, int]] = None,
    roles: Optional[dict[int, PlayerRole]] = None,
) -> SetterResult:
    """Return a result reporting that the setter could not be named."""
    return SetterResult(
        side=side,
        is_resolved=False,
        confidence=0.0,
        notes=tuple(notes),
        candidates=candidates,
        window=window,
        roles={} if roles is None else roles,
    )


def _describe(candidate: Candidate, frames: int) -> str:
    """Return one line saying how near the zone a candidate stayed."""
    return (
        f"track {candidate.track_id} median {candidate.distance:.2f} m, "
        f"seen in {candidate.seen} of {frames} frames"
    )


def _read_number(config: ConfigLike, key: str) -> float:
    """Read one positive, finite number, turning any failure into this stage's error."""
    try:
        value = config.get(key)
    except Exception as error:
        raise SetterError(f"{key} is not available: {error}") from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SetterError(f"{key} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise SetterError(f"{key} must be a positive number, got {value!r}")
    return float(value)


def _distance(a: Point, b: Point) -> float:
    """Return the distance between two points in metres."""
    return math.hypot(a.x - b.x, a.y - b.y)


def _clip(value: float) -> float:
    """Return a value clipped to [0, 1]."""
    return min(1.0, max(0.0, value))
