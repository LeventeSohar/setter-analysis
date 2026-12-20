"""
Set contact (FR-30).

Reads FR-3's ball path, FR-29's serve contact and FR-10's setter from a dataset
and says when the setter touched the second ball, or that he did not. Every
attack-zone feature is measured at the frame it returns (RQ2).

The set is where the ball turns at the setter's hands
------------------------------------------------------
The ball falls onto the setter and leaves rising, so on its image path the set
is a lowest point between a fall and a rise. A pass, a dig or a ball off the
block is one too, so a reversal is the set only where the ball is at the
setter's hands: within ``set.max_reach_box_widths`` of his box's centre line,
and between ``set.max_above_box_top`` box heights above the top of his box and
``set.max_below_box_top`` below it. Measured on the rotation clips, at the
three sets the ball sits -0.23 to +0.01 box widths across and -0.04 to +0.10
box heights below the top; every other reversal lies 1.33 box widths or more
away, or 0.53 box heights or more below the top.

A reversal is the image row's largest value with a fall and a rise of at
least ``set.min_reversal_pixels`` within ``set.reversal_window_seconds`` either
side (measured at the sets: falls 103-195 px, rises 81-123). Only reversals after
serve contact count. The setter is the analysed side's player FR-10 marked
SETTER; his box is the observation nearest the reversal, within
``set.max_frame_offset_seconds``. When FR-10 named nobody (a near tie), there
is no setter's box, and only the ball can name one (the last section).

What it reports
---------------
- The first reversal at the setter's hands: resolved, ``set_contact`` that
  frame, ``setter_touched`` True.
- No reversal at his hands, none at another player's near the net
  (below), and the setter seen at every reversal: resolved,
  ``setter_touched`` False. The developer's ground truth has two such clips
  (rotation_1 and rotation_4).
- No reversal at his hands and the first at another analysed player's hands
  near the net (below) within the naming window after the serve: resolved,
  that player named the setter (``named_by_ball``; see the last section).
- Unresolved, saying why: no serve contact, two setters, no ball path; with
  no setter from FR-10, no other player at the ball in the naming window; a
  reversal at another analysed player's hands, not the libero's, no more than
  ``set.max_short_of_net_metres`` short of the net, outside the naming
  window, with none at the setter's (``other_frame`` and ``other_track`` name
  the first); or a reversal where
  the setter was not seen and none at his hands, so his touch cannot be ruled
  out (rotation_6, where his track ends at frame 205 and the
  set is at 213).

Confidence is not computed: the decision is a containment, and the margins are
reported in the notes. Stages report; only wiring raises: a dataset with no
analysed team raises ``SetContactError``.

What it deliberately does not do
--------------------------------
It does not find the ball (FR-3) or the setter (FR-10), and does not say where
the set goes. A set taken by another player near the net names him the setter
inside the naming window and makes the result unresolved outside it (below);
further back it is "no setter contact".

Another player at the ball is a doubt, not an answer
----------------------------------------------------
Added 2026-12-16, by the developer's choice. On USA - Bulgaria a set at another
player's hands meant one of three things: FR-10 named the wrong player
(rally_0124, 0116 and 0136, where #17 or #1 was named and #11 set), FR-5 gave
the setter's track to a teammate before the set (0041, 0020, 0085), or another
player set, a rally the developer discards (0184, where that player stood
7.2 m short of the net, so the check below does not see it). From the ball alone
these cannot be told apart, and "no setter contact" would hand the clip on as
an answer, so the stage reports unresolved and names the frame and player for
review. Measured on the USA clips: every set FR-30 found was taken 4.13 m or
less short of the net (0065), the setter's feet past it when he jumps; passes
and digs on the clips checked as no setter contact lie 3.44 m (0164) to 7.5 m
short. No distance separates them all, and the stage did not then name the
set from this; it only refused to say "no setter contact". Time after the
serve does separate them on the training matches, which the next section uses.

The ball names the setter, in a window after the serve
------------------------------------------------------
Added 2026-12-20, by the developer's go-ahead after the coverage diagnosis
(CONTEXT.md section 7): of the 96 labelled training sets, 23 stopped here
undecided, and in 18 the reversal found was within 5 frames of the reviewed
contact; the set was found, only its setter was in doubt (FR-10 named the
wrong player, or FR-5 gave the setter a new id before the set). So when that
other player's reversal comes between ``set.min_named_seconds_after_serve``
and ``set.max_named_seconds_after_serve`` after serve contact, he is named the
setter: resolved, ``set_contact`` that frame, ``setter_touched`` True,
``setter_track`` his track, ``named_by_ball`` True, and ``apply_set_contact``
moves the SETTER role to him. Measured on the training matches before
choosing: the 16 such reversals at the reviewed set lie 2.13-2.90 s after the
serve; the cases it must not name lie outside, two passes on clips with no
setter contact at 0.60 and 1.00 s, a late touch at 8.60 s and later touches in
three labelled rallies at 3.10, 7.93 and 9.80 s. 1.5 and 3.0 are starting
values; the upper gap is narrow (2.90 against 3.10). Outside the window the
result stays unresolved, as before. Since 2026-12-20 the same rule runs when FR-10 named nobody, a lead under
``setter.ambiguity_margin`` (7 of the 66 labelled USA sets): the first
reversal at any analysed player's hands near the net, in the window, names
him; outside it, or with none, the result is unresolved, never "no setter
contact", since nobody's touch can be ruled out. Who sets is decided by the
ball only here; a set by a player other than the setter, which the developer discards,
is named as the setter's when it falls in the window.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Optional, Protocol, Sequence

from src.courtmodel.model import CourtModel
from src.dataset.schema import CourtSide, Dataset, PlayerRole, Point

CONFIG_KEY_MIN_REVERSAL = "set.min_reversal_pixels"
CONFIG_KEY_REVERSAL_WINDOW = "set.reversal_window_seconds"
CONFIG_KEY_MAX_REACH = "set.max_reach_box_widths"
CONFIG_KEY_MAX_ABOVE = "set.max_above_box_top"
CONFIG_KEY_MAX_BELOW = "set.max_below_box_top"
CONFIG_KEY_MAX_OFFSET = "set.max_frame_offset_seconds"
CONFIG_KEY_MAX_SHORT_OF_NET = "set.max_short_of_net_metres"
CONFIG_KEY_MIN_NAMED = "set.min_named_seconds_after_serve"
CONFIG_KEY_MAX_NAMED = "set.max_named_seconds_after_serve"


class SetContactError(Exception):
    """Raised when the stage is wired wrongly: bad config, or no analysed team."""


class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""

    def get(self, key: str) -> Any:
        """Return the value stored under a dotted key."""
        ...


@dataclass(frozen=True)
class Reversal:
    """One lowest point of the ball's image path, and where the setter was.

    ``across`` is the ball's offset from the setter box's centre line in box
    widths, ``below_top`` its distance below the box's top in box heights
    (negative above it); both None when the setter was not seen.
    """

    frame_index: int
    position: Point
    fall: float
    rise: float
    across: Optional[float] = None
    below_top: Optional[float] = None

    @property
    def setter_seen(self) -> bool:
        """Return whether the setter's box was found near this reversal."""
        return self.across is not None


@dataclass(frozen=True)
class SetContactResult:
    """The setter's contact in one clip, that he made none, or why neither."""

    is_resolved: bool
    notes: tuple[str, ...]
    set_contact: Optional[int] = None
    setter_touched: Optional[bool] = None
    setter_track: Optional[int] = None
    reversals: tuple[Reversal, ...] = ()
    other_frame: Optional[int] = None
    other_track: Optional[int] = None
    named_by_ball: bool = False


class SetContactDetector:
    """Finds the setter's contact on the ball's path (FR-30)."""

    def __init__(self, config: ConfigLike, court: Optional[CourtModel] = None) -> None:
        """Read every threshold up front so an unset key fails here, not mid-clip."""
        self._court = CourtModel() if court is None else court
        self._min_reversal = _read_number(config, CONFIG_KEY_MIN_REVERSAL)
        self._window = _read_number(config, CONFIG_KEY_REVERSAL_WINDOW)
        self._max_reach = _read_number(config, CONFIG_KEY_MAX_REACH)
        self._max_above = _read_number(config, CONFIG_KEY_MAX_ABOVE)
        self._max_below = _read_number(config, CONFIG_KEY_MAX_BELOW)
        self._max_offset = _read_number(config, CONFIG_KEY_MAX_OFFSET)
        self._max_short = _read_number(config, CONFIG_KEY_MAX_SHORT_OF_NET)
        self._min_named = _read_number(config, CONFIG_KEY_MIN_NAMED)
        self._max_named = _read_number(config, CONFIG_KEY_MAX_NAMED)
        if not self._min_named < self._max_named:
            raise SetContactError(
                f"{CONFIG_KEY_MIN_NAMED} ({self._min_named:g}) must be below "
                f"{CONFIG_KEY_MAX_NAMED} ({self._max_named:g})"
            )

    def detect(self, dataset: Dataset) -> SetContactResult:
        """Find the setter's contact in one clip."""
        team = dataset.analysed_team()
        if team is None:
            raise SetContactError(
                "dataset has no team marked as analysed; team separation must "
                "run before set contact"
            )
        if dataset.serve_contact is None:
            return _unresolved("no serve contact: the set is looked for after the serve")
        setters = [
            player.track_id
            for player in dataset.players
            if player.team is team.side and player.role is PlayerRole.SETTER
        ]
        if len(setters) > 1:
            return _unresolved(
                f"{len(setters)} analysed-side tracks are marked SETTER; FR-10 "
                f"names exactly one when it resolves"
            )
        setter = setters[0] if setters else None
        times = {frame.index: frame.timestamp for frame in dataset.frames}
        if dataset.serve_contact not in times:
            return _unresolved(f"serve contact frame {dataset.serve_contact} is not in this clip")
        start = times[dataset.serve_contact]
        path = sorted(
            (frame.index, frame.ball_position)
            for frame in dataset.frames
            if frame.ball_position is not None and frame.timestamp > start
        )
        if not path:
            return _unresolved(
                "no ball position after serve contact: FR-3 has not run, or found no path",
                setter=setter,
            )

        boxes = (
            {} if setter is None
            else {o.frame_index: o.bounding_box for o in dataset.observations_for_track(setter)}
        )
        reversals = [
            self._place(reversal, boxes, times) for reversal in self._reversals(path, times)
        ]
        listed = "; ".join(_describe(reversal) for reversal in reversals) or "none"
        for reversal in reversals:
            if self._at_hands(reversal):
                return SetContactResult(
                    is_resolved=True,
                    notes=(
                        f"the ball turns at the setter's hands (track {setter}) at "
                        f"frame {reversal.frame_index}: reversals {listed}",
                    ),
                    set_contact=reversal.frame_index,
                    setter_touched=True,
                    setter_track=setter,
                    reversals=tuple(reversals),
                )
        other = self._other_at_hands(dataset, team.side, reversals, times)
        if other is not None:
            frame, track, short = other
            after = times[frame] - start
            whose = (
                "FR-10 named no setter" if setter is None
                else f"never at FR-10's setter's (track {setter})"
            )
            if self._min_named <= after <= self._max_named:
                return SetContactResult(
                    is_resolved=True,
                    notes=(
                        f"the ball turns at frame {frame} at the hands of track {track}, "
                        f"{short:.2f} m short of the net, {after:.2f} s after serve contact, "
                        f"and {whose}: the ball names "
                        f"track {track} the setter; reversals {listed}",
                    ),
                    set_contact=frame,
                    setter_touched=True,
                    setter_track=track,
                    reversals=tuple(reversals),
                    other_frame=frame,
                    other_track=track,
                    named_by_ball=True,
                )
            return SetContactResult(
                is_resolved=False,
                notes=(
                    f"the ball turns at frame {frame} at the hands of track {track}, "
                    f"{short:.2f} m short of the net, {after:.2f} s after serve contact "
                    f"(outside the {self._min_named:g}-{self._max_named:g} s in which the "
                    f"ball names the setter), and "
                    + (
                        "FR-10 named no setter, so the set is given to nobody; "
                        if setter is None
                        else f"never at the setter's (track {setter}): another player "
                        f"set, or the setter is misnamed; "
                    )
                    + f"reversals {listed}",
                ),
                setter_track=setter,
                reversals=tuple(reversals),
                other_frame=frame,
                other_track=track,
            )
        if setter is None:
            return _unresolved(
                f"FR-10 named no setter, and the ball turns at no other analysed "
                f"player's hands near the net: reversals {listed}",
                reversals=tuple(reversals),
            )
        unseen = [reversal.frame_index for reversal in reversals if not reversal.setter_seen]
        if unseen:
            return _unresolved(
                f"the setter (track {setter}) was not seen at reversals {unseen}, so "
                f"his touch cannot be ruled out: reversals {listed}",
                setter=setter,
                reversals=tuple(reversals),
            )
        return SetContactResult(
            is_resolved=True,
            notes=(
                f"no reversal of the ball is at the setter's hands (track {setter}), "
                f"who was seen at every one: reversals {listed}",
            ),
            setter_touched=False,
            setter_track=setter,
            reversals=tuple(reversals),
        )

    # -- Internals ------------------------------------------------------------

    def _reversals(
        self, path: Sequence[tuple[int, Point]], times: dict[int, float]
    ) -> list[Reversal]:
        """Return every lowest point of the path with a large enough fall and rise.

        Image rows grow downwards, so the ball's lowest point is its largest
        row. A point is a reversal when no point within the window either side
        is lower, and the highest point on each side is at least the minimum
        above it; the earliest wins among equal neighbours.
        """
        found = []
        for index, (frame, point) in enumerate(path):
            now = times[frame]
            before = [
                p for f, p in path[:index] if now - times[f] <= self._window
            ]
            after = [
                p for f, p in path[index + 1 :] if times[f] - now <= self._window
            ]
            if not before or not after:
                continue
            if any(p.y >= point.y for p in before) or any(p.y > point.y for p in after):
                continue
            fall = point.y - min(p.y for p in before)
            rise = point.y - min(p.y for p in after)
            if fall >= self._min_reversal and rise >= self._min_reversal:
                found.append(Reversal(frame_index=frame, position=point, fall=fall, rise=rise))
        return found

    def _place(
        self, reversal: Reversal, boxes: dict[int, Any], times: dict[int, float]
    ) -> Reversal:
        """Return the reversal with the ball's place relative to the setter's box."""
        near = [
            frame
            for frame in boxes
            if frame in times
            and abs(times[frame] - times[reversal.frame_index]) <= self._max_offset
        ]
        if not near:
            return reversal
        frame = min(near, key=lambda f: (abs(times[f] - times[reversal.frame_index]), f))
        box = boxes[frame]
        across = (reversal.position.x - (box.x + box.width / 2.0)) / box.width
        below_top = (reversal.position.y - box.y) / box.height
        return dataclasses.replace(reversal, across=across, below_top=below_top)

    def _other_at_hands(
        self,
        dataset: Dataset,
        side: CourtSide,
        reversals: Sequence[Reversal],
        times: dict[int, float],
    ) -> Optional[tuple[int, int, float]]:
        """Return the first reversal at another analysed player's hands near the net.

        Another player is any analysed-side track but the libero's (the
        setter's cannot reach here); near the net is no more than
        ``set.max_short_of_net_metres`` short of it, from his court position nearest the reversal. Any
        position past the net counts, however deep: an airborne player's feet
        project past it, and the stage does not bound how far. Several at
        one reversal: the nearest the box's centre line, then the lower track
        id. Returns the frame, the track and metres short of the net.
        """
        others = sorted(
            player.track_id
            for player in dataset.players
            if player.team is side
            and player.role is not PlayerRole.LIBERO
            # The setter needs no exclusion: a reversal at his hands has
            # already returned the set before this runs.
        )
        tracks = {track: dataset.observations_for_track(track) for track in others}
        for reversal in reversals:
            found = []
            for track in others:
                observations = {o.frame_index: o for o in tracks[track]}
                placed = self._place(
                    dataclasses.replace(reversal, across=None, below_top=None),
                    {frame: o.bounding_box for frame, o in observations.items()},
                    times,
                )
                if not self._at_hands(placed):
                    continue
                nearest = min(
                    (frame for frame in observations if frame in times),
                    key=lambda f: (abs(times[f] - times[reversal.frame_index]), f),
                )
                short = self._short_of_net(observations[nearest].court_position, side)
                if short <= self._max_short:
                    found.append((abs(placed.across), track, short))
            if found:
                _, track, short = min(found)
                return reversal.frame_index, track, short
        return None

    def _short_of_net(self, position: Point, side: CourtSide) -> float:
        """Return metres short of the net on the side's own half; negative past it."""
        distance = self._court.distance_to_net(position)
        return distance if self._court.side_of(position) is side else -distance

    def _at_hands(self, reversal: Reversal) -> bool:
        """Return whether a reversal's ball is at the setter's hands."""
        if not reversal.setter_seen:
            return False
        return (
            abs(reversal.across) <= self._max_reach
            and -self._max_above <= reversal.below_top <= self._max_below
        )


def apply_set_contact(dataset: Dataset, result: SetContactResult) -> Dataset:
    """Return a copy of the dataset with ``set_contact`` and ``setter_touched`` set.

    Unresolved clears both: a value from an earlier run would be a claim this
    run did not make. When the ball named the setter, the SETTER role moves to
    his track and every other analysed-side SETTER becomes UNKNOWN, so the
    stages after this one read the player who set; a named track that is not
    an analysed-side player, or is the libero, leaves the roles as they are.
    """
    players = dataset.players
    team = dataset.analysed_team()
    side = None if team is None else team.side
    named = next((p for p in players if p.track_id == result.setter_track), None)
    if (
        result.named_by_ball
        and named is not None
        and named.team is side
        and side is not None
        and named.role is not PlayerRole.LIBERO
    ):
        players = [
            dataclasses.replace(player, role=PlayerRole.SETTER)
            if player.track_id == result.setter_track
            else dataclasses.replace(player, role=PlayerRole.UNKNOWN)
            if player.team is side and player.role is PlayerRole.SETTER
            else player
            for player in players
        ]
    return dataclasses.replace(
        dataset,
        set_contact=result.set_contact,
        setter_touched=result.setter_touched,
        players=players,
    )


def _unresolved(
    note: str, setter: Optional[int] = None, reversals: tuple[Reversal, ...] = ()
) -> SetContactResult:
    """Return a result reporting that the setter's contact could not be decided."""
    return SetContactResult(
        is_resolved=False, notes=(note,), setter_track=setter, reversals=reversals
    )


def _describe(reversal: Reversal) -> str:
    """Return one line for a reversal and where the ball was against the setter."""
    where = (
        "setter not seen"
        if not reversal.setter_seen
        else f"{reversal.across:+.2f} box widths across, {reversal.below_top:+.2f} "
        f"box heights below his box's top"
    )
    return (
        f"frame {reversal.frame_index} (fall {reversal.fall:.0f} px, rise "
        f"{reversal.rise:.0f} px, {where})"
    )


def _read_number(config: ConfigLike, key: str) -> float:
    """Read one positive, finite number, turning any failure into this stage's error."""
    try:
        value = config.get(key)
    except Exception as error:
        raise SetContactError(f"{key} is not available: {error}") from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SetContactError(f"{key} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise SetContactError(f"{key} must be a positive number, got {value!r}")
    return float(value)
