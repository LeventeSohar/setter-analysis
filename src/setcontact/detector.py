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
``set.max_frame_offset_seconds``.

What it reports
---------------
- The first reversal at the setter's hands: resolved, ``set_contact`` that
  frame, ``setter_touched`` True.
- No reversal at his hands, and the setter seen at every reversal: resolved,
  ``setter_touched`` False. The developer's ground truth has two such clips
  (rotation_1 and rotation_4).
- Unresolved, saying why: no serve contact, no setter, no ball path, or a
  reversal where the setter was not seen and none at his hands, so his touch
  cannot be ruled out (rotation_6, where his track ends at frame 205 and the
  set is at 213).

Confidence is not computed: the decision is a containment, and the margins are
reported in the notes. Stages report; only wiring raises: a dataset with no
analysed team raises ``SetContactError``.

What it deliberately does not do
--------------------------------
It does not find the ball (FR-3) or the setter (FR-10), and does not say where
the set goes. A set taken by another player is not a setter contact.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Optional, Protocol, Sequence

from src.dataset.schema import Dataset, PlayerRole, Point

CONFIG_KEY_MIN_REVERSAL = "set.min_reversal_pixels"
CONFIG_KEY_REVERSAL_WINDOW = "set.reversal_window_seconds"
CONFIG_KEY_MAX_REACH = "set.max_reach_box_widths"
CONFIG_KEY_MAX_ABOVE = "set.max_above_box_top"
CONFIG_KEY_MAX_BELOW = "set.max_below_box_top"
CONFIG_KEY_MAX_OFFSET = "set.max_frame_offset_seconds"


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


class SetContactDetector:
    """Finds the setter's contact on the ball's path (FR-30)."""

    def __init__(self, config: ConfigLike) -> None:
        """Read every threshold up front so an unset key fails here, not mid-clip."""
        self._min_reversal = _read_number(config, CONFIG_KEY_MIN_REVERSAL)
        self._window = _read_number(config, CONFIG_KEY_REVERSAL_WINDOW)
        self._max_reach = _read_number(config, CONFIG_KEY_MAX_REACH)
        self._max_above = _read_number(config, CONFIG_KEY_MAX_ABOVE)
        self._max_below = _read_number(config, CONFIG_KEY_MAX_BELOW)
        self._max_offset = _read_number(config, CONFIG_KEY_MAX_OFFSET)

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
        if len(setters) != 1:
            return _unresolved(
                f"{len(setters)} analysed-side tracks are marked SETTER; FR-10 "
                f"names exactly one when it resolves"
            )
        setter = setters[0]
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

        boxes = {o.frame_index: o.bounding_box for o in dataset.observations_for_track(setter)}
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
    run did not make.
    """
    return dataclasses.replace(
        dataset, set_contact=result.set_contact, setter_touched=result.setter_touched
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
