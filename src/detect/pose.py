"""
The setter's body around the set (FR-32).

Reads FR-10's setter and FR-30's set contact from a dataset and measures the
setter's body on every frame from ``pose.window_seconds`` before the contact up
to and including it: 17 keypoints in image pixels, each with its confidence
(schema 0.6.0, ``observations[].keypoints``). Added 2026-12-16 as the first
half of reading the body at the set, section 1's item 3; the features that
turn the keypoints into a set direction are a later stage.

The setter's pose is the one on his box
---------------------------------------
A pose model returns every person in the frame. The setter's is the pose whose
box overlaps the setter's observed box most, by intersection over union, when
that overlap is at least ``pose.min_box_overlap`` and no other pose's reaches
it: two poses on one box are a setter overlapping another player, and which is
which is not decided by a margin nobody measured. Such a frame, and a frame
where the setter has no box or no pose overlaps it enough, stays unmeasured
and is counted in the notes. Measured 2026-12-16 on the 18 USA - Brazil sets
over the second before each: the best overlap 0.64-0.99 (median 0.94), the
runner-up at most 0.60 (p99 0.48), so two of 499 frames were ambiguous at 0.5.

Pose boxes come from the pose model, not FR-2: the model's own box is the one
its keypoints belong to.

What it reports
---------------
- Resolved when any frame of the window was measured; ``poses`` maps frame
  index to the 17 keypoints, ``coverage`` is the share of the window's frames
  measured.
- Unresolved, saying why: no set contact (FR-30 has not run, found no setter
  contact or could not decide), not exactly one analysed-side SETTER, or no
  frame measured.

Confidence is not computed: what the keypoints are worth is the features'
question, and each keypoint carries the model's own confidence. Stages report;
only wiring raises: a dataset with no analysed team, or an image missing for a
frame the stage asked for, raises ``PoseError``.

What it deliberately does not do
--------------------------------
It does not find the setter (FR-10) or the set (FR-30), and measures no one but
the setter and nothing after the contact. It computes no feature and no
direction. It does not correct for the camera: keypoints are image pixels.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol, Sequence

from src.dataset.schema import (
    KEYPOINT_NAMES,
    Dataset,
    Keypoint,
    PlayerRole,
    Rect,
)

CONFIG_KEY_WINDOW = "pose.window_seconds"
CONFIG_KEY_MIN_CONFIDENCE = "pose.min_confidence"
CONFIG_KEY_MIN_OVERLAP = "pose.min_box_overlap"


class PoseError(Exception):
    """Raised when the stage is wired wrongly, never because no pose was found."""


class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""

    def get(self, key: str) -> Any:
        """Return the value stored under a dotted key."""
        ...


class PoseFinder(Protocol):
    """A pose model, as this stage needs it."""

    def poses(
        self, image: Any
    ) -> Sequence[tuple[Rect, float, Sequence[tuple[float, float, float]]]]:
        """Return every pose in one image: a box, a confidence and its (x, y, confidence) points.

        The stage checks there are 17 only on poses at or above
        ``pose.min_confidence``; the others it ignores whole.
        """
        ...


@dataclass(frozen=True)
class PoseResult:
    """The setter's keypoints around the set in one clip, or why there are none."""

    is_resolved: bool
    notes: tuple[str, ...]
    setter_track: Optional[int] = None
    window: tuple[int, ...] = ()
    poses: Mapping[int, tuple[Keypoint, ...]] = dataclasses.field(default_factory=dict)

    @property
    def coverage(self) -> float:
        """Return the share of the window's frames measured; 0.0 with no window."""
        return len(self.poses) / len(self.window) if self.window else 0.0


class SetterPose:
    """Measures the setter's body on the frames before the set (FR-32)."""

    def __init__(self, config: ConfigLike) -> None:
        """Read every threshold up front so an unset key fails here, not mid-clip."""
        self._window = _read_number(config, CONFIG_KEY_WINDOW)
        self._min_confidence = _read_number(config, CONFIG_KEY_MIN_CONFIDENCE, upper=1.0)
        self._min_overlap = _read_number(config, CONFIG_KEY_MIN_OVERLAP, upper=1.0)

    @property
    def min_confidence(self) -> float:
        """Return the confidence below which the pose model's person is ignored."""
        return self._min_confidence

    def frames_needed(self, dataset: Dataset) -> tuple[int, ...]:
        """Return the frames whose images ``measure`` needs, in order; none when it cannot run.

        These are the window's frames where the setter has a box, so the
        composition root decodes only those.
        """
        plan = self._plan(dataset)
        if isinstance(plan, str):
            return ()
        _, window, boxes = plan
        return tuple(index for index in window if index in boxes)

    def measure(
        self, dataset: Dataset, images: Mapping[int, Any], finder: PoseFinder
    ) -> PoseResult:
        """Measure the setter's pose on each frame ``frames_needed`` names."""
        plan = self._plan(dataset)
        if isinstance(plan, str):
            return PoseResult(is_resolved=False, notes=(plan,))
        setter, window, boxes = plan
        poses: dict[int, tuple[Keypoint, ...]] = {}
        unboxed = 0
        unmatched = 0
        ambiguous = 0
        for index in window:
            box = boxes.get(index)
            if box is None:
                unboxed += 1
                continue
            if index not in images:
                raise PoseError(
                    f"no image was given for frame {index}, which frames_needed names"
                )
            overlaps = []
            for pose_box, confidence, points in finder.poses(images[index]):
                if confidence < self._min_confidence:
                    continue
                if len(points) != len(KEYPOINT_NAMES):
                    raise PoseError(
                        f"the pose finder returned {len(points)} keypoints in frame "
                        f"{index}; the schema holds {len(KEYPOINT_NAMES)}"
                    )
                overlap = _overlap(pose_box, box)
                if overlap >= self._min_overlap:
                    overlaps.append((overlap, points))
            if not overlaps:
                unmatched += 1
                continue
            if len(overlaps) > 1:
                ambiguous += 1
                continue
            poses[index] = tuple(
                Keypoint(x=float(x), y=float(y), confidence=float(score))
                for x, y, score in overlaps[0][1]
            )
        notes = (
            f"setter track {setter}: {len(poses)} of {len(window)} frames from "
            f"{window[0]} to {window[-1]} measured; {unboxed} without his box, "
            f"{unmatched} with no pose overlapping it {self._min_overlap:g} or more, "
            f"{ambiguous} with more than one",
        )
        return PoseResult(
            is_resolved=bool(poses),
            notes=notes,
            setter_track=setter,
            window=window,
            poses=poses,
        )

    # -- Internals ------------------------------------------------------------

    def _plan(
        self, dataset: Dataset
    ) -> str | tuple[int, tuple[int, ...], dict[int, Rect]]:
        """Return the setter, the window's frames and his boxes, or why there are none."""
        team = dataset.analysed_team()
        if team is None:
            raise PoseError(
                "dataset has no team marked as analysed; team separation must run "
                "before the pose"
            )
        if dataset.set_contact is None:
            return "no set contact: FR-30 has not run, found no setter contact or could not decide"
        setters = [
            player.track_id
            for player in dataset.players
            if player.team is team.side and player.role is PlayerRole.SETTER
        ]
        if len(setters) != 1:
            return (
                f"{len(setters)} analysed-side tracks are marked SETTER; FR-10 names "
                f"exactly one when it resolves"
            )
        times = {frame.index: frame.timestamp for frame in dataset.frames}
        if dataset.set_contact not in times:
            return f"set contact frame {dataset.set_contact} is not in this clip"
        end = times[dataset.set_contact]
        # The window's start is inclusive through isclose: a plain <= loses that
        # frame to float rounding on some contact frames, as FR-10's did.
        window = tuple(
            sorted(
                index
                for index, time in times.items()
                if time <= end
                and (end - time <= self._window or math.isclose(end - time, self._window))
            )
        )
        in_window = set(window)
        boxes = {
            observation.frame_index: observation.bounding_box
            for observation in dataset.observations
            if observation.track_id == setters[0] and observation.frame_index in in_window
        }
        return setters[0], window, boxes


def apply_pose(dataset: Dataset, result: PoseResult) -> Dataset:
    """Return a copy of the dataset with the setter's keypoints on his observations.

    Every other observation's keypoints are cleared: a pose from an earlier run
    would be a claim this run did not make.
    """
    observations = [
        dataclasses.replace(
            observation,
            keypoints=(
                result.poses.get(observation.frame_index)
                if observation.track_id == result.setter_track
                and result.setter_track is not None
                else None
            ),
        )
        for observation in dataset.observations
    ]
    return dataclasses.replace(dataset, observations=observations)


def _overlap(a: Rect, b: Rect) -> float:
    """Return the intersection over union of two boxes; 0.0 when either is empty."""
    width = min(a.x + a.width, b.x + b.width) - max(a.x, b.x)
    height = min(a.y + a.height, b.y + b.height) - max(a.y, b.y)
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    union = a.width * a.height + b.width * b.height - shared
    return shared / union if union > 0 else 0.0


def _read_number(config: ConfigLike, key: str, upper: Optional[float] = None) -> float:
    """Read one positive, finite number, at most ``upper`` when given."""
    try:
        value = config.get(key)
    except Exception as error:
        raise PoseError(f"{key} is not available: {error}") from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PoseError(f"{key} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0 or (upper is not None and value > upper):
        bound = "" if upper is None else f" and at most {upper:g}"
        raise PoseError(f"{key} must be a positive number{bound}, got {value!r}")
    return float(value)
