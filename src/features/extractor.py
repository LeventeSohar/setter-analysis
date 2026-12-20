"""
The setter's features before the set (FR-33).

Reads FR-10's setter, FR-30's set contact, FR-32's keypoints and FR-6/7's
image-to-court transform from a dataset and measures two things about the
setter shortly before the set: how far he stands from the net, and which way
his shoulder line points on the court. These are the only predictors, by the
developer's decision of 2026-12-19, following the net-shoulders study of the
90 reviewed sets (``pose-results/net-shoulders-90``), whose windows and gates
this stage keeps.

Net distance
------------
The median of the setter's court position, metres short of the net on his own
side, over his observations from ``features.distance_window_start_seconds`` to
``features.distance_window_end_seconds`` before the contact (frames -17 to -10
at 30 fps, as in the study; the shipped values lie a fraction of a frame
outside those frames, so neither end rests on float rounding, but an end set
exactly on a frame time is kept through ``math.isclose``): an approach position taken before the jump, since
an airborne player's feet project metres off (CONTEXT.md section 7). Past the
net is negative. At least ``features.min_distance_frames`` observations.

When that window holds fewer, the earlier one from
``features.early_window_start_seconds`` to the window's start is used instead,
and ``position_window`` says "early" ("regular" otherwise; None, with
``distance_frames`` the regular window's count, when neither has enough). Added 2026-12-20
by the developer's choice (option A of three): of 11 USA sets with a setter
but no position, 7 have enough observations of him in the earlier second,
5 of them labelled; FR-5 gives his detections in the regular window to a
teammate's id near the net. The price, measured on 56 sets with both windows:
the earlier median differs by -0.01 m at the median, -0.76 to +0.35 m between
the quartiles and 4.3 m at most, since the setter is often still moving to the
setting spot. The flag lets an evaluation compare or exclude these.

Lateral position
----------------
The median, over the same observations, of how far across the court the
setter stands from his own team's left sideline (``CourtModel.
distance_from_team_left``): the study's ``court_x``, added 2026-12-19 by the
developer's choice after it scored 43 of the 90 reviewed sets, the only
measure above always-MIDDLE's 39. Measured whenever the net distance is.

Shoulder orientation, from 2D keypoints
---------------------------------------
Two points at the same height, projected through the floor homography, land on
a line parallel to the one joining them: the projection is a scaling about the
point below the camera, and a scaling keeps directions. So the shoulder line's
direction on the court comes from the two 2D shoulders and the transform alone,
with no depth and no camera model, provided the shoulders are level. They are
not exactly, and the camera magnifies a height difference about six times into
depth, so a setter square to the net reads turned. Measured 2026-12-19 on the
90 reviewed sets against the study's MediaPipe 3D angles over the same frames:
a median 15-17 degrees apart where MediaPipe reads the line 30 degrees or more
from the net, 29 degrees where it reads under 30, this stage reading 40 where
MediaPipe reads 15. Neither has 3D ground truth. Not corrected here.

On each frame from ``features.shoulder_window_seconds`` plus
``features.shoulder_end_seconds`` before the contact to
``features.shoulder_end_seconds`` before it (frames -10 to -3, as the study's
100 ms cutoff; the end must be positive, so the window never reaches the
contact frame itself), both shoulders at ``features.min_keypoint_confidence`` or more
are projected, and the frame counts when they lie at least
``features.min_shoulder_span_metres`` apart (under 0.25 m the two methods
differ by 35-38 degrees, above it by about 20). A shoulder line has no arrow,
so each frame's angle is doubled, the doubled angles are averaged as unit
vectors, and the mean is halved: an angle in -90 to 90 degrees from the line of
the net, 0 parallel to it, 90 pointing at it. It is kept with at least
``features.min_shoulder_frames`` frames and a mean vector at least
``features.min_shoulder_consistency`` long. The angle is measured with x across
the court and y towards the far baseline; for the far side both flip, a half
turn, which leaves a line's angle unchanged, so the side needs no handling.
Which of the two shoulders is which never matters, so the pose model's
unreliable left and right (CONTEXT.md section 7) do not either.

What it reports
---------------
Each feature is measured or not on its own: ``net_distance`` (with
``lateral_position``) and ``shoulder_angle`` (with ``shoulder_cos2`` and ``shoulder_sin2``, the doubled
angle's cosine and sine, the form a classifier should take) are None when not
measured, and the notes say why. Resolved when either was measured.
Unresolved, saying why: no set contact, not exactly one analysed-side SETTER, or
neither feature measured. No confidence is computed: the counts and the
consistency are reported for that. Stages report; only wiring raises: a dataset
with no analysed team raises ``FeatureError``.

What it deliberately does not do
--------------------------------
It does not find the setter (FR-10), the contact (FR-30) or the keypoints
(FR-32), predict a direction, use MediaPipe, or correct the bias above. It
writes nothing to the dataset: the features are cheap to recompute, and the
runner writes them to its table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Protocol, Sequence

from src.courtmodel.model import CourtModel
from src.dataset.schema import (
    KEYPOINT_NAMES,
    CourtSide,
    Dataset,
    PlayerObservation,
    PlayerRole,
    Point,
)

CONFIG_KEY_DISTANCE_START = "features.distance_window_start_seconds"
CONFIG_KEY_DISTANCE_END = "features.distance_window_end_seconds"
CONFIG_KEY_EARLY_START = "features.early_window_start_seconds"
CONFIG_KEY_MIN_DISTANCE_FRAMES = "features.min_distance_frames"
CONFIG_KEY_SHOULDER_END = "features.shoulder_end_seconds"
CONFIG_KEY_SHOULDER_WINDOW = "features.shoulder_window_seconds"
CONFIG_KEY_MIN_CONFIDENCE = "features.min_keypoint_confidence"
CONFIG_KEY_MIN_SPAN = "features.min_shoulder_span_metres"
CONFIG_KEY_MIN_SHOULDER_FRAMES = "features.min_shoulder_frames"
CONFIG_KEY_MIN_CONSISTENCY = "features.min_shoulder_consistency"

LEFT_SHOULDER = KEYPOINT_NAMES.index("left_shoulder")
RIGHT_SHOULDER = KEYPOINT_NAMES.index("right_shoulder")


class FeatureError(Exception):
    """Raised when the stage is wired wrongly: bad config, or no analysed team."""


class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""

    def get(self, key: str) -> Any:
        """Return the value stored under a dotted key."""
        ...


@dataclass(frozen=True)
class FeatureResult:
    """The setter's net distance and shoulder orientation before the set, or why not."""

    is_resolved: bool
    notes: tuple[str, ...]
    setter_track: Optional[int] = None
    net_distance: Optional[float] = None
    lateral_position: Optional[float] = None
    distance_frames: int = 0
    position_window: Optional[str] = None
    shoulder_angle: Optional[float] = None
    shoulder_cos2: Optional[float] = None
    shoulder_sin2: Optional[float] = None
    shoulder_frames: int = 0
    shoulder_consistency: Optional[float] = None


class FeatureExtractor:
    """Measures the setter's net distance and shoulder orientation (FR-33)."""

    def __init__(self, config: ConfigLike, court: Optional[CourtModel] = None) -> None:
        """Read every threshold up front so an unset key fails here, not mid-clip."""
        self._court = CourtModel() if court is None else court
        self._distance_start = _read_number(config, CONFIG_KEY_DISTANCE_START)
        self._distance_end = _read_number(config, CONFIG_KEY_DISTANCE_END)
        if self._distance_end >= self._distance_start:
            raise FeatureError(
                f"{CONFIG_KEY_DISTANCE_END} must be less than {CONFIG_KEY_DISTANCE_START}, "
                f"got {self._distance_end!r} and {self._distance_start!r}"
            )
        self._early_start = _read_number(config, CONFIG_KEY_EARLY_START)
        if self._early_start <= self._distance_start:
            raise FeatureError(
                f"{CONFIG_KEY_EARLY_START} must be greater than {CONFIG_KEY_DISTANCE_START}, "
                f"got {self._early_start!r} and {self._distance_start!r}"
            )
        self._min_distance_frames = _read_count(config, CONFIG_KEY_MIN_DISTANCE_FRAMES)
        self._shoulder_end = _read_number(config, CONFIG_KEY_SHOULDER_END)
        self._shoulder_window = _read_number(config, CONFIG_KEY_SHOULDER_WINDOW)
        self._min_confidence = _read_number(config, CONFIG_KEY_MIN_CONFIDENCE, upper=1.0)
        self._min_span = _read_number(config, CONFIG_KEY_MIN_SPAN)
        self._min_shoulder_frames = _read_count(config, CONFIG_KEY_MIN_SHOULDER_FRAMES)
        self._min_consistency = _read_number(config, CONFIG_KEY_MIN_CONSISTENCY, upper=1.0)

    def extract(self, dataset: Dataset) -> FeatureResult:
        """Measure both features in one clip."""
        team = dataset.analysed_team()
        if team is None:
            raise FeatureError(
                "dataset has no team marked as analysed; team separation must run "
                "before the features"
            )
        if dataset.set_contact is None:
            return FeatureResult(
                is_resolved=False,
                notes=("no set contact: FR-30 has not run, found no setter contact or could not decide",),
            )
        setters = [
            player.track_id
            for player in dataset.players
            if player.team is team.side and player.role is PlayerRole.SETTER
        ]
        if len(setters) != 1:
            return FeatureResult(
                is_resolved=False,
                notes=(
                    f"{len(setters)} analysed-side tracks are marked SETTER; FR-10 names "
                    f"exactly one when it resolves",
                ),
            )
        setter = setters[0]
        times = {frame.index: frame.timestamp for frame in dataset.frames}
        if dataset.set_contact not in times:
            return FeatureResult(
                is_resolved=False,
                notes=(f"set contact frame {dataset.set_contact} is not in this clip",),
                setter_track=setter,
            )
        contact = times[dataset.set_contact]
        observations = [
            observation
            for observation in dataset.observations_for_track(setter)
            if observation.frame_index in times
        ]

        before = {o.frame_index: contact - times[o.frame_index] for o in observations}
        in_distance = [
            o
            for o in observations
            if _within(before[o.frame_index], self._distance_end, self._distance_start)
        ]
        window = "regular"
        regular_count = len(in_distance)
        if regular_count < self._min_distance_frames:
            in_distance = [
                o
                for o in observations
                if _within(before[o.frame_index], self._distance_start, self._early_start)
                and not math.isclose(before[o.frame_index], self._distance_start)
            ]
            window = "early"
        distances = sorted(self._short_of_net(o.court_position, team.side) for o in in_distance)
        laterals = sorted(
            self._court.distance_from_team_left(o.court_position, team.side) for o in in_distance
        )
        enough = len(distances) >= self._min_distance_frames
        net_distance = _median(distances) if enough else None
        lateral = _median(laterals) if enough else None
        if enough and window == "regular":
            distance_note = (
                f"net distance {net_distance:.2f} m short of the net and {lateral:.2f} m from the "
                f"team's left sideline, medians of {len(distances)} observations"
            )
        elif enough:
            distance_note = (
                f"net distance {net_distance:.2f} m short of the net and {lateral:.2f} m from the "
                f"team's left sideline, medians of {len(distances)} observations from the early "
                f"window, {self._early_start:g} to {self._distance_start:g} s before the contact "
                f"({regular_count} in the regular one)"
            )
        else:
            distance_note = (
                f"no net distance: {regular_count} setter observations from "
                f"{self._distance_start:g} to {self._distance_end:g} s before the contact and "
                f"{len(distances)} from {self._early_start:g} to {self._distance_start:g} s, "
                f"{self._min_distance_frames} needed"
            )

        transform = dataset.calibration.transform if dataset.calibration is not None else None
        in_shoulder = [
            o
            for o in observations
            if _within(
                before[o.frame_index],
                self._shoulder_end,
                self._shoulder_end + self._shoulder_window,
            )
        ]
        angles = (
            [a for a in (self._angle(o, transform) for o in in_shoulder) if a is not None]
            if transform is not None
            else []
        )
        shoulder = _axial_mean(angles)
        kept = (
            shoulder is not None
            and len(angles) >= self._min_shoulder_frames
            and shoulder[1] >= self._min_consistency
        )
        if transform is None:
            shoulder_note = "no shoulder orientation: the clip has no calibration"
        elif kept:
            shoulder_note = (
                f"shoulder line {shoulder[0]:+.1f} degrees from the net, from {len(angles)} "
                f"of {len(in_shoulder)} frames, consistency {shoulder[1]:.2f}"
            )
        else:
            shoulder_note = (
                f"no shoulder orientation: {len(angles)} of {len(in_shoulder)} frames "
                f"usable ({self._min_shoulder_frames} needed), consistency "
                + (f"{shoulder[1]:.2f}" if shoulder is not None else "none")
                + f" ({self._min_consistency:g} needed)"
            )
        angle = shoulder[0] if kept and shoulder is not None else None
        return FeatureResult(
            is_resolved=net_distance is not None or angle is not None,
            notes=(f"setter track {setter}: {distance_note}; {shoulder_note}",),
            setter_track=setter,
            net_distance=net_distance,
            lateral_position=lateral,
            distance_frames=len(distances) if net_distance is not None else regular_count,
            position_window=window if net_distance is not None else None,
            shoulder_angle=angle,
            shoulder_cos2=math.cos(math.radians(2 * angle)) if angle is not None else None,
            shoulder_sin2=math.sin(math.radians(2 * angle)) if angle is not None else None,
            shoulder_frames=len(angles),
            shoulder_consistency=shoulder[1] if shoulder is not None else None,
        )

    # -- Internals ------------------------------------------------------------

    def _angle(
        self, observation: PlayerObservation, transform: Sequence[Sequence[float]]
    ) -> Optional[float]:
        """Return one frame's shoulder-line angle from the net in degrees, or None."""
        if observation.keypoints is None:
            return None
        left = observation.keypoints[LEFT_SHOULDER]
        right = observation.keypoints[RIGHT_SHOULDER]
        if min(left.confidence, right.confidence) < self._min_confidence:
            return None
        a = _project(transform, left.x, left.y)
        b = _project(transform, right.x, right.y)
        if a is None or b is None:
            return None
        dx, dy = a.x - b.x, a.y - b.y
        if math.hypot(dx, dy) < self._min_span:
            return None
        return math.degrees(math.atan2(dy, dx))

    def _short_of_net(self, position: Point, side: CourtSide) -> float:
        """Return metres short of the net on the side's own half; negative past it."""
        distance = self._court.distance_to_net(position)
        return distance if self._court.side_of(position) is side else -distance


def _within(seconds_before: float, nearest: float, furthest: float) -> bool:
    """Return whether a time before the contact lies in a window, its ends included.

    The ends go through ``math.isclose``: frame times are sums of float frame
    periods, and a plain comparison drops an end frame on some contacts.
    """
    return (nearest <= seconds_before or math.isclose(seconds_before, nearest)) and (
        seconds_before <= furthest or math.isclose(seconds_before, furthest)
    )


def _project(transform: Sequence[Sequence[float]], x: float, y: float) -> Optional[Point]:
    """Return an image point through the image-to-court transform, or None at infinity."""
    divisor = transform[2][0] * x + transform[2][1] * y + transform[2][2]
    if divisor == 0 or not math.isfinite(divisor):
        return None
    return Point(
        x=(transform[0][0] * x + transform[0][1] * y + transform[0][2]) / divisor,
        y=(transform[1][0] * x + transform[1][1] * y + transform[1][2]) / divisor,
    )


def _axial_mean(angles: Sequence[float]) -> Optional[tuple[float, float]]:
    """Return the mean of line angles and its consistency, or None with no angle.

    Each angle is doubled, so a line and its reverse agree; the doubled angles'
    unit vectors are averaged, and the mean's angle is halved into -90 to 90
    degrees. The consistency is the mean vector's length: 1 when every angle
    agrees, near 0 when they scatter.
    """
    if not angles:
        return None
    c = sum(math.cos(math.radians(2 * a)) for a in angles) / len(angles)
    s = sum(math.sin(math.radians(2 * a)) for a in angles) / len(angles)
    return math.degrees(math.atan2(s, c)) / 2, math.hypot(c, s)


def _median(values: Sequence[float]) -> float:
    """Return the median of a sorted, non-empty sequence."""
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    return (values[middle - 1] + values[middle]) / 2


def _read_number(config: ConfigLike, key: str, upper: Optional[float] = None) -> float:
    """Read one positive, finite number, at most ``upper`` when given."""
    try:
        value = config.get(key)
    except Exception as error:
        raise FeatureError(f"{key} is not available: {error}") from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FeatureError(f"{key} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0 or (upper is not None and value > upper):
        bound = "" if upper is None else f" and at most {upper:g}"
        raise FeatureError(f"{key} must be a positive number{bound}, got {value!r}")
    return float(value)


def _read_count(config: ConfigLike, key: str) -> int:
    """Read one positive whole number."""
    try:
        value = config.get(key)
    except Exception as error:
        raise FeatureError(f"{key} is not available: {error}") from error
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise FeatureError(f"{key} must be a whole number of at least 1, got {value!r}")
    return value
