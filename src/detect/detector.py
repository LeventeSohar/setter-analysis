"""
Player detection (FR-2).

Finds the people on the court in each frame and places their feet in court
metres. Ball detection (FR-3) is not here; see the README for why.

What this stage actually does
-----------------------------
Running a detector is the easy part and a library does it. The work is deciding
which of the twenty-odd people in a broadcast frame are on the court, and
**confidence cannot answer that**: measured on the reference clip, a spectator
scores 0.60 while a court player scores 0.38. No threshold separates them, and a
larger model makes it worse — it finds more of the crowd while finding the same
nine to eleven players.

What separates them is where they are standing. Project a box's bottom-centre
point through FR-6/7's transform and keep the ones that land on the court. On
the reference clip that turns 24 detected people into 10, and the six that fall
on the near side are exactly the six players of the analysed team.

So this stage needs a calibration, which is the reverse of the dependency the
stage order suggests. It takes the transform as plain data — a 3x3 list, which
is the dataset schema's own vocabulary — so no stage is imported (NFR-R6).

What it deliberately does not do
---------------------------------
It does not assign teams or sides. Splitting near from far is one comparison
against ``net_y`` and the temptation is obvious, but team membership is FR-8's
and it is not only geometry: ball retrievers and referees walk onto the court,
and on the reference clip one frame yields seven people on the near side. Only
jersey colour tells those from players, so this stage reports position and lets
FR-8 decide who is on a team.

It also does not track. A detection here belongs to one frame and has no
identity; FR-5 joins them.

Continuations
-------------
Behind the far baseline an advertising board can hide a person's legs. On
rally_0011 the server stands in front of it until he jumps; airborne, his box
ends at the board's top edge, which projects 29 m out, past the far margin,
where the first row of spectators is. One frame cannot tell him from the
seated spectators beside him, whose boxes end on the same row. What separates
them is that he was a kept detection a moment earlier.

So a box dropped for lying beyond the far margin, whose bottom edge sits on the
occluding edge and which lies within the court's width, is returned in
``continuations`` instead of being discarded. It is never a detection: FR-5 may
use one only to extend a track it already has, never to start one, and its
court position is the board's edge, not a foot. The edge is found per call, not
configured: the bottom row on which far-side boxes beyond the margin pile up,
within ``detector.occluder_row_tolerance_pixels``, in at least
``detector.min_occluder_frame_fraction`` of the frames. On rally_0011 that row
is 177-178 in 98% of sampled frames; on rally_0001 it is 212 in all of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol, Sequence

from src.courtmodel.model import CourtModel
from src.dataset.schema import Point, Rect

CONFIG_KEY_CONFIDENCE = "detector.confidence"
CONFIG_KEY_MIN_BOX_HEIGHT = "detector.min_box_height_pixels"
CONFIG_KEY_COURT_MARGIN = "detector.court_margin_metres"
CONFIG_KEY_FAR_MARGIN = "detector.far_margin_metres"
CONFIG_KEY_OCCLUDER_TOLERANCE = "detector.occluder_row_tolerance_pixels"
CONFIG_KEY_OCCLUDER_FRACTION = "detector.min_occluder_frame_fraction"


class DetectError(Exception):
    """Raised when the stage cannot run at all, not when it finds nothing."""


class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""

    def get(self, key: str) -> Any:
        """Return the value for a dotted config key."""
        ...


class Detector(Protocol):
    """The only thing this stage needs from a person detector.

    One method, taking an image and returning boxes with confidences. Everything
    a model offers beyond that — classes, masks, tracking, keypoints — is behind
    this line, so the stage's tests inject a stub and need no model, no weights
    and no network (NFR-R8).
    """

    def people(self, image: Any) -> Sequence[tuple[Rect, float]]:
        """Return every person found in one image, as a box and a confidence."""
        ...


@dataclass(frozen=True)
class Detection:
    """One person, in one frame, placed on the court.

    ``box`` is in image pixels and ``court_position`` in metres. The court
    position is the box's bottom-centre point projected through the calibration:
    bottom-centre because a player's contact with the floor is what has a court
    position at all, where the box's midpoint sits at torso height and projects
    metres away.
    """

    frame_index: int
    box: Rect
    confidence: float
    court_position: Point

    @property
    def foot_point(self) -> Point:
        """Return the image point that was projected: the box's bottom-centre."""
        return Point(x=self.box.x + self.box.width / 2.0, y=self.box.y + self.box.height)


@dataclass(frozen=True)
class DetectionResult:
    """Every detection kept, and an account of everything discarded.

    ``continuations`` are boxes cut off by an occluding edge behind the far
    baseline, at ``occluder_row``: never detections, only for extending a
    track that already exists (see the module docstring). They are not counted
    among the rejected.

    The counts are not decoration. A frame where the crowd was kept and a frame
    where the players were dropped both produce "ten detections", and only the
    reasons tell them apart.
    """

    detections: tuple[Detection, ...] = ()
    continuations: tuple[Detection, ...] = ()
    occluder_row: Optional[float] = None
    frame_count: int = 0
    people_found: int = 0
    rejected_short: int = 0
    rejected_off_court: int = 0
    rejected_unplaceable: int = 0
    notes: tuple[str, ...] = ()

    @property
    def rejected(self) -> int:
        """Return how many detected people were discarded, for any reason."""
        return self.rejected_short + self.rejected_off_court + self.rejected_unplaceable

    def for_frame(self, frame_index: int) -> tuple[Detection, ...]:
        """Return the detections kept in one frame."""
        return tuple(d for d in self.detections if d.frame_index == frame_index)

    def counts_per_frame(self) -> dict[int, int]:
        """Return how many people were kept in each frame, including the empty ones."""
        counts = {index: 0 for index in range(self.frame_count)}
        for detection in self.detections:
            counts[detection.frame_index] = counts.get(detection.frame_index, 0) + 1
        return counts


class PlayerDetector:
    """Find the people standing on the court, frame by frame (FR-2)."""

    def __init__(self, config: ConfigLike, court: Optional[CourtModel] = None) -> None:
        """Read and validate every threshold, so an unset key fails here.

        Nothing is loaded and no model is constructed: the runner can build every
        stage and fail on config before touching a weight file or the network.
        """
        self._court = CourtModel() if court is None else court
        self._confidence = self._read(config, CONFIG_KEY_CONFIDENCE, 0.0, 1.0)
        self._min_box_height = self._read(config, CONFIG_KEY_MIN_BOX_HEIGHT, 0.0, None)
        self._court_margin = self._read(config, CONFIG_KEY_COURT_MARGIN, 0.0, None)
        self._far_margin = self._read(config, CONFIG_KEY_FAR_MARGIN, 0.0, None)
        self._occluder_tolerance = self._read(config, CONFIG_KEY_OCCLUDER_TOLERANCE, 0.0, None)
        self._occluder_fraction = self._read(config, CONFIG_KEY_OCCLUDER_FRACTION, 0.0, 1.0)
        if self._occluder_fraction == 0.0:
            raise DetectError(
                f"{CONFIG_KEY_OCCLUDER_FRACTION} must be above 0, got 0"
            )

    @property
    def court(self) -> CourtModel:
        """Return the court geometry this stage measures against."""
        return self._court

    @property
    def confidence_threshold(self) -> float:
        """Return the confidence below which a detection is not considered."""
        return self._confidence

    def detect(
        self,
        images: Sequence[Any],
        transform: Sequence[Sequence[float]],
        detector: Optional[Detector] = None,
        frame_indices: Optional[Sequence[int]] = None,
    ) -> DetectionResult:
        """Detect people in every image and keep the ones on the court.

        ``transform`` maps image pixels to court metres — FR-6/7's output, passed
        as plain data rather than as a stage. ``detector`` is injected; without
        one the YOLO seam is imported lazily, so a caller that supplies its own
        never needs the library installed.

        Raises ``DetectError`` only for wiring faults: no images, a malformed
        transform, or frame indices that do not match the images. Footage that
        yields nothing is a finding and comes back as an empty result.
        """
        if not images:
            raise DetectError("no images were given, so there is nothing to detect in")
        self._validate_transform(transform)

        indices = (
            list(range(len(images))) if frame_indices is None else list(frame_indices)
        )
        if len(indices) != len(images):
            raise DetectError(
                f"{len(images)} images were given with {len(indices)} frame indices; "
                f"they must correspond"
            )

        engine = self._engine(detector)

        kept: list[Detection] = []
        beyond: list[Detection] = []
        found = short = off_court = unplaceable = 0

        for index, image in zip(indices, images):
            for box, confidence in engine.people(image):
                found += 1
                if confidence < self._confidence:
                    continue
                # Position is tested first, before the cheaper height check.
                # Height would reject most of the crowd on its own and cost
                # less, but then the counts would say "too short" about people
                # whose real disqualification is that they are in the stands,
                # and this stage's whole claim is that position decides. The
                # projection is a handful of multiplications next to a model
                # forward pass, so the ordering costs nothing worth having.
                position = self._project(transform, box)
                if position is None:
                    unplaceable += 1
                    continue
                if not self._on_court(position):
                    off_court += 1
                    if self._beyond_far_margin(position):
                        beyond.append(
                            Detection(
                                frame_index=index,
                                box=box,
                                confidence=confidence,
                                court_position=position,
                            )
                        )
                    continue
                if box.height < self._min_box_height:
                    short += 1
                    continue
                kept.append(
                    Detection(
                        frame_index=index,
                        box=box,
                        confidence=confidence,
                        court_position=position,
                    )
                )

        row = self._occluder_row(beyond, len(images))
        continuations = (
            ()
            if row is None
            else tuple(
                d for d in beyond if abs(_bottom(d.box) - row) <= self._occluder_tolerance
            )
        )
        off_court -= len(continuations)
        notes = self._notes(len(images), found, short, off_court, unplaceable, kept)
        if continuations:
            notes += (
                f"{len(continuations)} boxes beyond the far margin end on the "
                f"occluding edge at row {row:.0f}, cut off by it; kept as "
                f"continuations only, never as detections",
            )
        return DetectionResult(
            detections=tuple(kept),
            continuations=continuations,
            occluder_row=row,
            frame_count=len(images),
            people_found=found,
            rejected_short=short,
            rejected_off_court=off_court,
            rejected_unplaceable=unplaceable,
            notes=notes,
        )

    def _beyond_far_margin(self, position: Point) -> bool:
        """Return whether a position lies past the far margin, within the court's width."""
        margin = self._court_margin
        return (
            -margin <= position.x <= self._court.width + margin
            and position.y > self._court.length + self._far_margin
        )

    def _occluder_row(self, beyond: Sequence[Detection], frames: int) -> Optional[float]:
        """Return the image row on which far boxes past the margin end, or None.

        Each candidate row is a bottom edge that occurs; its support is the
        fraction of frames with a box ending within the tolerance of it. The
        best-supported row wins; on a tie, the one with the most boxes within
        the tolerance, which is the middle of the pile-up rather than its edge
        (on rally_0011 every row from 173 to 178 is in every frame, and the
        server's boxes end at 177-180); then the smaller row. It must reach
        ``detector.min_occluder_frame_fraction``. A board that hides legs cuts
        every box behind it on the same row in nearly every frame. The camera is
        static, so one spectator sitting still is also on one row in every
        frame and can be an edge by himself; his boxes then become
        continuations, which FR-5 never starts a track from. On both clips the
        board's pile-up is the edge found.
        """
        best: Optional[tuple[float, int, float]] = None
        for row in sorted({round(_bottom(d.box)) for d in beyond}):
            near = [
                d for d in beyond if abs(_bottom(d.box) - row) <= self._occluder_tolerance
            ]
            support = len({d.frame_index for d in near}) / frames
            if best is None or (support, len(near)) > best[:2]:
                best = (support, len(near), float(row))
        if best is None or best[0] < self._occluder_fraction:
            return None
        return best[2]

    def _engine(self, detector: Optional[Detector]) -> Detector:
        """Return the detector to use, importing the YOLO seam only if needed."""
        if detector is not None:
            return detector
        try:
            from src.detect.yolo import YoloDetector
        except ModuleNotFoundError as error:
            raise DetectError(
                "detecting players needs ultralytics, which is not installed; "
                "install ultralytics, or pass an explicit detector"
            ) from error
        return YoloDetector(confidence=self._confidence)

    def _project(
        self, transform: Sequence[Sequence[float]], box: Rect
    ) -> Optional[Point]:
        """Return a box's bottom-centre point in court metres, or None."""
        foot = Point(x=box.x + box.width / 2.0, y=box.y + box.height)
        divisor = transform[2][0] * foot.x + transform[2][1] * foot.y + transform[2][2]
        if abs(divisor) < 1e-12:
            return None
        return Point(
            x=(transform[0][0] * foot.x + transform[0][1] * foot.y + transform[0][2])
            / divisor,
            y=(transform[1][0] * foot.x + transform[1][1] * foot.y + transform[1][2])
            / divisor,
        )

    def _on_court(self, position: Point) -> bool:
        """Return whether a court position is inside the court plus the margin.

        The margin exists because players step out constantly, a server stands
        behind the baseline, and a passer digging a wide ball ends up in the free
        zone. Rejecting them would lose real play; it is set in metres so it
        means the same thing at both ends of the court, which a pixel margin
        would not.

        Behind the far baseline the margin is ``detector.far_margin_metres``
        instead. Only the far team serves, and a jump-serving server's feet
        project several metres further back while he is in the air, which is
        the moment FR-29 needs him. The stands begin well beyond that.
        """
        margin = self._court_margin
        return (
            -margin <= position.x <= self._court.width + margin
            and -margin <= position.y <= self._court.length + self._far_margin
        )

    def _notes(
        self,
        frames: int,
        found: int,
        short: int,
        off_court: int,
        unplaceable: int,
        kept: Sequence[Detection],
    ) -> tuple[str, ...]:
        """Describe what was discarded and what the result looks like per frame."""
        notes: list[str] = []
        if off_court:
            notes.append(
                f"{off_court} detected people stand off the court and were "
                f"dropped; on a broadcast frame most of these are the crowd"
            )
        if short:
            notes.append(
                f"{short} people stand on the court but are shorter than "
                f"{self._min_box_height:.0f}px; at this camera height a player "
                f"measures 185-297px wherever they stand, so these are not players"
            )
        if unplaceable:
            notes.append(
                f"{unplaceable} boxes project onto the transform's horizon and "
                f"have no court position at all"
            )
        if not kept:
            notes.append(
                "no person was found on the court in any frame; either the "
                "transform is wrong or these frames are not of this court"
            )
        else:
            per_frame = [0] * frames
            for detection in kept:
                if 0 <= detection.frame_index < frames:
                    per_frame[detection.frame_index] += 1
            notes.append(
                f"kept {min(per_frame)} to {max(per_frame)} people per frame "
                f"across {frames} frames, from {found} detected"
            )
        return tuple(notes)

    @staticmethod
    def _validate_transform(transform: Sequence[Sequence[float]]) -> None:
        """Raise unless the transform is a 3x3 grid of numbers."""
        if len(transform) != 3 or any(len(row) != 3 for row in transform):
            raise DetectError(
                f"the transform must be 3 rows of 3, got "
                f"{len(transform)} rows of {[len(row) for row in transform]}"
            )
        for row in transform:
            for value in row:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise DetectError(f"the transform holds {value!r}, not a number")

    @staticmethod
    def _read(
        config: ConfigLike, key: str, lowest: float, highest: Optional[float]
    ) -> float:
        """Read one config value, turning any failure into this stage's error."""
        try:
            value = config.get(key)
        except Exception as error:
            raise DetectError(f"{key} is not available: {error}") from error
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DetectError(f"{key} must be a number, got {value!r}")
        if value < lowest or (highest is not None and value > highest):
            bound = (
                f"between {lowest} and {highest}"
                if highest is not None
                else f"at least {lowest}"
            )
            raise DetectError(f"{key} must be {bound}, got {value!r}")
        return float(value)


def _bottom(box: Rect) -> float:
    """Return a box's bottom edge in image rows."""
    return box.y + box.height
