"""Court line detection: find the painted lines and say which is which (FR-4).

The stage takes several frames from one clip and returns the court's lines,
each labelled with the ``CourtLine`` it is, together with the camera model it
fitted. ``CourtCalibration`` (FR-6/7) uses those to build the homography.

Three things shape the approach, and each came from looking at the reference
footage rather than from reasoning about it.

**There is no homography yet.** Candidates cannot be checked against where a
court line "should be" in the image, because that mapping is what FR-6/7 is
still to compute. What is available instead is projective structure: the five
lines running across the court sit at distances ``CourtModel`` declares, and a
pinhole camera maps distance to image row as ``y = a + b / (c + distance)``.
Four lines determine that model; the rest either agree with it or do not.

**The net impersonates the far baseline.** Its lower edge hangs about 1.4 m
above the floor at the centre line's depth and, from a camera behind the
baseline, projects to within 17 px of the far baseline — measured on the
reference clip. It is longer, straighter and never occluded, so every
length-and-angle test prefers it to the real line. It is not on the floor
plane, so it fails the camera model: refitting around it costs 3.9 px where
the true line costs 0.5 px, and testing it against the model fitted without it
puts it 17 px out.

**The camera is static, so frames are free evidence.** Players move; the far
baseline is occluded in some frames and visible in others, while the net edge
is identical in all of them. A line that appears in most frames is structure;
one that appears in a few is a limb. This is the settled "detect the court
once per clip" decision finally being used for something.

**A camera fit alone can be fooled, so it is checked twice more.** With a
dozen horizontals in the band — the net's tape and edge, the banner, the floor
arrows — some wrong set of four or five fits one camera by chance, and on the
second clip (rally_0011) one did at higher confidence than the true court. So a
cross line must also span the court: it must cover most of the width between
the side lines at its row, and must not run past both of them, as the net and
the banner do. And the frames are classified again as two interleaved halves;
if either half labels the court differently, the detection is refused, because
a labelling that changes with the sample is not a property of the court.

Detecting the candidates is not done here. ``CourtDetector`` talks to a
``LineDetector`` Protocol and ``src.court.hough`` holds the one OpenCV
implementation, the same seam ``src/clip`` uses and for the same reason: the
classification — the part the thesis argues about — is testable with no
OpenCV, no image and no numpy.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from itertools import combinations
from statistics import median
from typing import Any, Iterable, Optional, Protocol, Sequence

from src.court.perspective import PerspectiveModel, fit
from src.courtmodel.model import CORNER_LINES, CourtLine, CourtModel
from src.dataset.schema import Point, Size

CONFIG_KEY_MIN_LINE_LENGTH = "court.min_line_length_fraction"
CONFIG_KEY_MAX_CROSS_ANGLE = "court.max_cross_angle_degrees"
CONFIG_KEY_MIN_SIDE_ANGLE = "court.min_side_angle_degrees"
CONFIG_KEY_MERGE_TOLERANCE = "court.merge_tolerance_pixels"
CONFIG_KEY_MIN_FRAME_SUPPORT = "court.min_frame_support"
CONFIG_KEY_MAX_FIT_RESIDUAL = "court.max_fit_residual_pixels"
CONFIG_KEY_MIN_COVERAGE = "court.min_cross_line_coverage_fraction"
CONFIG_KEY_MAX_OVERHANG = "court.max_cross_line_overhang_fraction"
CONFIG_KEY_MAX_DISAGREEMENT = "court.max_sample_disagreement_pixels"
CONFIG_KEY_BAND_MARGIN = "court.side_line_band_margin_pixels"

# A model with three parameters needs four observations before a residual can
# mean anything: with three it passes through every point by construction.
MINIMUM_FIT_LINES = 4

# A rejected horizontal within this many pixels of a court line is close
# enough to have been mistaken for it. Measured at 17px for the net's lower
# edge against the far baseline on the reference clip.
_NET_EDGE_GAP_PIXELS = 30.0


class CourtError(Exception):
    """Base class for every error raised by court detection.

    Deliberately plain: it formats no message of its own. A base class that
    builds one subclass's message makes every other subclass lie.
    """


class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""

    def get(self, key: str) -> Any:
        """Return the value for a dotted config key."""
        ...


@dataclass(frozen=True)
class LineSegment:
    """A straight segment in image pixels, as a detector reports it."""

    start: Point
    end: Point

    @property
    def length(self) -> float:
        """Return the segment's length in pixels."""
        return math.hypot(self.end.x - self.start.x, self.end.y - self.start.y)

    @property
    def angle_degrees(self) -> float:
        """Return the angle from horizontal, in -90..90 degrees.

        Direction is discarded: a segment reported right-to-left is the same
        line as one reported left-to-right, and nothing downstream cares which
        end a detector happened to emit first.
        """
        angle = math.degrees(
            math.atan2(self.end.y - self.start.y, self.end.x - self.start.x)
        )
        if angle > 90.0:
            angle -= 180.0
        elif angle <= -90.0:
            angle += 180.0
        return angle

    @property
    def midpoint(self) -> Point:
        """Return the segment's midpoint in image pixels."""
        return Point(
            x=(self.start.x + self.end.x) / 2.0,
            y=(self.start.y + self.end.y) / 2.0,
        )

    @property
    def rho(self) -> float:
        """Return the perpendicular distance from the origin to this line.

        Two fragments of one painted line share a rho whatever part of it they
        cover, which their midpoints do not: the midpoints of pieces of a
        steep line are spread along it. Grouping on rho is what lets a line
        broken into fragments be reassembled.
        """
        dx = self.end.x - self.start.x
        dy = self.end.y - self.start.y
        length = math.hypot(dx, dy)
        if length == 0.0:
            return 0.0
        # Unit normal, oriented so that rho is never negative: a line and the
        # same line described in reverse must land in the same group.
        value = (-dy * self.start.x + dx * self.start.y) / length
        return abs(value)


@dataclass(frozen=True)
class LineCandidate:
    """One line as it appeared across the frames, after clustering.

    ``position`` is the median image row (for a cross line) or column (for a
    side line) of its members, which is steadier than any single frame.
    ``support`` is the fraction of frames it appeared in: structure approaches
    1.0, a player's limb does not. ``extent`` is the distance between the two
    furthest endpoints of its members, which is the real line's length even
    when a detector returned it in pieces.
    """

    position: float
    support: float
    segment: LineSegment
    member_count: int
    extent: float = 0.0


class LineDetector(Protocol):
    """A line-candidate detector, as this stage needs it."""

    def detect(self, image: Any) -> tuple[LineSegment, ...]:
        """Return every straight segment found in one frame."""
        ...


@dataclass(frozen=True)
class CourtDetection:
    """Which court lines were found across a clip, and how sure the stage is.

    ``lines`` maps a ``CourtLine`` to the segment representing it; a line that
    could not be identified is absent. ``model`` is the fitted camera, present
    whenever at least four cross lines agreed, and it can place the lines that
    were not detected. ``is_resolved`` means all four corner lines were found.
    """

    lines: dict[CourtLine, LineSegment] = field(default_factory=dict)
    support: dict[CourtLine, float] = field(default_factory=dict)
    model: Optional[PerspectiveModel] = None
    rejected: tuple[LineSegment, ...] = ()
    confidence: float = 0.0
    is_resolved: bool = False
    notes: tuple[str, ...] = ()

    def line(self, court_line: CourtLine) -> Optional[LineSegment]:
        """Return the segment for one court line, or None if not identified."""
        return self.lines.get(court_line)

    def has_corners(self) -> bool:
        """Return whether all four corner lines were identified."""
        return CORNER_LINES.issubset(self.lines)

    def missing(self, court: Optional[CourtModel] = None) -> tuple[CourtLine, ...]:
        """Return the court lines not identified, in CourtModel order."""
        model = CourtModel() if court is None else court
        return tuple(line for line in model.court_lines() if line not in self.lines)

    def predicted_y(
        self, court_line: CourtLine, court: Optional[CourtModel] = None
    ) -> Optional[float]:
        """Return where the camera model puts a cross line, or None.

        This is inference, not detection. A line answered here was never seen;
        it is where the fitted camera says it must be. FR-6/7 may use it as a
        correspondence, but should record that it did.
        """
        if self.model is None:
            return None
        model = CourtModel() if court is None else court
        if court_line not in model.cross_lines():
            return None
        return self.model.image_y(model.line_distance(court_line))


def _read_number(config: ConfigLike, key: str) -> float:
    """Read one finite number, turning any failure into this stage's error.

    A boolean is refused although Python counts it as a number: ``true`` in
    the file would otherwise read as 1.0. Ranges are each key's own business
    and are checked by the caller.
    """
    try:
        value = config.get(key)
    except Exception as error:
        raise CourtError(f"{key} is not available: {error}") from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CourtError(f"{key} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise CourtError(f"{key} must be a finite number, got {value!r}")
    return float(value)


def _column_at(segment: LineSegment, row: float) -> float:
    """Return the image column where a segment's line crosses a row."""
    dy = segment.end.y - segment.start.y
    if dy == 0.0:
        return segment.start.x
    return segment.start.x + (segment.end.x - segment.start.x) * (row - segment.start.y) / dy


def _wrap_degrees(angle: float) -> float:
    """Return an angle between two undirected lines, in -90..90 degrees.

    A line has no direction, so a turn of 179 degrees is a turn of -1.
    """
    if angle > 90.0:
        return angle - 180.0
    if angle <= -90.0:
        return angle + 180.0
    return angle


def _centre_position(segment: LineSegment, size: Size) -> float:
    """Return where a line crosses the frame's centre, as one number.

    A cross line's row at the centre column; a side line's column at the
    centre row. The spanning segment's ends move with occlusion, so its ends
    are not compared; where the line it lies on crosses the centre does not.
    """
    dx = segment.end.x - segment.start.x
    dy = segment.end.y - segment.start.y
    if abs(dx) >= abs(dy):
        return segment.start.y + dy * (size.width / 2.0 - segment.start.x) / dx
    return _column_at(segment, size.height / 2.0)


def _unresolved(note: str, rejected: Sequence[LineSegment] = ()) -> CourtDetection:
    """Return a detection reporting that no court could be recovered."""
    return CourtDetection(rejected=tuple(rejected), notes=(note,))


class CourtDetector:
    """Finds the court's painted lines across a clip's frames and labels them (FR-4)."""

    def __init__(
        self,
        config: ConfigLike,
        detector: Optional[LineDetector] = None,
        court: Optional[CourtModel] = None,
    ) -> None:
        """Read every threshold up front so an unset key fails here, not mid-clip."""
        self._court = CourtModel() if court is None else court
        self._min_length_fraction = _read_number(config, CONFIG_KEY_MIN_LINE_LENGTH)
        self._max_cross_angle = _read_number(config, CONFIG_KEY_MAX_CROSS_ANGLE)
        self._min_side_angle = _read_number(config, CONFIG_KEY_MIN_SIDE_ANGLE)
        self._merge_tolerance = _read_number(config, CONFIG_KEY_MERGE_TOLERANCE)
        self._min_support = _read_number(config, CONFIG_KEY_MIN_FRAME_SUPPORT)
        self._max_residual = _read_number(config, CONFIG_KEY_MAX_FIT_RESIDUAL)
        self._min_coverage = _read_number(config, CONFIG_KEY_MIN_COVERAGE)
        self._max_overhang = _read_number(config, CONFIG_KEY_MAX_OVERHANG)
        self._max_disagreement = _read_number(config, CONFIG_KEY_MAX_DISAGREEMENT)
        self._band_margin = _read_number(config, CONFIG_KEY_BAND_MARGIN)

        if not 0.0 < self._min_length_fraction <= 1.0:
            raise CourtError(
                f"{CONFIG_KEY_MIN_LINE_LENGTH} must be above 0 and at most 1, "
                f"got {self._min_length_fraction}"
            )
        if not 0.0 < self._max_cross_angle < 90.0:
            raise CourtError(
                f"{CONFIG_KEY_MAX_CROSS_ANGLE} must be between 0 and 90, "
                f"got {self._max_cross_angle}"
            )
        if not 0.0 < self._min_side_angle <= 90.0:
            raise CourtError(
                f"{CONFIG_KEY_MIN_SIDE_ANGLE} must be above 0 and at most 90, "
                f"got {self._min_side_angle}"
            )
        if self._min_side_angle <= self._max_cross_angle:
            raise CourtError(
                f"{CONFIG_KEY_MIN_SIDE_ANGLE} must exceed "
                f"{CONFIG_KEY_MAX_CROSS_ANGLE}, or a segment would be both a "
                f"cross line and a side line; got {self._min_side_angle} and "
                f"{self._max_cross_angle}"
            )
        if self._merge_tolerance <= 0.0:
            raise CourtError(
                f"{CONFIG_KEY_MERGE_TOLERANCE} must be positive, "
                f"got {self._merge_tolerance}"
            )
        if not 0.0 < self._min_support <= 1.0:
            raise CourtError(
                f"{CONFIG_KEY_MIN_FRAME_SUPPORT} must be above 0 and at most 1, "
                f"got {self._min_support}"
            )
        if self._max_residual <= 0.0:
            raise CourtError(
                f"{CONFIG_KEY_MAX_FIT_RESIDUAL} must be positive, "
                f"got {self._max_residual}"
            )
        if not 0.0 < self._min_coverage <= 1.0:
            raise CourtError(
                f"{CONFIG_KEY_MIN_COVERAGE} must be above 0 and at most 1, "
                f"got {self._min_coverage}"
            )
        if self._max_overhang < 0.0:
            raise CourtError(
                f"{CONFIG_KEY_MAX_OVERHANG} must be zero or more, "
                f"got {self._max_overhang}"
            )
        if self._max_disagreement <= 0.0:
            raise CourtError(
                f"{CONFIG_KEY_MAX_DISAGREEMENT} must be positive, "
                f"got {self._max_disagreement}"
            )
        if self._band_margin < 0.0:
            raise CourtError(
                f"{CONFIG_KEY_BAND_MARGIN} must be zero or more, "
                f"got {self._band_margin}"
            )
        self._config = config
        self._detector = detector

    @property
    def court(self) -> CourtModel:
        """Return the court model this detector reads geometry from."""
        return self._court

    @property
    def detector(self) -> LineDetector:
        """Return the line detector, building the OpenCV one on first use.

        The import is deferred so importing this module never imports OpenCV,
        and a missing OpenCV becomes a ``CourtError`` naming the fix.
        """
        if self._detector is None:
            try:
                from src.court.hough import HoughLineDetector
            except ModuleNotFoundError as error:
                raise CourtError(
                    "detecting court lines needs OpenCV, which is not "
                    "installed; install opencv-python, or construct "
                    "CourtDetector with an explicit detector"
                ) from error

            self._detector = HoughLineDetector(self._config)
        return self._detector

    # -- Public API -----------------------------------------------------------

    def detect(self, images: Iterable[Any], size: Size) -> CourtDetection:
        """Find and label the court lines across several frames of one clip.

        ``size`` is the frame resolution, used to scale the minimum segment
        length; it comes from ``RallyClip.properties().resolution``. The caller
        chooses which frames to pass — sampling policy belongs to the runner.

        Reports rather than raises. A clip with no recognisable court is the
        thing this stage exists to notice.
        """
        if size.width <= 0 or size.height <= 0:
            raise CourtError(f"frame size {size.width}x{size.height} is not usable")
        frames = [tuple(self.detector.detect(image)) for image in images]
        return self.classify(frames, size)

    def classify(
        self, frames: Sequence[Sequence[LineSegment]], size: Size
    ) -> CourtDetection:
        """Label already-detected segments, frame by frame, as court lines.

        Separated from ``detect`` so the whole classification can be tested
        with no detector, no image and no OpenCV, and so a later stage can
        reclassify candidates obtained elsewhere.

        The frames are labelled together and again as two interleaved halves.
        A resolved labelling that either half does not reproduce — a line
        missing from it, or placed more than ``court.max_sample_disagreement_pixels``
        away — is refused: unresolved, confidence zero, the lines kept so the
        refusal can be inspected. A single frame cannot be split, so nothing
        can contradict its labelling, and it scores zero, as FR-6/7 scores a
        calibration with no held-out line.
        """
        whole = self._label(frames, size)
        if not whole.is_resolved:
            return whole
        if len(frames) < 2:
            return dataclasses.replace(
                whole,
                confidence=0.0,
                notes=whole.notes
                + (
                    "one frame cannot be split into two samples, so nothing can "
                    "contradict this labelling; confidence is zero by design",
                ),
            )
        disagreements = [
            text
            for name, half in (
                ("even", self._label(frames[0::2], size)),
                ("odd", self._label(frames[1::2], size)),
            )
            for text in self._disagreements(name, whole, half, size)
        ]
        if not disagreements:
            return whole
        return dataclasses.replace(
            whole,
            is_resolved=False,
            confidence=0.0,
            notes=whole.notes
            + (
                "refused: the labelling changes with the frames sampled, so it is "
                "not a property of the court; " + "; ".join(disagreements),
            ),
        )

    def _disagreements(
        self, name: str, whole: CourtDetection, half: CourtDetection, size: Size
    ) -> list[str]:
        """Return how one half-sample's labelling differs from the whole clip's.

        Lines are compared where they cross the frame's centre: a cross line by
        its row at the centre column, a side line by its column at the centre
        row. Measured on correct labellings of rally_0001 and rally_0011 the
        halves stay within 1.8 px of the whole; every wrong labelling put some
        line 13.7 px or more away.
        """
        texts = []
        for line in sorted(whole.lines, key=lambda item: item.value):
            if line not in half.lines:
                texts.append(f"the {name} frames do not find {line.value}")
                continue
            here = _centre_position(whole.lines[line], size)
            there = _centre_position(half.lines[line], size)
            if abs(here - there) > self._max_disagreement:
                texts.append(
                    f"the {name} frames put {line.value} at {there:.0f}px, "
                    f"not {here:.0f}px"
                )
        for line in sorted(half.lines, key=lambda item: item.value):
            if line not in whole.lines:
                texts.append(f"the {name} frames also find {line.value}")
        return texts

    def _label(
        self, frames: Sequence[Sequence[LineSegment]], size: Size
    ) -> CourtDetection:
        """Label one sample of frames, with no check against another sample."""
        if not frames:
            return _unresolved("no frames were given to the detector")

        minimum_length = self._min_length_fraction * size.width
        cross: list[tuple[int, LineSegment]] = []
        side: list[tuple[int, LineSegment]] = []
        rejected: list[LineSegment] = []

        # Length is checked after clustering, on the reassembled extent, not
        # here: a Hough transform returns a long line as short fragments, and
        # filtering them individually throws the line away before its pieces
        # can be put back together.
        for index, segments in enumerate(frames):
            for segment in segments:
                angle = abs(segment.angle_degrees)
                if angle <= self._max_cross_angle:
                    cross.append((index, segment))
                elif angle >= self._min_side_angle:
                    side.append((index, segment))
                else:
                    rejected.append(segment)

        if not cross and not side:
            return _unresolved(
                "no segment was long enough and straight enough to be a court line",
                rejected,
            )

        notes: list[str] = []
        frame_count = len(frames)
        lines: dict[CourtLine, LineSegment] = {}
        support: dict[CourtLine, float] = {}

        # Side lines are grouped by rho: the midpoints of fragments of a steep
        # line are spread along it, so they would never group, while rho is
        # the same for every piece of one line. Rho discards which way a line
        # leans, so the two leanings are grouped apart: on rally_0011 one
        # fragment leaning the other way shared the left sideline's rho, and
        # the line joining their furthest endpoints ran through a player.
        side_candidates = [
            candidate
            for leaning in (
                [item for item in side if item[1].angle_degrees < 0.0],
                [item for item in side if item[1].angle_degrees > 0.0],
            )
            for candidate in self._cluster(
                leaning,
                lambda segment: segment.rho,
                frame_count,
                position_key=lambda segment: segment.midpoint.x,
            )
        ]
        side_candidates, short = self._drop_short(side_candidates, minimum_length)
        if short:
            rejected.extend(candidate.segment for candidate in short)
            notes.append(
                f"dropped {len(short)} side-line candidate(s) shorter than "
                f"{minimum_length:.0f}px once their fragments were joined"
            )
        side_candidates, dropped = self._drop_unsupported(side_candidates)
        if dropped:
            notes.append(
                f"dropped {dropped} side-line candidate(s) appearing in fewer "
                f"than {self._min_support:.0%} of frames"
            )

        expected_side = self._court.side_lines()
        if len(side_candidates) > len(expected_side):
            side_candidates.sort(key=lambda c: c.support, reverse=True)
            rejected.extend(c.segment for c in side_candidates[len(expected_side) :])
            side_candidates = side_candidates[: len(expected_side)]
            notes.append(
                f"kept the {len(expected_side)} best-supported side lines"
            )
        side_candidates.sort(key=lambda c: c.position)

        if len(side_candidates) == len(expected_side):
            for line, candidate in zip(expected_side, side_candidates):
                lines[line] = candidate.segment
                support[line] = candidate.support
        else:
            notes.append(
                f"found {len(side_candidates)} side line(s), expected "
                f"{len(expected_side)}"
            )

        # Cross lines are grouped by image row, not rho: for a near-horizontal
        # line rho is a small angle multiplied by a large x, so it moves by
        # several pixels for a tilt invisible to the eye, while the row does
        # not.
        cross_candidates = self._cluster(
            cross, lambda segment: segment.midpoint.y, frame_count
        )
        cross_candidates, short = self._drop_short(cross_candidates, minimum_length)
        if short:
            rejected.extend(candidate.segment for candidate in short)
            notes.append(
                f"dropped {len(short)} cross-line candidate(s) shorter than "
                f"{minimum_length:.0f}px once their fragments were joined"
            )
        cross_candidates, dropped = self._drop_unsupported(cross_candidates)
        if dropped:
            notes.append(
                f"dropped {dropped} cross-line candidate(s) appearing in fewer "
                f"than {self._min_support:.0%} of frames"
            )

        band = self._side_line_band(side_candidates)
        if band is not None:
            top, bottom = band
            inside = [
                candidate
                for candidate in cross_candidates
                if top - self._band_margin
                <= candidate.position
                <= bottom + self._band_margin
            ]
            outside = [c for c in cross_candidates if c not in inside]
            if outside:
                rejected.extend(c.segment for c in outside)
                notes.append(
                    f"rejected {len(outside)} horizontal candidate(s) outside "
                    f"the band spanned by the side lines, {top:.0f}-{bottom:.0f}px"
                )
            cross_candidates = inside

            spanning = [c for c in cross_candidates if self._spans(c, side_candidates)]
            if len(spanning) < len(cross_candidates):
                rejected.extend(c.segment for c in cross_candidates if c not in spanning)
                notes.append(
                    f"rejected {len(cross_candidates) - len(spanning)} horizontal "
                    f"candidate(s) not spanning the court between the side lines: "
                    f"covering under {self._min_coverage:.0%} of its width, or "
                    f"running past both side lines by more than "
                    f"{self._max_overhang:.0%} of it"
                )
            cross_candidates = spanning
        else:
            notes.append(
                "side lines were not identified, so horizontal candidates "
                "could not be bounded to the court"
            )

        # Nearest the camera first: image rows grow downwards.
        cross_candidates.sort(key=lambda c: c.position, reverse=True)
        assignment, model = self._fit_cross_lines(cross_candidates)

        if assignment is None:
            notes.append(
                f"no set of {MINIMUM_FIT_LINES} or more horizontal candidates "
                f"fitted a camera model within {self._max_residual}px, so none "
                f"could be labelled; {len(cross_candidates)} candidate(s) were "
                f"considered"
            )
        else:
            for line, candidate in assignment.items():
                lines[line] = candidate.segment
                support[line] = candidate.support
            notes.append(
                f"fitted a camera model to {len(assignment)} cross line(s), "
                f"largest residual {model.max_residual:.2f}px"
            )
            unlabelled = [c for c in cross_candidates if c not in assignment.values()]
            if unlabelled:
                rejected.extend(c.segment for c in unlabelled)
                notes.extend(
                    self._describe_outlier(candidate, model)
                    for candidate in unlabelled
                )

        resolved = CORNER_LINES.issubset(lines)
        if not resolved:
            absent = sorted(line.value for line in CORNER_LINES if line not in lines)
            placeable = (
                []
                if model is None
                else sorted(
                    line.value
                    for line in CORNER_LINES
                    if line not in lines and line in self._court.cross_lines()
                )
            )
            note = "corner lines not detected: " + ", ".join(absent)
            if placeable:
                note += (
                    f"; the fitted camera can place {', '.join(placeable)}, so "
                    f"FR-6/7 may use an inferred correspondence provided it "
                    f"records that it did"
                )
            notes.append(note)

        return CourtDetection(
            lines=lines,
            support=support,
            model=model,
            rejected=tuple(rejected),
            confidence=self._confidence(lines, support, model),
            is_resolved=resolved,
            notes=tuple(notes),
        )

    # -- Internals ------------------------------------------------------------

    def _cluster(
        self,
        tagged: Sequence[tuple[int, LineSegment]],
        key,
        frame_count: int,
        position_key=None,
    ) -> list[LineCandidate]:
        """Collapse segments of one line, across all frames, into one candidate.

        A Hough transform splits a real line into fragments, and every frame
        produces its own. Segments whose key is within the merge tolerance of
        the running group are one line. The group's position is the median of
        its members, which a single bad fragment cannot move, and its support
        is the fraction of frames it appeared in at all.
        """
        if not tagged:
            return []
        ordered = sorted(tagged, key=lambda item: key(item[1]))
        groups: list[list[tuple[int, LineSegment]]] = [[ordered[0]]]
        centres = [key(ordered[0][1])]
        for item in ordered[1:]:
            value = key(item[1])
            # Compared against the group's centre, not its last member. Chained
            # to the last member, thousands of fragments a few pixels apart walk
            # a single group across the whole frame: on the reference clip that
            # merged four court lines and the net into one blob of 2149
            # fragments.
            if value - centres[-1] <= self._merge_tolerance:
                groups[-1].append(item)
                centres[-1] = sum(key(member) for _, member in groups[-1]) / len(
                    groups[-1]
                )
            else:
                groups.append([item])
                centres.append(value)

        locate = key if position_key is None else position_key
        candidates: list[LineCandidate] = []
        for group in groups:
            positions = sorted(locate(segment) for _, segment in group)
            middle = len(positions) // 2
            median = (
                positions[middle]
                if len(positions) % 2
                else (positions[middle - 1] + positions[middle]) / 2.0
            )
            frames_seen = {index for index, _ in group}
            candidates.append(
                LineCandidate(
                    position=median,
                    support=len(frames_seen) / frame_count,
                    segment=self._spanning_segment(group),
                    member_count=len(group),
                    extent=self._extent(group),
                )
            )
        return candidates

    @staticmethod
    def _endpoints(group: Sequence[tuple[int, LineSegment]]) -> list[Point]:
        """Return every endpoint of a group's members."""
        return [point for _, segment in group for point in (segment.start, segment.end)]

    def _extent(self, group: Sequence[tuple[int, LineSegment]]) -> float:
        """Return the distance between the two furthest endpoints in a group."""
        points = self._endpoints(group)
        return max(
            (
                math.hypot(b.x - a.x, b.y - a.y)
                for index, a in enumerate(points)
                for b in points[index + 1 :]
            ),
            default=0.0,
        )

    def _spanning_segment(
        self, group: Sequence[tuple[int, LineSegment]]
    ) -> LineSegment:
        """Return the line a group's fragments lie on, as long as they reach.

        Its angle is the median over every pair of the members' endpoints of the
        direction from one to the other (a Theil-Sen estimate), and its offset
        the median of their midpoints' distances along the normal, so strays
        that joined the group cannot tilt or shift it while they are a minority
        (about three in ten endpoints for the angle; with two members the
        offset's median is their mean, so a line seen as one fragment is still
        moved by one stray); its ends are the furthest projections of the
        members' endpoints onto it. The group's ``extent``,
        used by the length check, still measures raw endpoints, so a stray can
        lengthen that without lengthening this segment as much. The reassembled line,
        rather than the longest fragment: FR-6/7 intersects these to find
        corners. Until 2026-12-14 this joined the two furthest endpoints, and
        one fragment then defined the line: on rotation_3 a near-vertical
        fragment sharing the left sideline's rho tilted it from -55 to -43
        degrees, and on rotation_4 two strays 8 px below the far baseline,
        seen in 2 of 15 frames, moved it 8 px.

        Pairs, not the members' own angles, since 2026-12-15: a fragment's
        endpoints are whole pixels, so a 110 px fragment of a line leaning
        -0.3 degrees reads either 0 or -0.51, and the median took one or the
        other line by line. Japan - Oman's camera is rolled about half a degree
        (-0.34 to -0.61 measured on the paint), so some lines came out level and
        some tilted, and FR-6/7 refused 67 of 160 clips. Endpoints of fragments
        far apart along the line resolve the lean finely.
        """
        members = [segment for _, segment in group]
        rough = median(segment.angle_degrees for segment in members)
        endpoints = [point for segment in members for point in (segment.start, segment.end)]
        turns = [
            _wrap_degrees(LineSegment(start=a, end=b).angle_degrees - rough)
            for index, a in enumerate(endpoints)
            for b in endpoints[index + 1 :]
            if (a.x, a.y) != (b.x, b.y)
        ]
        theta = math.radians(rough + (median(turns) if turns else 0.0))
        along = (math.cos(theta), math.sin(theta))
        normal = (-along[1], along[0])
        offset = median(
            segment.midpoint.x * normal[0] + segment.midpoint.y * normal[1] for segment in members
        )
        reach = [
            point.x * along[0] + point.y * along[1]
            for segment in members
            for point in (segment.start, segment.end)
        ]

        def point_at(t: float) -> Point:
            """Return the point ``t`` pixels along the fitted line."""
            return Point(x=offset * normal[0] + t * along[0], y=offset * normal[1] + t * along[1])

        return LineSegment(start=point_at(min(reach)), end=point_at(max(reach)))

    def _drop_short(
        self, candidates: Sequence[LineCandidate], minimum: float
    ) -> tuple[list[LineCandidate], list[LineCandidate]]:
        """Split candidates into those long enough to be a court line and the rest."""
        kept = [c for c in candidates if c.extent >= minimum]
        return kept, [c for c in candidates if c.extent < minimum]

    def _drop_unsupported(
        self, candidates: Sequence[LineCandidate]
    ) -> tuple[list[LineCandidate], int]:
        """Discard candidates that appeared in too few frames."""
        kept = [c for c in candidates if c.support >= self._min_support]
        return kept, len(candidates) - len(kept)

    def _side_line_band(
        self, side_candidates: Sequence[LineCandidate]
    ) -> Optional[tuple[float, float]]:
        """Return the image row range the side lines span, or None if unknown."""
        if len(side_candidates) < len(self._court.side_lines()):
            return None
        rows = [
            value
            for candidate in side_candidates
            for value in (candidate.segment.start.y, candidate.segment.end.y)
        ]
        return (min(rows), max(rows))

    def _spans(
        self, candidate: LineCandidate, side_candidates: Sequence[LineCandidate]
    ) -> bool:
        """Return whether a horizontal spans the court the way a court line does.

        A court line runs from one side line to the other. Its reassembled
        extent must cover at least ``court.min_cross_line_coverage_fraction``
        of the width between the side lines at its row — a floor graphic
        covers half — and must not overhang *both* side lines by more than
        ``court.max_cross_line_overhang_fraction`` of it, as the net and the
        banner run the width of the frame. One side only is allowed: a
        detected line's extent can run past the corner it defines (section 7).
        """
        left, right = sorted(
            (_column_at(c.segment, candidate.position) for c in side_candidates)
        )
        width = right - left
        if width <= 0.0:
            return False
        segment = candidate.segment
        low, high = sorted((segment.start.x, segment.end.x))
        coverage = (min(high, right) - max(low, left)) / width
        overhang = min(left - low, high - right) / width
        return coverage >= self._min_coverage and overhang <= self._max_overhang

    def _fit_cross_lines(
        self, candidates: Sequence[LineCandidate]
    ) -> tuple[Optional[dict[CourtLine, LineCandidate]], Optional[PerspectiveModel]]:
        """Choose which candidates are floor lines, and which line each is.

        Candidates arrive ordered from the camera, and the court's cross lines
        are ordered the same way, so a labelling is a choice of which
        candidates to use and which lines to call them — order is never in
        question. Every such choice of four or more is fitted, and the best
        one that holds within the residual tolerance wins, preferring the
        labelling that explains the most lines.

        This is what rejects the net's lower edge. Taken as the far baseline it
        is only 3.9 px out once the model is refitted around it, which no
        length or angle test would catch; but it costs eight times the residual
        of the true line, and against a model fitted without it, 17 px.
        """
        expected = self._court.cross_lines()
        best: Optional[tuple[int, float, dict[CourtLine, LineCandidate], PerspectiveModel]] = None

        for size in range(len(expected), MINIMUM_FIT_LINES - 1, -1):
            if size > len(candidates):
                continue
            for chosen in combinations(range(len(candidates)), size):
                picked = [candidates[index] for index in chosen]
                rows = [candidate.position for candidate in picked]
                for labels in combinations(expected, size):
                    distances = [self._court.line_distance(line) for line in labels]
                    model = fit(distances, rows)
                    if model is None or not model.is_consistent(self._max_residual):
                        continue
                    score = (size, -model.max_residual)
                    if best is None or score > (best[0], -best[1]):
                        best = (
                            size,
                            model.max_residual,
                            dict(zip(labels, picked)),
                            model,
                        )
            if best is not None:
                return best[2], best[3]
        return None, None

    def _describe_outlier(
        self, candidate: LineCandidate, model: PerspectiveModel
    ) -> str:
        """Explain why a well-supported horizontal was not called a court line."""
        nearest_line = None
        nearest_gap = None
        for line in self._court.cross_lines():
            gap = abs(model.image_y(self._court.line_distance(line)) - candidate.position)
            if nearest_gap is None or gap < nearest_gap:
                nearest_line, nearest_gap = line, gap
        text = (
            f"a horizontal at y={candidate.position:.0f} with "
            f"{candidate.support:.0%} frame support does not lie on the court "
            f"floor: the nearest court line, {nearest_line.value}, is "
            f"{nearest_gap:.0f}px away"
        )
        if nearest_gap <= _NET_EDGE_GAP_PIXELS:
            # Close enough to impersonate a court line, and persistent across
            # frames: on an end camera this is almost always the net's lower
            # edge, which hangs above the floor at the centre line's depth.
            return text + "; a persistent near miss here is usually the net's lower edge"
        return text

    def _confidence(
        self,
        lines: dict[CourtLine, LineSegment],
        support: dict[CourtLine, float],
        model: Optional[PerspectiveModel],
    ) -> float:
        """Return the smallest of three normalised margins.

        Coverage is how much of the court was identified. Support is how
        consistently its weakest line appeared across frames. Fit is how well
        the floor lines agree with one camera. These are the three ways the
        answer can be wrong, so the weakest caps the result rather than being
        averaged away — the rule FR-9 set.
        """
        if not lines:
            return 0.0
        coverage = len(lines) / len(self._court.court_lines())
        weakest_support = min(support.values()) if support else 0.0
        if model is None:
            return 0.0
        agreement = max(0.0, 1.0 - model.max_residual / self._max_residual)
        return min(coverage, weakest_support, agreement)