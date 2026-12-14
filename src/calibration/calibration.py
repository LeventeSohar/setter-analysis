"""
Court calibration (FR-6, FR-7).

Turns FR-4's labelled court lines into the image-to-court transform every later
stage works in. Intersects the four bounding lines for the court corners, pairs
them with the corners CourtModel declares, and solves the homography.

Every court dimension comes from CourtModel (NFR-R5). Every threshold comes from
the config object, duck-typed on ``get(key)`` so this module imports no other
stage and its tests need no config loader (NFR-R4, NFR-R6, NFR-R8). Nothing is
opened or detected in ``__init__``.

Why the fit residual is not the confidence
------------------------------------------
Four corners and eight unknowns: the residual is zero by construction. It
measures arithmetic, not whether the four corners were the right four. FR-4 met
this one dimension down — three cross lines fit a camera exactly and could never
contradict it, which is why it insists on four — and FR-4's first version
labelled an advertising banner while reporting confidence 1.0.

So confidence comes from the lines the fit did NOT use. The near attack line,
centre line and far attack line sit at distances CourtModel declares; project
them through the fitted transform and they must land there. A calibration with
no such check is one nothing can contradict, so it scores zero agreement and
says so in a note rather than scoring well by default.

Which corner is which
---------------------
Derived from the image, never taken on trust. The camera sits behind the near
baseline, so the near corners have the larger image ``y`` and the camera-left
corner the smaller image ``x``. The same reasoning tells the two sidelines
apart, which is why they arrive as ``first`` and ``second`` rather than left and
right.

Three gates run before the solver, because each describes a corner assignment
the solver would accept while mapping the court inside out or back to front:

- every pair of lines must actually cross
- the four corners must form a convex quadrilateral in order
- the near edge must span more pixels than the far edge, which perspective
  guarantees for any camera behind a baseline

A failure in any of them reports; it does not raise. Bad footage is what this
stage exists to notice. Only wiring faults raise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Protocol, Sequence

from src.calibration.homography import (
    fit_transform,
    intersect,
    is_convex_quadrilateral,
    project,
    residuals,
)
from src.courtmodel.model import CourtModel
from src.dataset.schema import Calibration, CourtLineSegment, Point

CONFIG_KEY_MIN_CONFIDENCE = "calibration.min_confidence"
CONFIG_KEY_MAX_CHECK_ERROR = "calibration.max_check_error_metres"


class CalibrationError(Exception):
    """Raised when the stage cannot run at all, not when it cannot decide."""


class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""

    def get(self, key: str) -> Any:
        """Return the value for a dotted config key."""
        ...


Segment = tuple[Point, Point]
"""Two image points on a line. Treated as a line, not as a bounded segment."""


@dataclass(frozen=True)
class CourtBoundary:
    """The four lines that bound the court, in image coordinates.

    The sidelines are ``first`` and ``second`` rather than left and right
    because which is which is worked out from where they cross the near
    baseline. Naming them here would be an assumption the caller could get
    wrong silently, and a left/right swap mirrors every later stage's idea of
    the court.
    """

    near_baseline: Segment
    far_baseline: Segment
    first_sideline: Segment
    second_sideline: Segment


@dataclass(frozen=True)
class CrossLineCheck:
    """A cross line held back from the fit, and the distance it must sit at.

    ``distance`` is metres along the court from the near baseline, as
    ``CourtModel`` declares it. These are the stage's only independent evidence
    that the corners were the right corners.
    """

    name: str
    segment: Segment
    distance: float


@dataclass(frozen=True)
class CalibrationResult:
    """What the stage found, and how much of it can be trusted.

    ``transform`` is ``None`` whenever the stage could not produce one, which is
    every case a gate rejected as well as a singular solve. ``is_resolved``
    is the single question a caller should ask; ``notes`` says why when it is
    false, and also when it is true but unverified.
    """

    transform: Optional[list[list[float]]] = None
    corners: Optional[tuple[Point, Point, Point, Point]] = None
    confidence: float = 0.0
    is_resolved: bool = False
    check_errors: Mapping[str, float] = field(default_factory=dict)
    predicted_lines: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def rests_on_inference(self) -> bool:
        """Return whether any line reaching a corner was placed, not seen.

        FR-4 reports a line its camera model could place but never saw. A corner
        built from one is a corner nobody observed, so a caller deciding whether
        to trust this calibration needs to know — and this is a flag rather than
        a confidence penalty because any coefficient would be a threshold with
        no measurement behind it, which NFR-R4 exists to prevent.
        """
        return bool(self.predicted_lines)

    @property
    def max_check_error(self) -> Optional[float]:
        """Return the worst independent error in metres, or None if unchecked."""
        if not self.check_errors:
            return None
        return max(self.check_errors.values())

    def to_court(self, point: Point) -> Optional[Point]:
        """Project an image point into court metres.

        ``None`` when the stage produced no transform, or when the point lands
        on the transform's horizon. A caller that needs every point placed must
        check, because a point behind the camera has no court position.
        """
        if self.transform is None:
            return None
        return project(self.transform, point)

    def as_calibration(
        self,
        court_lines: Sequence[CourtLineSegment] = (),
        missing_lines: Sequence[str] = (),
    ) -> Optional[Calibration]:
        """Return this result as the dataset record, or None if unresolved.

        The lines are passed back in rather than held by this stage: they are
        FR-4's output and this stage only borrowed them, so storing a second
        copy would be two places to disagree. An unresolved result returns
        ``None`` so that ``Dataset.calibration`` stays unset rather than
        carrying a transform nobody should use.
        """
        if self.transform is None or not self.is_resolved:
            return None
        return Calibration(
            transform=[list(row) for row in self.transform],
            court_lines=list(court_lines),
            confidence=self.confidence,
            camera_model=None,
            missing_lines=list(missing_lines),
        )


class CourtCalibration:
    """Compute the image-to-court transform for one clip (FR-6, FR-7)."""

    def __init__(self, config: ConfigLike, court: Optional[CourtModel] = None) -> None:
        """Read and validate every threshold, so an unset key fails here.

        Raises ``CalibrationError`` rather than letting a missing threshold
        surface mid-clip from three frames down.
        """
        self._court = CourtModel() if court is None else court
        self._min_confidence = self._read_fraction(config, CONFIG_KEY_MIN_CONFIDENCE)
        self._max_check_error = self._read_positive(config, CONFIG_KEY_MAX_CHECK_ERROR)

    @property
    def court(self) -> CourtModel:
        """Return the court geometry this stage measures against."""
        return self._court

    @property
    def court_corners(self) -> tuple[Point, Point, Point, Point]:
        """Return the four court corners in metres, in boundary order.

        Near-left first, then near-right, far-right, far-left — the order the
        corners are traversed, which is what the convexity gate assumes. Only
        ``width`` and ``length`` are needed, so this holds for any court
        ``CourtModel`` describes.
        """
        width = self._court.width
        length = self._court.length
        return (
            Point(x=0.0, y=0.0),
            Point(x=width, y=0.0),
            Point(x=width, y=length),
            Point(x=0.0, y=length),
        )

    def calibrate(
        self,
        boundary: CourtBoundary,
        checks: Sequence[CrossLineCheck] = (),
        detection_confidence: float = 1.0,
        predicted_lines: Sequence[str] = (),
    ) -> CalibrationResult:
        """Compute the transform, verify it against lines held out of the fit.

        ``detection_confidence`` is FR-4's own confidence. It gates and does
        not cap: at zero FR-4 stood behind none of its labelling — it refused
        one that changed with the frames sampled, or had one frame, which
        nothing can contradict — so the result is unresolved, because a refused
        labelling's lines would otherwise be calibrated anyway. Any other value
        leaves the confidence to the lines held out of the fit, which judge the
        calibration directly in metres. Capping by FR-4's pixel fit made a
        calibration checked to 0.03-0.11 m on rally_0011 score 0.25; on every
        wrong court the earlier FR-4 produced, the held-out lines alone missed
        by 1.3 m or more.
        ``predicted_lines`` names any boundary line FR-4 placed from its camera
        model without seeing it. Only the caller knows which detected line filled
        which role, so only the caller can say; pass the names of boundary lines
        only. It sets ``rests_on_inference`` and adds a note, and deliberately
        does not scale the confidence — inference must never be mistaken for
        detection, but any coefficient for how much worse it is would be a
        threshold with no measurement behind it.
        """
        notes: list[str] = []

        if not 0.0 <= detection_confidence <= 1.0:
            raise CalibrationError(
                f"detection_confidence must be between 0 and 1, got {detection_confidence!r}"
            )
        if detection_confidence == 0.0:
            return CalibrationResult(
                notes=(
                    "FR-4's confidence is zero: it refused its labelling or had "
                    "nothing to contradict it, so its lines are not calibrated",
                )
            )

        corners = self.corners_from_boundary(boundary)
        if corners is None:
            return CalibrationResult(
                notes=("two of the four bounding lines do not cross, so the court "
                       "has no corner there",)
            )

        gate = self._gate(corners)
        if gate is not None:
            return CalibrationResult(corners=corners, notes=(gate,))

        correspondences = list(zip(corners, self.court_corners))
        transform = fit_transform(correspondences)
        if transform is None:
            return CalibrationResult(
                corners=corners,
                notes=("the four corners carry too little information to fit a "
                       "transform; they are collinear or coincident",),
            )

        check_errors = self._check(transform, checks)

        if not check_errors:
            agreement = 0.0
            notes.append(
                "no cross line was available to check the transform against, so "
                "nothing can contradict it; confidence is zero by design, not by "
                "measurement"
            )
        else:
            worst = max(check_errors.values())
            agreement = max(0.0, 1.0 - worst / self._max_check_error)
            if worst > self._max_check_error:
                notes.append(
                    f"a held-out line misses its true distance by {worst:.2f} m, "
                    f"over the {self._max_check_error:.2f} m tolerance, so the "
                    f"corners are probably not the court's corners"
                )

        confidence = agreement
        if predicted_lines:
            notes.append(
                "a corner rests on a line FR-4 placed without seeing it: "
                + ", ".join(sorted(predicted_lines))
            )

        resolved = confidence >= self._min_confidence
        if not resolved:
            notes.append(
                f"confidence {confidence:.3f} is under the configured minimum "
                f"{self._min_confidence:.3f}"
            )

        return CalibrationResult(
            transform=transform,
            corners=corners,
            confidence=confidence,
            is_resolved=resolved,
            check_errors=check_errors,
            predicted_lines=tuple(sorted(predicted_lines)),
            notes=tuple(notes),
        )

    def corners_from_boundary(
        self, boundary: CourtBoundary
    ) -> Optional[tuple[Point, Point, Point, Point]]:
        """Intersect the bounding lines and return the corners in traversal order.

        Near-left, near-right, far-right, far-left, worked out from the image
        rather than from the order the caller supplied: the near corners are the
        ones lower in the frame, and the camera-left corner is the one further
        left. ``None`` when any pair of lines does not cross.
        """
        crossings = {
            ("near", "first"): intersect(boundary.near_baseline, boundary.first_sideline),
            ("near", "second"): intersect(boundary.near_baseline, boundary.second_sideline),
            ("far", "first"): intersect(boundary.far_baseline, boundary.first_sideline),
            ("far", "second"): intersect(boundary.far_baseline, boundary.second_sideline),
        }
        if any(point is None for point in crossings.values()):
            return None

        near_first = crossings[("near", "first")]
        near_second = crossings[("near", "second")]
        far_first = crossings[("far", "first")]
        far_second = crossings[("far", "second")]
        assert near_first and near_second and far_first and far_second

        # Image y grows downward and the camera is behind the near baseline, so
        # the near corners sit lower in the frame. Checked rather than assumed:
        # the gate below rejects the arrangement if this is not so.
        near_mean = (near_first.y + near_second.y) / 2.0
        far_mean = (far_first.y + far_second.y) / 2.0
        if far_mean > near_mean:
            near_first, far_first = far_first, near_first
            near_second, far_second = far_second, near_second

        # The camera's left is the smaller x, and the first sideline is not
        # necessarily the left one.
        if near_first.x <= near_second.x:
            near_left, near_right = near_first, near_second
            far_left, far_right = far_first, far_second
        else:
            near_left, near_right = near_second, near_first
            far_left, far_right = far_second, far_first

        return (near_left, near_right, far_right, far_left)

    def _gate(self, corners: tuple[Point, Point, Point, Point]) -> Optional[str]:
        """Return why this corner arrangement cannot be a court, or None."""
        if not is_convex_quadrilateral(corners):
            return (
                "the four corners do not form a convex quadrilateral in order, so "
                "two of the court's edges cross; a transform fitted to them would "
                "map the court inside out"
            )

        near_left, near_right, far_right, far_left = corners
        near_span = abs(near_right.x - near_left.x)
        far_span = abs(far_right.x - far_left.x)
        if near_span <= far_span:
            return (
                f"the near baseline spans {near_span:.1f} px and the far baseline "
                f"{far_span:.1f} px; a camera behind a baseline always sees the "
                f"near one wider, so the halves are swapped or the camera is not "
                f"behind the court"
            )
        return None

    def _check(
        self, transform: Sequence[Sequence[float]], checks: Sequence[CrossLineCheck]
    ) -> dict[str, float]:
        """Return how far each held-out line lands from its true distance.

        Both endpoints are projected and the worse of the two is kept, because a
        line that is right at one end and wrong at the other is a worse failure
        than one uniformly offset, and averaging would hide it.
        """
        errors: dict[str, float] = {}
        for check in checks:
            worst = 0.0
            for endpoint in check.segment:
                placed = project(transform, endpoint)
                if placed is None:
                    worst = float("inf")
                    break
                worst = max(worst, abs(placed.y - check.distance))
            errors[check.name] = worst
        return errors

    def corner_residual(
        self,
        transform: Sequence[Sequence[float]],
        corners: tuple[Point, Point, Point, Point],
    ) -> float:
        """Return the worst corner residual in metres.

        Exposed for reporting only. On four corners this is arithmetic noise by
        construction — see the module docstring — so it must never be read as a
        measure of whether the calibration is right.
        """
        return max(residuals(transform, list(zip(corners, self.court_corners))))

    @staticmethod
    def _read_fraction(config: ConfigLike, key: str) -> float:
        """Read a config value that must be a fraction from 0 to 1."""
        value = CourtCalibration._read_number(config, key)
        if not 0.0 <= value <= 1.0:
            raise CalibrationError(f"{key} must be between 0 and 1, got {value!r}")
        return value

    @staticmethod
    def _read_positive(config: ConfigLike, key: str) -> float:
        """Read a config value that must be greater than zero."""
        value = CourtCalibration._read_number(config, key)
        if value <= 0.0:
            raise CalibrationError(f"{key} must be greater than 0, got {value!r}")
        return value

    @staticmethod
    def _read_number(config: ConfigLike, key: str) -> float:
        """Read one config value, turning any failure into this stage's error."""
        try:
            value = config.get(key)
        except Exception as error:
            raise CalibrationError(f"{key} is not available: {error}") from error
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CalibrationError(f"{key} must be a number, got {value!r}")
        return float(value)
