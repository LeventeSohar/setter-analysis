"""Court calibration (FR-6, FR-7): the image-to-court transform.

Exports the stage and its vocabulary. The homography solver is reachable at
``src.calibration.homography`` but is not re-exported here: it is the stage's
implementation, and a caller reaching for it is usually about to skip the gates
that stop a bow tie becoming a calibration.
"""

from src.calibration.calibration import (
    CalibrationError,
    CalibrationResult,
    CourtBoundary,
    CourtCalibration,
    CrossLineCheck,
    Segment,
)

__all__ = [
    "CalibrationError",
    "CalibrationResult",
    "CourtBoundary",
    "CourtCalibration",
    "CrossLineCheck",
    "Segment",
]
