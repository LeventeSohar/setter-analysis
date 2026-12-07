"""court line detection: find the painted lines and label them (FR-4)"""

from src.court.detector import (
    CONFIG_KEY_MAX_CROSS_ANGLE,
    CONFIG_KEY_MERGE_TOLERANCE,
    CONFIG_KEY_MIN_LINE_LENGTH,
    CONFIG_KEY_MIN_SIDE_ANGLE,
    ConfigLike,
    CourtDetection,
    CourtDetector,
    CourtError,
    LineDetector,
    LineSegment,
)

__all__ = [
    "CONFIG_KEY_MAX_CROSS_ANGLE",
    "CONFIG_KEY_MERGE_TOLERANCE",
    "CONFIG_KEY_MIN_LINE_LENGTH",
    "CONFIG_KEY_MIN_SIDE_ANGLE",
    "ConfigLike",
    "CourtDetection",
    "CourtDetector",
    "CourtError",
    "LineDetector",
    "LineSegment",
]