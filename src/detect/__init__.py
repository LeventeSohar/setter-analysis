"""Player detection (FR-2): who is standing on the court, frame by frame."""

from src.detect.detector import (
    ConfigLike,
    DetectError,
    Detection,
    DetectionResult,
    Detector,
    PlayerDetector,
)

__all__ = [
    "ConfigLike",
    "DetectError",
    "Detection",
    "DetectionResult",
    "Detector",
    "PlayerDetector",
]
