"""Player detection (FR-2) and the ball's path (FR-3), frame by frame."""

from src.detect.ball import (
    BallCandidate,
    BallError,
    BallFinder,
    BallResult,
    BallTrack,
    BallTracker,
    apply_ball,
)
from src.detect.detector import (
    ConfigLike,
    DetectError,
    Detection,
    DetectionResult,
    Detector,
    PlayerDetector,
)

__all__ = [
    "BallCandidate",
    "BallError",
    "BallFinder",
    "BallResult",
    "BallTrack",
    "BallTracker",
    "ConfigLike",
    "DetectError",
    "Detection",
    "DetectionResult",
    "Detector",
    "PlayerDetector",
    "apply_ball",
]
