"""The OpenCV line detector — the only module in this component that imports cv2.

Canny edges, then a probabilistic Hough transform. Keeping it here, behind the
``LineDetector`` Protocol in ``detector.py``, confines OpenCV to one file
(NFR-R2) and lets the classification be tested without an image or a codec
(NFR-R8). Swapping to an LSD or a learned line detector means writing a second
class in this module and nothing else.

This module finds *candidates*. It does not know what a volleyball court is,
and deliberately returns the floor graphics along with the real lines —
rejecting those is the classifier's job, on length and angle.
"""

from __future__ import annotations

from typing import Any, Protocol

import cv2
import numpy as np

from src.court.detector import CourtError, LineSegment
from src.dataset.schema import Point

CONFIG_KEY_CANNY_LOW = "court.canny_low"
CONFIG_KEY_CANNY_HIGH = "court.canny_high"
CONFIG_KEY_HOUGH_THRESHOLD = "court.hough_threshold"
CONFIG_KEY_HOUGH_MIN_LENGTH = "court.hough_min_length_pixels"
CONFIG_KEY_HOUGH_MAX_GAP = "court.hough_max_gap_pixels"


class ConfigLike(Protocol):
    """The only part of the config object this detector uses."""

    def get(self, key: str) -> Any:
        """Return the value for a dotted config key."""
        ...


class HoughLineDetector:
    """Finds straight segments with Canny edges and a probabilistic Hough transform."""

    def __init__(self, config: ConfigLike) -> None:
        """Read every threshold up front so an unset key fails here, not mid-clip."""
        self._canny_low = _read_whole(config, CONFIG_KEY_CANNY_LOW)
        self._canny_high = _read_whole(config, CONFIG_KEY_CANNY_HIGH)
        self._threshold = _read_whole(config, CONFIG_KEY_HOUGH_THRESHOLD)
        self._min_length = _read_whole(config, CONFIG_KEY_HOUGH_MIN_LENGTH)
        self._max_gap = _read_whole(config, CONFIG_KEY_HOUGH_MAX_GAP)

        if self._canny_low <= 0:
            raise CourtError(
                f"{CONFIG_KEY_CANNY_LOW} must be positive, got {self._canny_low}"
            )
        if self._canny_high <= self._canny_low:
            raise CourtError(
                f"{CONFIG_KEY_CANNY_HIGH} must exceed {CONFIG_KEY_CANNY_LOW}, "
                f"got {self._canny_high} and {self._canny_low}"
            )
        if self._threshold <= 0:
            raise CourtError(
                f"{CONFIG_KEY_HOUGH_THRESHOLD} must be positive, got {self._threshold}"
            )
        if self._min_length <= 0:
            raise CourtError(
                f"{CONFIG_KEY_HOUGH_MIN_LENGTH} must be positive, "
                f"got {self._min_length}"
            )
        if self._max_gap < 0:
            raise CourtError(
                f"{CONFIG_KEY_HOUGH_MAX_GAP} must not be negative, "
                f"got {self._max_gap}"
            )

    def detect(self, image: Any) -> tuple[LineSegment, ...]:
        """Return every straight segment found in one frame.

        The frame is converted to greyscale if it has colour channels. Court
        lines are painted white on a darker floor, so intensity alone carries
        them and the colour information only adds noise.
        """
        if image is None:
            raise CourtError("no frame was given to the line detector")

        array = np.asarray(image)
        if array.ndim == 3:
            grey = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
        elif array.ndim == 2:
            grey = array
        else:
            raise CourtError(
                f"expected a 2D or 3D frame, got an array with {array.ndim} dimensions"
            )

        edges = cv2.Canny(grey, self._canny_low, self._canny_high)
        found = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180.0,
            threshold=self._threshold,
            minLineLength=self._min_length,
            maxLineGap=self._max_gap,
        )
        if found is None:
            return ()

        return tuple(
            LineSegment(
                start=Point(x=float(x1), y=float(y1)),
                end=Point(x=float(x2), y=float(y2)),
            )
            for x1, y1, x2, y2 in found.reshape(-1, 4)
        )

    def __repr__(self) -> str:
        """Return a summary naming the thresholds this detector runs with."""
        return (
            f"HoughLineDetector(canny={self._canny_low}-{self._canny_high}, "
            f"threshold={self._threshold}, min_length={self._min_length}, "
            f"max_gap={self._max_gap})"
        )

def _read_whole(config: ConfigLike, key: str) -> int:
    """Read one whole number, turning any failure into this stage's error.

    ``int()`` would truncate 60.7 to 60 and read ``true`` as 1, so a value that
    is not already a whole number is refused rather than converted.
    """
    try:
        value = config.get(key)
    except Exception as error:
        raise CourtError(f"{key} is not available: {error}") from error
    if isinstance(value, bool) or not isinstance(value, int):
        raise CourtError(f"{key} must be a whole number, got {value!r}")
    return value
