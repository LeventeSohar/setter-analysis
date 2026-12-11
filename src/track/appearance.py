"""
The torso colour of a detected person, for FR-5. A cv2 seam.

FR-5 stops identities swapping where near and far players overlap at the net,
and the thing that separates them there is the jersey: measured on rally_0001,
the near team's torsos sit at a median (a*, b*) of (38, 11) in CIELAB and the
far team's at (-5, 37), fifty units apart, where one player's own colour moves a
median 1 unit from one frame to the next. Box height does not separate them,
because YOLO clips a jumper's box by up to 30% in a single frame.

The measurement is the per-channel median of a* and b* over a torso crop: a
band of rows across the middle of the box, narrower than it so the arms and the
background beside the body stay out. Lightness is left out on purpose, since a
shadow or a floodlight changes it and the jersey does not change at all. The
median, not the mean, so a ball or a neighbour's arm crossing the crop does not
drag the reading toward its own colour.

cv2 and numpy are imported inside ``measure``, not at the top, so the config
validation in ``TorsoColour.__init__`` runs and is tested with neither present.
Callers import this module lazily, like every other seam (NFR-R2).

What it deliberately does not do
--------------------------------
It does not name teams or find the libero. It returns a colour, and FR-5 uses it
only to refuse a match. Clustering colours into sides is FR-8's.
"""

from __future__ import annotations

import math
from typing import Any, Protocol

from src.dataset.schema import Rect
from src.track.tracker import TrackError

CONFIG_KEY_TORSO_TOP = "track.torso_top_fraction"
CONFIG_KEY_TORSO_BOTTOM = "track.torso_bottom_fraction"
CONFIG_KEY_TORSO_WIDTH = "track.torso_width_fraction"

# OpenCV stores CIELAB's a* and b* in an 8-bit image shifted by half the range,
# so a neutral grey reads 128 on both. This is the encoding, not a threshold.
LAB_NEUTRAL = 128.0


class ConfigLike(Protocol):
    """The only part of the config object this module uses."""

    def get(self, key: str) -> Any:
        """Return the value for a dotted config key."""
        ...


class TorsoColour:
    """Measure the jersey colour inside a detected person's box."""

    def __init__(self, config: ConfigLike) -> None:
        """Read and validate the torso crop, so an unset key fails here."""
        self._top = self._read_fraction(config, CONFIG_KEY_TORSO_TOP)
        self._bottom = self._read_fraction(config, CONFIG_KEY_TORSO_BOTTOM)
        self._width = self._read_fraction(config, CONFIG_KEY_TORSO_WIDTH)
        if not self._top < self._bottom:
            raise TrackError(
                f"{CONFIG_KEY_TORSO_TOP} is {self._top:g} and {CONFIG_KEY_TORSO_BOTTOM} "
                f"is {self._bottom:g}; the torso's top must lie above its bottom"
            )

    @property
    def top_fraction(self) -> float:
        """Return where the torso crop starts, as a fraction of box height."""
        return self._top

    @property
    def bottom_fraction(self) -> float:
        """Return where the torso crop ends, as a fraction of box height."""
        return self._bottom

    @property
    def width_fraction(self) -> float:
        """Return the crop's width as a fraction of the box's, centred on it."""
        return self._width

    def crop(self, box: Rect) -> tuple[int, int, int, int]:
        """Return the torso crop as pixel bounds (left, top, right, bottom).

        Bounds are half-open, as an image slice takes them, and not yet clipped
        to the image.
        """
        side = box.width * (1.0 - self._width) / 2.0
        return (
            int(box.x + side),
            int(box.y + box.height * self._top),
            int(math.ceil(box.x + box.width - side)),
            int(math.ceil(box.y + box.height * self._bottom)),
        )

    def measure(self, image: Any, box: Rect) -> tuple[float, float]:
        """Return the torso's median CIELAB (a*, b*), neutral grey at (0, 0).

        Raises ``TrackError`` when the crop holds no pixel inside the image:
        FR-2 only reports boxes it found in that image, so a box outside it is
        a wiring fault, the wrong frame paired with the detection.
        """
        import cv2
        import numpy

        height, width = image.shape[:2]
        left, top, right, bottom = self.crop(box)
        left, top = max(left, 0), max(top, 0)
        right, bottom = min(right, width), min(bottom, height)
        if right <= left or bottom <= top:
            raise TrackError(
                f"the torso crop of box at ({box.x:.0f}, {box.y:.0f}) size "
                f"{box.width:.0f}x{box.height:.0f} holds no pixel of a "
                f"{width}x{height} image; the detection is paired with the wrong frame"
            )
        lab = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2LAB)
        return (
            float(numpy.median(lab[:, :, 1])) - LAB_NEUTRAL,
            float(numpy.median(lab[:, :, 2])) - LAB_NEUTRAL,
        )

    @staticmethod
    def _read_fraction(config: ConfigLike, key: str) -> float:
        """Read one number above 0 and at most 1."""
        try:
            value = config.get(key)
        except Exception as error:
            raise TrackError(f"{key} is not available: {error}") from error
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TrackError(f"{key} must be a number, got {value!r}")
        if not math.isfinite(value) or not 0.0 < value <= 1.0:
            raise TrackError(f"{key} must be above 0 and at most 1, got {value!r}")
        return float(value)
