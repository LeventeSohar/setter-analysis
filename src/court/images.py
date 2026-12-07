"""
Reading still frames from disk.

The only module in ``src/court`` besides ``hough.py`` that imports OpenCV, and
the reason ``src/court/cli.py`` no longer does (NFR-R2). cv2 is imported at
module level here, as a seam should: the point of a seam is that everything
else reaches the library only through it, and callers import this module lazily
so that importing ``src.court`` still needs no OpenCV (NFR-R8).

This is the same arrangement ``src/clip/source.py`` has behind ``FrameSource``.
The difference is that there is nothing to abstract here — a caller either wants
the pixels of a file or it does not — so this seam is a function rather than a
Protocol, and the composition root substitutes a different loader by passing
different images.

Every failure is one ``FrameError`` carrying a message that names the fix. The
CLI prints it and exits 1; it does not need to know which of the four ways the
frames were unusable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2

from src.dataset.schema import Size


class FrameError(Exception):
    """Raised when the frames cannot be read, with a message naming the fix."""


def load_frames(paths: Sequence[Path]) -> tuple[list[Any], Size]:
    """Read every path as an image and return the images and their common size.

    The size is returned rather than left to the caller because it comes from
    the decoded pixels, and reading ``image.shape`` at the call site would put
    knowledge of the image representation back outside this module.

    Raises ``FrameError`` when a path is missing, when a file is not an image,
    when the frames differ in size, or when no paths were given.
    """
    if not paths:
        raise FrameError("no frames were given")

    images: list[Any] = []
    for path in paths:
        if not Path(path).exists():
            raise FrameError(f"frame {str(path)!r} does not exist")
        image = cv2.imread(str(path))
        if image is None:
            raise FrameError(f"frame {str(path)!r} could not be read as an image")
        images.append(image)

    heights = {image.shape[0] for image in images}
    widths = {image.shape[1] for image in images}
    if len(heights) > 1 or len(widths) > 1:
        raise FrameError(
            "the frames are not all the same size, so they cannot be from one "
            "clip of a static camera"
        )

    height, width = images[0].shape[:2]
    return images, Size(width=width, height=height)
