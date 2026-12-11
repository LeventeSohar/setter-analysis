"""
Reading still frames from disk, for this component.

A cv2 seam, like ``src/clip/source.py`` and ``src/court/images.py``. It is
near-identical to the latter and that duplication is deliberate rather than
careless: NFR-R6 forbids one stage importing another, and reaching into
``src.court`` for a file reader is exactly that import, caught by
``test_no_stage_imports_another_stage`` the first time it was written here.

The honest observation is that frame decoding is infrastructure and not stage
logic at all — it knows nothing about courts or players — so it belongs in a
shared component beside ``config``, ``courtmodel`` and ``dataset`` rather than
being copied into each stage that needs it. That is recorded in CONTEXT.md
section 12; this file is the small consistent thing until then.

Unlike the court's version this one returns no ``Size``: FR-2 works in court
metres through the transform and never needs the frame's pixel dimensions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2


class FrameError(Exception):
    """Raised when the frames cannot be read, with a message naming the fix."""


def load_frames(paths: Sequence[Path]) -> list[Any]:
    """Read every path as an image, in the order given.

    Order is load-bearing: a detection is paired with its frame index by
    position, so a reordered read would attach every detection to the wrong
    moment of the rally.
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
    return images
