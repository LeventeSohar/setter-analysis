"""The camera model that decides which horizontals are floor lines.

A pinhole camera looking along a plane maps distance on that plane to image
row by

    y = a + b / (c + distance)

one expression with three parameters, whatever the camera's height or tilt.
The five lines running across a volleyball court sit at distances
``CourtModel`` already declares, so their image rows are not free: four of them
determine the model and the fifth either agrees with it or does not.

That is what separates a court line from the net. The net's lower edge hangs
about 1.4 m above the floor at the centre line's depth, and from a camera
behind the baseline it projects to within a few pixels of where the far
baseline belongs — measured at 17 px on the reference clip. It is longer,
straighter and never occluded, so every length-and-angle test prefers it. It is
not on the floor plane, so it does not fit this model.

Pure Python on purpose: no numpy, so the classification this supports stays
testable with nothing installed (NFR-R8).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

# The search range for ``c``, in metres. It is the distance from the camera to
# the near baseline plus the offset its height and tilt introduce, so it is
# positive and, for a camera in a hall, not enormous.
_C_MIN = 0.5
_C_MAX = 400.0
_COARSE_STEPS = 400
_REFINE_ROUNDS = 60


@dataclass(frozen=True)
class PerspectiveModel:
    """Maps a distance along the court, in metres, to an image row.

    ``max_residual`` is the largest gap in pixels between a fitted line's
    observed row and the row this model puts it at. It is the number that says
    whether a labelling is physically possible, not merely plausible.
    """

    a: float
    b: float
    c: float
    max_residual: float

    def image_y(self, distance: float) -> float:
        """Return the image row a floor line at this distance projects to."""
        return self.a + self.b / (self.c + distance)

    def is_consistent(self, tolerance: float) -> bool:
        """Return whether every fitted line sits within ``tolerance`` pixels."""
        return self.max_residual <= tolerance


def _solve(distances: Sequence[float], rows: Sequence[float], c: float):
    """Least squares for a and b with c fixed, since the model is linear in them."""
    us = [1.0 / (c + distance) for distance in distances]
    n = float(len(us))
    mean_u = sum(us) / n
    mean_y = sum(rows) / n
    denominator = sum((u - mean_u) ** 2 for u in us)
    if denominator == 0.0:
        return None
    b = sum((u - mean_u) * (y - mean_y) for u, y in zip(us, rows)) / denominator
    a = mean_y - b * mean_u
    residuals = [abs(y - (a + b * u)) for u, y in zip(us, rows)]
    squared = sum(residual * residual for residual in residuals)
    return a, b, squared, max(residuals)


def fit(
    distances: Sequence[float], rows: Sequence[float]
) -> Optional[PerspectiveModel]:
    """Fit the camera model to lines at known distances, or return None.

    Needs at least four lines: three would determine the three parameters
    exactly and every residual would be zero, so the fit could not disagree
    with anything. Four is the smallest number that can.

    ``c`` enters non-linearly, so it is searched rather than solved: a coarse
    scan to find the basin, then a ternary refinement inside it. With a and b
    solved exactly at each step this is fast and has no dependencies.
    """
    if len(distances) != len(rows):
        raise ValueError("distances and rows must be the same length")
    if len(distances) < 4:
        return None
    if len(set(distances)) != len(distances):
        raise ValueError("distances must be distinct")

    best_c = None
    best_squared = None
    step = (_C_MAX - _C_MIN) / _COARSE_STEPS
    for index in range(_COARSE_STEPS + 1):
        c = _C_MIN + index * step
        solved = _solve(distances, rows, c)
        if solved is None:
            continue
        if best_squared is None or solved[2] < best_squared:
            best_squared, best_c = solved[2], c

    if best_c is None:
        return None

    low = max(_C_MIN, best_c - step)
    high = min(_C_MAX, best_c + step)
    for _ in range(_REFINE_ROUNDS):
        first = low + (high - low) / 3.0
        second = high - (high - low) / 3.0
        left = _solve(distances, rows, first)
        right = _solve(distances, rows, second)
        if left is None or right is None:
            break
        if left[2] <= right[2]:
            high = second
        else:
            low = first

    c = (low + high) / 2.0
    solved = _solve(distances, rows, c)
    if solved is None:
        return None
    a, b, _squared, max_residual = solved
    return PerspectiveModel(a=a, b=b, c=c, max_residual=max_residual)
    