"""
The projective transform between image pixels and court metres.

Pure Python, no numpy, for the same reasons `src/court/perspective.py` is: the
schema stores a transform as plain lists so two of them compare with ``==`` in a
test, and keeping numpy out of this module means the whole of FR-6/7 is testable
with no third-party library present (NFR-R2, NFR-R8).

The model
---------
A plane-to-plane projective map, eight degrees of freedom::

    X = (h0 x + h1 y + h2) / (h6 x + h7 y + 1)
    Y = (h3 x + h4 y + h5) / (h6 x + h7 y + 1)

Fixing ``h8 = 1`` is safe here because a transform that sends a finite image
point to infinity is not a calibration of a court anyone filmed.

Each correspondence gives two linear equations in the eight unknowns, so four
points determine the map exactly. More than four is solved by least squares
through the normal equations.

Why no normalisation
--------------------
The textbook solver conditions the system by translating and scaling the points
first. Measured on an end-camera view of a 1280x720 frame, the direct solve
returns the four corners to within 7e-15 metres and round-trips through its own
inverse to 1.8e-14. Normalisation would buy nothing at these magnitudes, so it
is left out and this paragraph records that the choice was measured rather than
assumed. If a clip ever arrives whose residuals look odd, this is the first
thing to add back.
"""

from __future__ import annotations

from typing import Optional, Sequence

from src.dataset.schema import Point

SINGULAR_TOLERANCE = 1e-12
"""A pivot smaller than this means the system has no unique solution."""

IDENTITY: list[list[float]] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
]


def solve_linear_system(
    matrix: Sequence[Sequence[float]], vector: Sequence[float]
) -> Optional[list[float]]:
    """Solve ``matrix @ x = vector`` by Gauss-Jordan with partial pivoting.

    Returns ``None`` when the system is singular, which is how a degenerate set
    of correspondences reports itself: four points that are collinear, or two
    that coincide, carry less information than the eight unknowns need. Reporting
    rather than raising, because degenerate footage is a finding (NFR: stages
    report, only wiring raises).
    """
    size = len(matrix)
    if any(len(row) != size for row in matrix) or len(vector) != size:
        raise ValueError(
            f"a {size}x{size} system needs {size} rows of {size} and "
            f"{size} values, got rows of "
            f"{sorted({len(row) for row in matrix})} and {len(vector)} values"
        )

    augmented = [list(row) + [vector[index]] for index, row in enumerate(matrix)]

    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < SINGULAR_TOLERANCE:
            return None
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]

        scale = 1.0 / augmented[column][column]
        for index in range(column, size + 1):
            augmented[column][index] *= scale

        for row in range(size):
            if row == column or augmented[row][column] == 0.0:
                continue
            factor = augmented[row][column]
            for index in range(column, size + 1):
                augmented[row][index] -= factor * augmented[column][index]

    return [augmented[index][size] for index in range(size)]


def fit_transform(
    correspondences: Sequence[tuple[Point, Point]]
) -> Optional[list[list[float]]]:
    """Return the 3x3 transform taking the first point of each pair to the second.

    ``correspondences`` pairs an image point with the court point it is known to
    be, in that order. Four pairs are the minimum and are solved exactly; more
    are solved by least squares.

    Returns ``None`` when there are fewer than four pairs or the system is
    singular.
    """
    if len(correspondences) < 4:
        return None

    rows: list[list[float]] = []
    values: list[float] = []
    for source, target in correspondences:
        rows.append(
            [source.x, source.y, 1.0, 0.0, 0.0, 0.0, -target.x * source.x, -target.x * source.y]
        )
        values.append(target.x)
        rows.append(
            [0.0, 0.0, 0.0, source.x, source.y, 1.0, -target.y * source.x, -target.y * source.y]
        )
        values.append(target.y)

    if len(rows) == 8:
        solution = solve_linear_system(rows, values)
    else:
        size = 8
        normal = [
            [sum(row[i] * row[j] for row in rows) for j in range(size)]
            for i in range(size)
        ]
        right = [
            sum(rows[k][i] * values[k] for k in range(len(rows))) for i in range(size)
        ]
        solution = solve_linear_system(normal, right)

    if solution is None:
        return None

    return [
        [solution[0], solution[1], solution[2]],
        [solution[3], solution[4], solution[5]],
        [solution[6], solution[7], 1.0],
    ]


def project(transform: Sequence[Sequence[float]], point: Point) -> Optional[Point]:
    """Apply a 3x3 transform to a point.

    Returns ``None`` when the point lands on the transform's horizon, where the
    homogeneous divisor vanishes. A caller asking for a point behind the camera
    gets no answer rather than a very large wrong one.
    """
    divisor = (
        transform[2][0] * point.x + transform[2][1] * point.y + transform[2][2]
    )
    if abs(divisor) < SINGULAR_TOLERANCE:
        return None
    return Point(
        x=(transform[0][0] * point.x + transform[0][1] * point.y + transform[0][2])
        / divisor,
        y=(transform[1][0] * point.x + transform[1][1] * point.y + transform[1][2])
        / divisor,
    )


def residuals(
    transform: Sequence[Sequence[float]],
    correspondences: Sequence[tuple[Point, Point]],
) -> list[float]:
    """Return how far each correspondence lands from where it should, per pair.

    Distance in the target's units, so metres for an image-to-court transform.
    A pair that projects onto the horizon contributes ``inf`` rather than being
    skipped: a correspondence the transform cannot place at all is the worst
    possible fit, not a missing measurement.
    """
    distances = []
    for source, target in correspondences:
        projected = project(transform, source)
        if projected is None:
            distances.append(float("inf"))
            continue
        distances.append(
            ((projected.x - target.x) ** 2 + (projected.y - target.y) ** 2) ** 0.5
        )
    return distances


def intersect(
    first: tuple[Point, Point], second: tuple[Point, Point]
) -> Optional[Point]:
    """Return where two infinite lines through the given segments cross.

    The segments are treated as lines, not as bounded segments, because a court
    line detected from footage usually stops short of the corner it defines —
    the paint is occluded by a player or the line simply fades. The crossing is
    the corner whether or not either segment reaches it.

    Returns ``None`` when the lines are parallel, which includes the case of one
    segment having zero length.
    """
    (x1, y1), (x2, y2) = (first[0].x, first[0].y), (first[1].x, first[1].y)
    (x3, y3), (x4, y4) = (second[0].x, second[0].y), (second[1].x, second[1].y)

    first_dx, first_dy = x2 - x1, y2 - y1
    second_dx, second_dy = x4 - x3, y4 - y3

    denominator = first_dx * second_dy - first_dy * second_dx
    if abs(denominator) < SINGULAR_TOLERANCE:
        return None

    along = ((x3 - x1) * second_dy - (y3 - y1) * second_dx) / denominator
    return Point(x=x1 + along * first_dx, y=y1 + along * first_dy)


def is_convex_quadrilateral(corners: Sequence[Point]) -> bool:
    """Return whether four points form a convex quadrilateral in the given order.

    Used to reject a corner assignment before it reaches the solver. Four points
    in the wrong order describe a bow tie, which is not singular — the solver
    returns a transform for it, with tiny residuals, that maps the court inside
    out. That is the same failure as FR-4's advertising banner: a confident
    answer to the wrong question.
    """
    if len(corners) != 4:
        return False

    signs = []
    for index in range(4):
        a = corners[index]
        b = corners[(index + 1) % 4]
        c = corners[(index + 2) % 4]
        cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x)
        if abs(cross) < SINGULAR_TOLERANCE:
            return False
        signs.append(cross > 0.0)

    return all(signs) or not any(signs)
