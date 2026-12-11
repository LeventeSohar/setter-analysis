"""
Optimal assignment of rows to columns, for FR-5.

The Hungarian method with row and column potentials, in pure Python and with no
numpy (NFR-R2): the grids here are a dozen tracks against a dozen detections, so
the O(n^2 m) cost is nothing and a library would buy nothing but a dependency.

Why optimal and not greedy
--------------------------
Greedy takes the cheapest pair first and pays for it later. Two players crossing
produce a frame where the cheapest single pair is the wrong one, and taking it
forces the other player onto the leftover detection: a silent identity swap.
FR-10 measures how far a player travelled toward the setting zone, so a swap
mid-approach turns one converging player into two that each moved half as far.

What it deliberately does not take
----------------------------------
An infinite cost. A sentinel infinity makes every matching tie when no legal one
exists, and the solver's answer becomes arbitrary. Forbidding a pair is the
caller's job: give it a finite cost larger than every legal cost combined, then
discard it from the answer.
"""

from __future__ import annotations

import math
from typing import Sequence


def solve_assignment(costs: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Return the (row, column) pairs that minimise the total cost.

    Every row is assigned when there are no more rows than columns, and every
    column otherwise; the leftovers are simply absent from the answer. Pairs are
    sorted by row. An empty grid, or a grid of empty rows, has no pairs.

    Raises ``ValueError`` when the grid is ragged or holds anything that is not
    a finite number. Both are caller bugs, not facts about footage.
    """
    rows = len(costs)
    if rows == 0:
        return []
    columns = len(costs[0])
    for index, row in enumerate(costs):
        if len(row) != columns:
            raise ValueError(
                f"the cost grid is ragged: row 0 has {columns} columns and "
                f"row {index} has {len(row)}"
            )
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"the cost grid holds {value!r}, not a number")
            if not math.isfinite(value):
                raise ValueError(
                    f"the cost grid holds {value!r}; forbid a pair with a large "
                    f"finite cost, never an infinite one"
                )
    if columns == 0:
        return []

    if rows <= columns:
        return _solve(costs, rows, columns)
    transposed = [[costs[row][column] for row in range(rows)] for column in range(columns)]
    return sorted((row, column) for column, row in _solve(transposed, columns, rows))


def _solve(
    costs: Sequence[Sequence[float]], rows: int, columns: int
) -> list[tuple[int, int]]:
    """Assign every row of a grid with no more rows than columns.

    Indices inside are one-based, with column zero a virtual column holding the
    row being inserted. That is the classical formulation and it keeps the
    augmenting-path bookkeeping free of special cases.
    """
    row_potential = [0.0] * (rows + 1)
    column_potential = [0.0] * (columns + 1)
    owner = [0] * (columns + 1)  # owner[j]: the row assigned to column j, 0 if none
    previous = [0] * (columns + 1)

    for row in range(1, rows + 1):
        owner[0] = row
        current = 0
        slack = [math.inf] * (columns + 1)
        used = [False] * (columns + 1)
        while True:
            used[current] = True
            assigned_row = owner[current]
            step = math.inf
            next_column = 0
            for column in range(1, columns + 1):
                if used[column]:
                    continue
                reduced = (
                    costs[assigned_row - 1][column - 1]
                    - row_potential[assigned_row]
                    - column_potential[column]
                )
                if reduced < slack[column]:
                    slack[column] = reduced
                    previous[column] = current
                if slack[column] < step:
                    step = slack[column]
                    next_column = column
            for column in range(columns + 1):
                if used[column]:
                    row_potential[owner[column]] += step
                    column_potential[column] -= step
                else:
                    slack[column] -= step
            current = next_column
            if owner[current] == 0:
                break
        while current != 0:
            back = previous[current]
            owner[current] = owner[back]
            current = back

    return sorted(
        (owner[column] - 1, column - 1)
        for column in range(1, columns + 1)
        if owner[column] != 0
    )
