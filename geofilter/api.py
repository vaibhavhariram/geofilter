"""Public API for point-in-polygon filtering."""

from __future__ import annotations

import numpy as np

from geofilter.backends import NUMBA_AVAILABLE, within_numba, within_python
from geofilter.polygon import Polygon


def within(
    points_xy: np.ndarray,
    poly: Polygon,
    backend: str = "auto",
) -> np.ndarray:
    """
    Test which points lie inside (or on the boundary of) the polygon.

    Uses bbox pruning before point-in-polygon. Boundary points are treated as inside.

    Args:
        points_xy: Array of shape (N, 2) float64, each row (x, y).
        poly: Polygon from Polygon.from_xy().
        backend: "auto" (prefer numba), "numba", or "python".

    Returns:
        Boolean array of shape (N,) - True where point is inside or on boundary.
    """
    if backend == "auto":
        backend = "numba" if NUMBA_AVAILABLE else "python"

    if backend == "numba":
        if not NUMBA_AVAILABLE:
            raise RuntimeError(
                "numba backend requested but numba is not installed. "
                "Install with: pip install numba"
            )
        return within_numba(points_xy, poly)
    if backend == "python":
        return within_python(points_xy, poly)

    raise ValueError(f"Unknown backend: {backend}. Use 'auto', 'numba', or 'python'.")
