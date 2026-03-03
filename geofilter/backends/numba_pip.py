"""Numba-accelerated point-in-polygon backend."""

from __future__ import annotations

import numpy as np

from geofilter.polygon import Polygon

try:
    from numba import njit
except ImportError:
    njit = None

_BOUNDARY_EPS = 1e-10


@njit(cache=True)
def _ray_crosses_edge_numba(
    px: float, py: float, x0: float, y0: float, dx: float, dy: float
) -> int:
    """Ray from (px, py) right: crosses edge? 1=yes, 0=no, -1=on boundary."""
    x1 = x0 + dx
    y1 = y0 + dy

    ymin = min(y0, y1)
    ymax = max(y0, y1)
    if py < ymin or py > ymax:
        return 0
    if abs(py - ymin) < _BOUNDARY_EPS or abs(py - ymax) < _BOUNDARY_EPS:
        xmin = min(x0, x1)
        xmax = max(x0, x1)
        if xmin - _BOUNDARY_EPS <= px <= xmax + _BOUNDARY_EPS:
            return -1
        return 0

    if abs(dy) < 1e-15:
        return 0
    t = (py - y0) / dy
    x_int = x0 + t * dx

    if px < x_int - _BOUNDARY_EPS:
        return 1
    if abs(px - x_int) < _BOUNDARY_EPS:
        return -1
    return 0


@njit(cache=True)
def _point_in_polygon_numba(px: float, py: float, edges: np.ndarray) -> bool:
    """Single point PIP. Boundary -> inside."""
    crossings = 0
    for i in range(len(edges)):
        x0 = edges[i, 0]
        y0 = edges[i, 1]
        dx = edges[i, 2]
        dy = edges[i, 3]
        r = _ray_crosses_edge_numba(px, py, x0, y0, dx, dy)
        if r == -1:
            return True
        crossings += r
    return (crossings % 2) == 1


@njit(cache=True, parallel=False)
def _within_numba_impl(
    xs: np.ndarray,
    ys: np.ndarray,
    in_bbox: np.ndarray,
    edges: np.ndarray,
    out: np.ndarray,
) -> None:
    """Fill out[i] = point (xs[i], ys[i]) in polygon. in_bbox already computed."""
    n = len(xs)
    for i in range(n):
        if not in_bbox[i]:
            out[i] = False
        else:
            out[i] = _point_in_polygon_numba(xs[i], ys[i], edges)


def within_numba(points_xy: np.ndarray, poly: Polygon) -> np.ndarray:
    """
    Point-in-polygon using numba JIT (high throughput).

    Applies bbox pruning first, then ray casting for candidates.

    Args:
        points_xy: (N, 2) float64 array of points.
        poly: Polygon with precomputed edges and bbox.

    Returns:
        Boolean array of shape (N,) - True if point is inside (or on boundary).
    """
    if njit is None:
        raise RuntimeError("numba is required for numba backend. Install with: pip install numba")

    points_xy = np.asarray(points_xy, dtype=np.float64)
    if points_xy.ndim != 2 or points_xy.shape[1] != 2:
        raise ValueError("points_xy must be 2D array of shape (N, 2)")

    minx, miny, maxx, maxy = poly.bbox
    in_bbox = (
        (points_xy[:, 0] >= minx)
        & (points_xy[:, 0] <= maxx)
        & (points_xy[:, 1] >= miny)
        & (points_xy[:, 1] <= maxy)
    )

    out = np.empty(len(points_xy), dtype=np.bool_)
    _within_numba_impl(
        points_xy[:, 0],
        points_xy[:, 1],
        in_bbox,
        poly.edges,
        out,
    )
    return out
