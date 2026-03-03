"""Pure Python point-in-polygon backend (reference correctness)."""

from __future__ import annotations

import numpy as np

from geofilter.polygon import Polygon

# Epsilon for boundary detection: points within this distance of an edge are "on boundary" -> inside
_BOUNDARY_EPS = 1e-10


def _ray_crosses_edge(px: float, py: float, x0: float, y0: float, dx: float, dy: float) -> int:
    """
    Ray from (px, py) going right (+x): does it cross this edge?
    Edge: (x0, y0) -> (x0+dx, y0+dy).

    Returns:
        1 if ray crosses edge (odd crossing count)
        0 if no crossing
        -1 if point is on edge (boundary) - caller treats as inside
    """
    x1 = x0 + dx
    y1 = y0 + dy

    # Edge must straddle y=py
    ymin = min(y0, y1)
    ymax = max(y0, y1)
    if py < ymin - _BOUNDARY_EPS or py > ymax + _BOUNDARY_EPS:
        return 0
    if abs(py - ymin) < _BOUNDARY_EPS or abs(py - ymax) < _BOUNDARY_EPS:
        # On horizontal edge or at vertex
        xmin = min(x0, x1)
        xmax = max(x0, x1)
        if xmin - _BOUNDARY_EPS <= px <= xmax + _BOUNDARY_EPS:
            return -1  # on boundary
        return 0

    # Compute x intersection of horizontal ray at y=py with edge
    if abs(dy) < 1e-15:
        return 0
    t = (py - y0) / dy
    x_int = x0 + t * dx

    if px < x_int - _BOUNDARY_EPS:
        return 1
    if abs(px - x_int) < _BOUNDARY_EPS:
        return -1  # on boundary
    return 0


def _point_in_polygon_single(px: float, py: float, edges: np.ndarray) -> bool:
    """Single point PIP using ray casting. Boundary -> inside."""
    crossings = 0
    for i in range(len(edges)):
        x0, y0, dx, dy = edges[i, 0], edges[i, 1], edges[i, 2], edges[i, 3]
        r = _ray_crosses_edge(px, py, x0, y0, dx, dy)
        if r == -1:
            return True  # on boundary -> inside
        crossings += r
    return (crossings % 2) == 1


def within_python(points_xy: np.ndarray, poly: Polygon) -> np.ndarray:
    """
    Point-in-polygon using pure Python (reference implementation).

    Applies bbox pruning first, then ray casting only for candidates.

    Args:
        points_xy: (N, 2) float64 array of points.
        poly: Polygon with precomputed edges and bbox.

    Returns:
        Boolean array of shape (N,) - True if point is inside (or on boundary).
    """
    points_xy = np.asarray(points_xy, dtype=np.float64)
    if points_xy.ndim != 2 or points_xy.shape[1] != 2:
        raise ValueError("points_xy must be 2D array of shape (N, 2)")

    minx, miny, maxx, maxy = poly.bbox
    n = len(points_xy)
    result = np.zeros(n, dtype=bool)

    # Bbox prune: only candidates within bbox can be inside
    in_bbox = (
        (points_xy[:, 0] >= minx)
        & (points_xy[:, 0] <= maxx)
        & (points_xy[:, 1] >= miny)
        & (points_xy[:, 1] <= maxy)
    )

    edges = poly.edges
    for i in range(n):
        if not in_bbox[i]:
            result[i] = False
            continue
        result[i] = _point_in_polygon_single(
            float(points_xy[i, 0]), float(points_xy[i, 1]), edges
        )

    return result
