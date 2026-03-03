"""Optional Shapely comparison for benchmarking. Requires geofilter[compare]."""

from __future__ import annotations

import time

import numpy as np

from geofilter.polygon import Polygon

_SHAPELY: bool | None = None


def _get_shapely() -> bool:
    """Return True if Shapely is available."""
    global _SHAPELY
    if _SHAPELY is None:
        try:
            from shapely.geometry import Point  # noqa: F401

            _SHAPELY = True
        except ImportError:
            _SHAPELY = False
    return bool(_SHAPELY)


def run_shapely_bench(
    points: np.ndarray,
    poly: Polygon,
    subset_n: int = 200_000,
) -> dict | None:
    """
    Benchmark Shapely point-in-polygon on a subset.
    Returns dict with backend, n, elapsed, points_per_sec or None if Shapely unavailable.
    """
    if not _get_shapely():
        return None

    from shapely.geometry import Point
    from shapely.geometry import Polygon as ShapelyPolygon

    xy = poly.xy
    shell = [(float(xy[i, 0]), float(xy[i, 1])) for i in range(len(xy))]
    spoly = ShapelyPolygon(shell)

    n = min(subset_n, len(points))
    pts = points[:n]

    # Shapely 2.x: use contains with vectorized preparation
    # Loop over points (Shapely has no native vectorized PIP for arbitrary polygons)
    t0 = time.perf_counter()
    mask = np.zeros(n, dtype=bool)
    for i in range(n):
        p = Point(pts[i, 0], pts[i, 1])
        mask[i] = spoly.contains(p)
    t1 = time.perf_counter()
    elapsed = t1 - t0
    pts_per_sec = n / elapsed if elapsed > 0 else 0

    return {
        "backend": "shapely (loop)",
        "n_points": n,
        "elapsed": elapsed,
        "points_per_sec": pts_per_sec,
        "n_inside": int(np.sum(mask)),
    }
