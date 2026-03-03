"""Polygon representation with precomputed edges and bbox for fast point-in-polygon."""

from __future__ import annotations

import numpy as np


class Polygon:
    """
    Polygon for point-in-polygon queries.

    Vertices are stored as (M, 2) float64. The ring is closed internally
    if the first and last vertices differ. Precomputes edges and bbox.
    """

    __slots__ = ("_xy", "_edges", "_bbox", "_closed")

    def __init__(
        self,
        xy: np.ndarray,
        edges: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> None:
        self._xy = xy
        self._edges = edges
        self._bbox = bbox
        self._closed = True

    @classmethod
    def from_xy(cls, xy: np.ndarray) -> Polygon:
        """
        Create a Polygon from vertex array.

        Args:
            xy: Array of shape (M, 2) with dtype float64. Each row is (x, y).
                Ring may be open; it will be closed internally if first != last.

        Returns:
            Polygon instance with precomputed edges and bbox.

        Raises:
            ValueError: If xy has invalid shape or dtype.
        """
        xy = np.asarray(xy, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError("xy must be 2D array of shape (M, 2)")
        if xy.shape[0] < 3:
            raise ValueError("Polygon must have at least 3 vertices")

        # Close ring if not closed (first != last within tolerance)
        tol = 1e-12
        if np.linalg.norm(xy[0] - xy[-1]) > tol:
            xy = np.vstack([xy, xy[0:1]])

        # Precompute edges: for each edge i->i+1, store (x0, y0, dx, dy)
        n = len(xy)
        edges = np.empty((n - 1, 4), dtype=np.float64)
        for i in range(n - 1):
            x0, y0 = xy[i, 0], xy[i, 1]
            x1, y1 = xy[i + 1, 0], xy[i + 1, 1]
            edges[i, 0] = x0
            edges[i, 1] = y0
            edges[i, 2] = x1 - x0
            edges[i, 3] = y1 - y0

        minx = float(np.min(xy[:, 0]))
        miny = float(np.min(xy[:, 1]))
        maxx = float(np.max(xy[:, 0]))
        maxy = float(np.max(xy[:, 1]))
        bbox = (minx, miny, maxx, maxy)

        return cls(xy, edges, bbox)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """Bounding box (minx, miny, maxx, maxy)."""
        return self._bbox

    @property
    def xy(self) -> np.ndarray:
        """Vertex array (M, 2) float64."""
        return self._xy

    @property
    def edges(self) -> np.ndarray:
        """
        Edge array (M-1, 4) float64: each row is (x0, y0, dx, dy)
        for edge from (x0,y0) to (x0+dx, y0+dy).
        """
        return self._edges
