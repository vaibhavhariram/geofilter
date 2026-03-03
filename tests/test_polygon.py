"""Tests for Polygon class."""

import numpy as np
import pytest

from geofilter import Polygon


def test_from_xy_basic() -> None:
    """Create polygon from closed ring."""
    xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=np.float64)
    poly = Polygon.from_xy(xy)
    assert poly.bbox == (0.0, 0.0, 1.0, 1.0)
    assert poly.edges.shape[0] == 4


def test_from_xy_closes_ring() -> None:
    """Open ring is closed internally."""
    xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)  # not closed
    poly = Polygon.from_xy(xy)
    assert poly.bbox == (0.0, 0.0, 1.0, 1.0)
    assert poly.edges.shape[0] == 4  # 4 edges after closing


def test_from_xy_invalid_shape() -> None:
    """Reject invalid shapes."""
    with pytest.raises(ValueError, match="xy must be 2D array"):
        Polygon.from_xy(np.array([1, 2, 3]))  # 1D

    with pytest.raises(ValueError, match="xy must be 2D array"):
        Polygon.from_xy(np.array([[1, 2, 3], [4, 5, 6]]))  # wrong cols

    with pytest.raises(ValueError, match="at least 3 vertices"):
        Polygon.from_xy(np.array([[0, 0], [1, 0]], dtype=np.float64))


def test_bbox_correctness() -> None:
    """Bbox matches vertex extents."""
    xy = np.array([[10, 20], [30, 5], [25, 40]], dtype=np.float64)
    poly = Polygon.from_xy(xy)
    assert poly.bbox == (10.0, 5.0, 30.0, 40.0)


def test_edges_format() -> None:
    """Edges have (x0, y0, dx, dy) format."""
    xy = np.array([[0, 0], [2, 0], [2, 3], [0, 3]], dtype=np.float64)
    poly = Polygon.from_xy(xy)
    edges = poly.edges
    assert edges.shape == (4, 4)
    # First edge: (0,0) -> (2,0)
    np.testing.assert_array_almost_equal(edges[0], [0, 0, 2, 0])
