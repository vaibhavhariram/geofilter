"""Tests for within() point-in-polygon."""

import numpy as np
import pytest

from geofilter import Polygon, within
from geofilter.backends import NUMBA_AVAILABLE, within_numba, within_python


def _square_polygon() -> Polygon:
    xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    return Polygon.from_xy(xy)


def test_within_inside() -> None:
    """Point clearly inside polygon."""
    poly = _square_polygon()
    points = np.array([[0.5, 0.5]], dtype=np.float64)
    mask = within(points, poly, backend="python")
    assert mask.shape == (1,)
    assert bool(mask[0]) is True


def test_within_outside() -> None:
    """Point clearly outside polygon."""
    poly = _square_polygon()
    points = np.array([[2, 2]], dtype=np.float64)
    mask = within(points, poly, backend="python")
    assert bool(mask[0]) is False


def test_within_boundary() -> None:
    """Points on boundary are treated as inside."""
    poly = _square_polygon()
    # On edge
    points = np.array(
        [
            [0.5, 0],   # bottom edge
            [1, 0.5],   # right edge
            [0.5, 1],   # top edge
            [0, 0.5],   # left edge
            [0, 0],     # corner
        ],
        dtype=np.float64,
    )
    mask = within(points, poly, backend="python")
    assert np.all(mask), "boundary points should be inside"


def test_within_bbox_prune() -> None:
    """Points outside bbox are False without full PIP."""
    poly = _square_polygon()
    points = np.array([[-10, -10], [0.5, 0.5], [100, 100]], dtype=np.float64)
    mask = within(points, poly, backend="python")
    assert bool(mask[0]) is False
    assert bool(mask[1]) is True
    assert bool(mask[2]) is False


def test_within_batch() -> None:
    """Multiple points at once."""
    poly = _square_polygon()
    points = np.array(
        [[0.5, 0.5], [2, 2], [0, 0.5], [0.1, 0.9]],
        dtype=np.float64,
    )
    mask = within(points, poly, backend="python")
    expected = np.array([True, False, True, True])
    np.testing.assert_array_equal(mask, expected)


def test_python_vs_numba_equality() -> None:
    """Python and numba backends agree on random points."""
    if not NUMBA_AVAILABLE:
        pytest.skip("numba not installed")

    rng = np.random.default_rng(42)
    xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    poly = Polygon.from_xy(xy)
    points = rng.uniform(-0.5, 1.5, size=(10_000, 2)).astype(np.float64)

    mask_py = within_python(points, poly)
    mask_nb = within_numba(points, poly)
    np.testing.assert_array_equal(mask_py, mask_nb)


def test_within_invalid_input() -> None:
    """Reject invalid point arrays."""
    poly = _square_polygon()
    with pytest.raises(ValueError, match="points_xy must be 2D"):
        within(np.array([1, 2]), poly, backend="python")
    with pytest.raises(ValueError, match="points_xy must be 2D"):
        within(np.array([[1, 2, 3]]), poly, backend="python")


def test_within_backend_auto() -> None:
    """Auto backend runs without error."""
    poly = _square_polygon()
    points = np.array([[0.5, 0.5]], dtype=np.float64)
    mask = within(points, poly, backend="auto")
    assert bool(mask[0]) is True


def test_within_unknown_backend() -> None:
    """Unknown backend raises."""
    poly = _square_polygon()
    points = np.array([[0.5, 0.5]], dtype=np.float64)
    with pytest.raises(ValueError, match="Unknown backend"):
        within(points, poly, backend="invalid")
