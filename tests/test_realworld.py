"""Tests for real-world dataset and correctness."""

from __future__ import annotations

import numpy as np
import pytest

from geofilter.backends import NUMBA_AVAILABLE, within_numba, within_python


def _get_dataset():
    """Load dataset; skip if not found."""
    from geofilter.dataset import dataset_path, load_points_csv, load_polygon_geojson

    data_dir = dataset_path()
    points_path = data_dir / "sf_points.csv"
    poly_path = data_dir / "sf_polygon.geojson"

    if not points_path.exists() or not poly_path.exists():
        pytest.skip("Dataset not found. Run: python scripts/generate_dataset.py")

    points = load_points_csv(points_path)
    poly = load_polygon_geojson(poly_path)
    return points, poly


def test_realworld_numba_vs_python() -> None:
    """Numba and python backends agree on 10k subset of real-world data."""
    if not NUMBA_AVAILABLE:
        pytest.skip("numba not installed")

    points, poly = _get_dataset()
    subset = points[:10_000]

    mask_py = within_python(subset, poly)
    mask_nb = within_numba(subset, poly)
    np.testing.assert_array_equal(mask_py, mask_nb)


def test_realworld_dataset_loads() -> None:
    """Dataset loads and has expected shape."""
    points, poly = _get_dataset()
    assert points.ndim == 2
    assert points.shape[1] == 2
    assert points.dtype == np.float64
    assert len(poly.xy) >= 3
    assert poly.bbox[0] <= poly.bbox[2]
    assert poly.bbox[1] <= poly.bbox[3]
