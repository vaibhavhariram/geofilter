#!/usr/bin/env python3
"""Real-world demo: load examples/data, run geofilter.within, print stats and correctness proof."""

from __future__ import annotations

import sys
import time

# Add repo root for imports when run as script
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np

from geofilter import within
from geofilter.backends import NUMBA_AVAILABLE, within_numba, within_python
from geofilter.dataset import dataset_path, load_points_csv, load_polygon_geojson


def main() -> None:
    data_dir = dataset_path()
    points_path = data_dir / "sf_points.csv"
    poly_path = data_dir / "sf_polygon.geojson"

    if not points_path.exists() or not poly_path.exists():
        print("Dataset not found. Run: python scripts/generate_dataset.py")
        sys.exit(1)

    points = load_points_csv(points_path)
    poly = load_polygon_geojson(poly_path)

    n_points = len(points)
    n_verts = len(poly.xy)

    print("Environment:")
    print(f"  Python: {sys.version.split()[0]}")
    print(f"  NumPy:  {np.__version__}")
    try:
        import numba

        print(f"  Numba:  {numba.__version__}")
    except ImportError:
        print("  Numba:  not installed")

    print("\nDataset:")
    print(f"  N points: {n_points:,}")
    print(f"  N verts:  {n_verts}")

    # Correctness: python vs numba on first 50k
    subset_n = min(50_000, n_points)
    subset = points[:subset_n]
    if NUMBA_AVAILABLE:
        mask_py = within_python(subset, poly)
        mask_nb = within_numba(subset, poly)
        if np.array_equal(mask_py, mask_nb):
            print(f"\nCorrectness: numba == python on {subset_n:,} points ✓")
        else:
            diff = int(np.sum(mask_py != mask_nb))
            print(f"\nCorrectness FAILED: {diff} mismatches")
            sys.exit(1)
    else:
        print("\nCorrectness: skipped (numba not installed)")

    # Benchmark numba
    if NUMBA_AVAILABLE:
        _ = within(points[:1000], poly, backend="numba")
        t0 = time.perf_counter()
        mask = within(points, poly, backend="numba")
        t1 = time.perf_counter()
        elapsed = t1 - t0
        pts_per_sec = n_points / elapsed if elapsed > 0 else 0
        n_inside = int(np.sum(mask))

        print("\nBenchmark (numba):")
        print(f"  elapsed:    {elapsed:.4f} s")
        print(f"  points/sec: {pts_per_sec:,.0f}")
        print(f"  n inside:   {n_inside:,}")
    else:
        print("\nBenchmark: skipped (numba not installed)")


if __name__ == "__main__":
    main()
