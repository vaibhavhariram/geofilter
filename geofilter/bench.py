"""Benchmark CLI for point-in-polygon."""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from geofilter import Polygon, within
from geofilter.backends import NUMBA_AVAILABLE, within_numba, within_python


def regular_ngon(n: int, cx: float = 0.0, cy: float = 0.0, r: float = 1.0) -> np.ndarray:
    """Generate regular n-gon vertices centered at (cx, cy) with radius r."""
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False, dtype=np.float64)
    x = cx + r * np.cos(angles)
    y = cy + r * np.sin(angles)
    return np.column_stack([x, y])


def run_bench(
    n_points: int,
    n_verts: int,
    backend: str,
    seed: int = 42,
) -> dict:
    """Run benchmark and return stats."""
    rng = np.random.default_rng(seed)

    # Synthetic polygon (regular n-gon)
    xy = regular_ngon(n_verts)
    poly = Polygon.from_xy(xy)

    # Synthetic points uniform in [-1, 1] x [-1, 1]
    points = rng.uniform(-1, 1, size=(n_points, 2)).astype(np.float64)

    # Warm up numba
    if backend == "numba" and NUMBA_AVAILABLE:
        _ = within(points[:1000], poly, backend="numba")

    # Time
    t0 = time.perf_counter()
    mask = within(points, poly, backend=backend)
    t1 = time.perf_counter()
    elapsed = t1 - t0
    pts_per_sec = n_points / elapsed if elapsed > 0 else 0

    return {
        "backend": backend,
        "n_points": n_points,
        "n_verts": n_verts,
        "elapsed": elapsed,
        "points_per_sec": pts_per_sec,
        "n_inside": int(np.sum(mask)),
    }


def run_realworld_bench(
    dataset_dir: str,
    backend: str,
    subset: int | None = None,
) -> dict:
    """Run benchmark on real-world dataset."""
    from pathlib import Path

    from geofilter.dataset import dataset_path, load_points_csv, load_polygon_geojson

    if dataset_dir == "examples/data":
        data_path = dataset_path()
    else:
        data_path = Path(dataset_dir)

    points_path = data_path / "sf_points.csv"
    poly_path = data_path / "sf_polygon.geojson"

    if not points_path.exists():
        raise FileNotFoundError(f"Points not found: {points_path}")
    if not poly_path.exists():
        raise FileNotFoundError(f"Polygon not found: {poly_path}")

    points = load_points_csv(points_path)
    poly = load_polygon_geojson(poly_path)

    if subset is not None:
        points = points[:subset]

    n_points = len(points)
    n_verts = len(poly.xy)

    if backend == "numba" and NUMBA_AVAILABLE:
        _ = within(points[:1000], poly, backend="numba")

    t0 = time.perf_counter()
    mask = within(points, poly, backend=backend)
    t1 = time.perf_counter()
    elapsed = t1 - t0
    pts_per_sec = n_points / elapsed if elapsed > 0 else 0

    return {
        "backend": backend,
        "n_points": n_points,
        "n_verts": n_verts,
        "elapsed": elapsed,
        "points_per_sec": pts_per_sec,
        "n_inside": int(np.sum(mask)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="geofilter benchmark")
    parser.add_argument("--n", type=int, default=1_000_000, help="Number of points (synthetic)")
    parser.add_argument("--verts", type=int, default=64, help="Polygon vertex count (synthetic)")
    parser.add_argument(
        "--backend",
        choices=["numba", "python", "auto"],
        default="numba",
        help="Backend to use",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Correctness check: compare numba vs python on 100k points",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--realworld",
        action="store_true",
        help="Use real-world dataset (examples/data) instead of synthetic",
    )
    parser.add_argument(
        "--dataset",
        default="examples/data",
        help="Path to dataset dir (default: examples/data)",
    )
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Use first N points only (realworld mode)",
    )
    parser.add_argument(
        "--compare-shapely",
        action="store_true",
        help="Also benchmark Shapely (if installed) and print comparison",
    )
    args = parser.parse_args()

    if args.check:
        n_check = 100_000
        rng = np.random.default_rng(args.seed)
        xy = regular_ngon(args.verts)
        poly = Polygon.from_xy(xy)
        points = rng.uniform(-1, 1, size=(n_check, 2)).astype(np.float64)

        if not NUMBA_AVAILABLE:
            print("numba not available, skipping correctness check")
            return

        mask_py = within_python(points, poly)
        mask_nb = within_numba(points, poly)

        if np.array_equal(mask_py, mask_nb):
            print(f"Correctness check PASSED: numba == python for n={n_check}")
        else:
            diff = np.sum(mask_py != mask_nb)
            raise AssertionError(
                f"Correctness check FAILED: {diff} mismatches between numba and python"
            )
        return

    results = []

    if args.realworld:
        try:
            result = run_realworld_bench(args.dataset, args.backend, args.subset)
            results.append(result)
        except FileNotFoundError as e:
            print(f"Error: {e}", file=sys.stderr)
            print("Run: python scripts/generate_dataset.py", file=sys.stderr)
            sys.exit(1)
    else:
        result = run_bench(args.n, args.verts, args.backend, args.seed)
        results.append(result)

    if args.compare_shapely:
        run_shapely_bench = None
        try:
            from geofilter.compare import run_shapely_bench as _run_shapely

            run_shapely_bench = _run_shapely
        except ImportError:
            pass

        if run_shapely_bench is not None:
            if args.realworld:
                from geofilter.dataset import dataset_path, load_points_csv, load_polygon_geojson

                data_path = dataset_path()
                points = load_points_csv(data_path / "sf_points.csv")
                poly = load_polygon_geojson(data_path / "sf_polygon.geojson")
                if args.subset:
                    points = points[: args.subset]
            else:
                rng = np.random.default_rng(args.seed)
                xy = regular_ngon(args.verts)
                poly = Polygon.from_xy(xy)
                points = rng.uniform(-1, 1, size=(min(args.n, 200_000), 2)).astype(np.float64)

            shapely_result = run_shapely_bench(points, poly, subset_n=200_000)
            if shapely_result:
                results.append(shapely_result)
            else:
                print("Shapely not installed; pip install geofilter[compare]")
        else:
            print("Shapely not installed; pip install geofilter[compare]")

    # Print results
    print("\nEnvironment:")
    print(f"  Python: {sys.version.split()[0]}")
    print(f"  NumPy:  {np.__version__}")
    try:
        import numba

        print(f"  Numba:  {numba.__version__}")
    except ImportError:
        print("  Numba:  not installed")

    print("\nbackend      | n         | elapsed   | pts/sec")
    print("-" * 55)
    for r in results:
        n = r["n_points"]
        elapsed = r["elapsed"]
        pts = r["points_per_sec"]
        backend = r["backend"]
        print(f"{backend:12} | {n:>9,} | {elapsed:>8.4f}s | {pts:>,.0f}")

    if len(results) == 1:
        r = results[0]
        print(f"\nn inside: {r['n_inside']:,}")


if __name__ == "__main__":
    main()
