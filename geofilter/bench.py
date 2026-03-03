"""Benchmark CLI for point-in-polygon."""

from __future__ import annotations

import argparse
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


def main() -> None:
    parser = argparse.ArgumentParser(description="geofilter benchmark")
    parser.add_argument("--n", type=int, default=1_000_000, help="Number of points")
    parser.add_argument("--verts", type=int, default=64, help="Polygon vertex count")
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

    result = run_bench(args.n, args.verts, args.backend, args.seed)
    print(f"backend:    {result['backend']}")
    print(f"n points:   {result['n_points']:,}")
    print(f"verts:      {result['n_verts']}")
    print(f"elapsed:    {result['elapsed']:.4f} s")
    print(f"points/sec: {result['points_per_sec']:,.0f}")
    print(f"n inside:   {result['n_inside']:,}")


if __name__ == "__main__":
    main()
