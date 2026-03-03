"""Load real-world dataset (CSV points, GeoJSON polygon). No external deps beyond stdlib."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from geofilter.polygon import Polygon


def _repo_root() -> Path:
    """Resolve repo root (parent of geofilter package)."""
    return Path(__file__).resolve().parent.parent


def dataset_path(subpath: str = "") -> Path:
    """Path to examples/data or a file within it."""
    root = _repo_root()
    return root / "examples" / "data" / subpath if subpath else root / "examples" / "data"


def load_points_csv(path: str | Path) -> np.ndarray:
    """
    Load points from CSV with columns lon,lat. Returns (N, 2) float64.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Points CSV not found: {path}")

    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append((float(row["lon"]), float(row["lat"])))

    return np.array(rows, dtype=np.float64)


def load_polygon_geojson(path: str | Path) -> Polygon:
    """
    Load polygon from GeoJSON. Expects Feature with Polygon geometry.
    Uses first ring of first polygon. Stdlib json only.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Polygon GeoJSON not found: {path}")

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    geom = data.get("geometry") or data
    if geom.get("type") != "Polygon":
        raise ValueError(f"Expected Polygon geometry, got {geom.get('type')}")

    coords = geom["coordinates"][0]
    xy = np.array(coords, dtype=np.float64)
    if xy.shape[0] < 3:
        raise ValueError("Polygon must have at least 3 vertices")

    return Polygon.from_xy(xy)
