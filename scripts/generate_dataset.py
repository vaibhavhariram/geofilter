#!/usr/bin/env python3
"""Generate examples/data: sf_points.csv and sf_polygon.geojson. Run once, commit outputs."""

from __future__ import annotations

import csv
import json
import os

import numpy as np

# SF Bay area approximate bounds (lon, lat)
SF_LON_MIN, SF_LON_MAX = -122.52, -122.35
SF_LAT_MIN, SF_LAT_MAX = 37.70, 37.82

# Simple polygon: SF rectangle (rough)
SF_POLYGON = [
    [-122.52, 37.70],
    [-122.35, 37.70],
    [-122.35, 37.82],
    [-122.52, 37.82],
]


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "..", "examples", "data")
    os.makedirs(data_dir, exist_ok=True)

    # Points: ~50k uniform in SF bay area
    rng = np.random.default_rng(42)
    n = 50_000
    lons = rng.uniform(SF_LON_MIN, SF_LON_MAX, n)
    lats = rng.uniform(SF_LAT_MIN, SF_LAT_MAX, n)

    csv_path = os.path.join(data_dir, "sf_points.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lon", "lat"])
        for lon, lat in zip(lons, lats, strict=True):
            w.writerow([f"{lon:.6f}", f"{lat:.6f}"])

    # GeoJSON polygon
    geo = {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [SF_POLYGON + [SF_POLYGON[0]]],
        },
        "properties": {},
    }

    geojson_path = os.path.join(data_dir, "sf_polygon.geojson")
    with open(geojson_path, "w") as f:
        json.dump(geo, f, indent=2)

    print(f"Wrote {csv_path} ({n} points)")
    print(f"Wrote {geojson_path}")


if __name__ == "__main__":
    main()
