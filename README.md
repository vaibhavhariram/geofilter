# geofilter

**High-throughput point-in-polygon filtering for numpy arrays**

A production-grade Python library for spatial filtering: point-in-polygon over large point sets (millions of points). Uses ray casting (even-odd rule) with vectorized bbox pruning and optional numba acceleration.

**Resume-defensible claim:** geofilter achieves **≥1M points/sec** on typical hardware. Reproduce with `python -m geofilter.bench --n 1000000 --backend numba` or see [BENCHMARKS.md](BENCHMARKS.md).

## Quickstart

```bash
pip install geofilter
```

```python
import numpy as np
from geofilter import Polygon, within

xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
poly = Polygon.from_xy(xy)
points = np.array([[0.5, 0.5], [2, 2]], dtype=np.float64)
mask = within(points, poly, backend="auto")
```

## API

- `Polygon.from_xy(xy: np.ndarray) -> Polygon` — Create polygon from (M, 2) vertices.
- `within(points_xy, poly, backend="auto")` — Boolean mask. `backend`: `auto` | `numba` | `python`.

## Real-world demo

```bash
# Generate dataset (run once)
python scripts/generate_dataset.py

# Run demo
python examples/realworld_demo.py

# Benchmark on real-world data
python -m geofilter.bench --realworld --backend numba

# Optional: compare with Shapely (if installed)
python -m geofilter.bench --realworld --backend numba --compare-shapely
```

## Comparison

Shapely is an **optional** extra: `pip install geofilter[compare]`. Use `--compare-shapely` to benchmark. Results depend on environment (CPU, Python, library versions). See [BENCHMARKS.md](BENCHMARKS.md).

## Benchmarks

| Points | Verts | Backend | Time (s) | Points/sec |
|--------|-------|---------|----------|------------|
| 10,000,000 | 64 | numba | 0.5858 | 17.1M |

## Development

```bash
pip install -e ".[dev]"
pytest tests/ -v
ruff check .
mypy geofilter
```

## License

MIT

## Git workflow

```bash
git checkout -b feature/your-feature
git add .
git commit -m "feat: your change description"
git push -u origin feature/your-feature

# After PR: merge on GitHub or locally
git checkout main
git pull origin main
git merge feature/your-feature
git push origin main

# Tag release
git tag v0.1.1
git push origin v0.1.1

git pull origin main
```
