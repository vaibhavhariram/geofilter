# geofilter

**High-throughput point-in-polygon filtering for numpy arrays**

[![CI](https://github.com/vaibhavhariram/geofilter/actions/workflows/ci.yml/badge.svg)](https://github.com/vaibhavhariram/geofilter/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/geofilter.svg)](https://pypi.org/project/geofilter/)

A production-grade Python library for spatial filtering: point-in-polygon over large point sets (millions of points). Uses ray casting (even-odd rule) with vectorized bbox pruning and optional numba acceleration.

## Quickstart

```bash
pip install geofilter
```

```python
import numpy as np
from geofilter import Polygon, within

# Define polygon vertices (M, 2) float64
xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
poly = Polygon.from_xy(xy)

# Points to test (N, 2) float64
points = np.array([[0.5, 0.5], [2, 2], [0, 0.5]], dtype=np.float64)

mask = within(points, poly)
# array([ True, False,  True])  # inside, outside, boundary (inside)
```

## API

- `Polygon.from_xy(xy: np.ndarray) -> Polygon` — Create polygon from (M, 2) vertices. Ring is closed internally if not closed.
- `poly.bbox` — `(minx, miny, maxx, maxy)` tuple
- `within(points_xy: np.ndarray, poly: Polygon, backend: str = "auto") -> np.ndarray[bool]` — Boolean mask of points inside polygon

```python
mask = within(points, poly, backend="auto")  # auto | numba | python
```

## Benchmarks

| Points | Verts | Backend | Time (s) | Points/sec |
|--------|-------|---------|----------|------------|
| 10,000,000 | 64 | numba | 0.5858 | 17.1M |

**Environment notes:**

- CPU: (fill in)
- OS: (fill in)
- Python: (fill in)
- NumPy: (fill in)
- Numba: (fill in)

**Methodology:** Bench runs a warmup pass (1k points) before timing to trigger numba JIT compilation. Single-threaded. Synthetic polygon (regular n-gon) + uniform points in [-1,1]×[-1,1]. See [BENCHMARKS.md](BENCHMARKS.md) for details.

## Boundary behavior

Points exactly on the polygon boundary are treated as **inside**. A small epsilon is used for robust boundary detection. This is deterministic and documented for reproducibility.

## Backends

- **numba** (default when available): JIT-compiled, high throughput
- **python**: Pure Python reference implementation for correctness
- **auto**: Prefers numba, falls back to python

## Development

```bash
# Install with dev deps
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Lint
ruff check .

# Type check
mypy geofilter
```

## License

MIT

## Git workflow

```bash
# Create feature branch
git checkout -b feature/your-feature

# Stage and commit
git add .
git commit -m "feat: your change description"

# Push branch
git push -u origin feature/your-feature

# After PR review: merge (e.g. on GitHub)
# Or locally:
git checkout main
git pull origin main
git merge feature/your-feature
git push origin main

# Tag a release (triggers PyPI publish)
git tag v0.1.1
git push origin v0.1.1

# Update local
git pull origin main
```
