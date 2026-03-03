# Benchmarks

## Synthetic

```bash
python -m geofilter.bench --n 10000000 --verts 64 --backend numba
python -m geofilter.bench --n 200000 --verts 64 --backend numba --check
```

## Real-world

```bash
python scripts/generate_dataset.py  # once
python -m geofilter.bench --realworld --backend numba
python -m geofilter.bench --realworld --backend numba --compare-shapely  # if Shapely installed
```

## Reproducibility

Results depend on CPU, OS, Python, NumPy, and Numba versions. The bench warms up numba before timing.
