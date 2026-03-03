# Benchmarks

## Reproducible commands

```bash
# Full benchmark (10M points, 64-vertex polygon)
python -m geofilter.bench --n 10000000 --verts 64 --backend numba

# Correctness check (compare numba vs python on 200k points)
python -m geofilter.bench --n 200000 --verts 64 --backend numba --check
```

## Interpreting results

- **points/sec:** Throughput (higher is better). Total points processed divided by elapsed wall time.
- **n inside:** Number of points classified as inside the polygon (for sanity checks).

## Numba warmup

The first call to numba-compiled code triggers JIT compilation. The bench CLI runs a warmup pass:

1. Run `within()` on 1,000 points (not timed)
2. Then run the benchmarked call on the full point set

This ensures reported times reflect steady-state performance, not compilation overhead.

## Comparing backends

```bash
# Numba
python -m geofilter.bench --n 1000000 --verts 64 --backend numba

# Python (reference)
python -m geofilter.bench --n 10000000 --verts 64 --backend python
```

Use `--check` to verify numba and python backends produce identical results before trusting performance numbers.
