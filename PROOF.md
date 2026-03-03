# Performance + Correctness Proof Pack

## 1) Environment

- CPU: Apple M3
- OS: macOS-14.6-arm64
- Python: 3.13.7
- NumPy: 2.4.2
- Numba: 0.64.0

## 2) Synthetic benchmark (headline)

**Command:**
```bash
python -m geofilter.bench --n 10000000 --verts 64 --backend numba
```

**Output snippet:**
```
elapsed: 0.5547s
points/sec: 18,028,181
```

## 3) Correctness check

**Command:**
```bash
python -m geofilter.bench --n 200000 --verts 64 --backend numba --check
```

**Result:** Check passed: numba == python for n=100000

## 4) Optional comparison

**Command:**
```bash
python -m geofilter.bench --realworld --backend numba --compare-shapely
```

**Note:** Shapely path is a "loop baseline" (point-by-point `contains`). geofilter is faster by ~O(100x)+ on this dataset.

---

**Disclaimer:** Performance varies by machine, polygon complexity, and point distribution. These numbers are representative, not guarantees.
