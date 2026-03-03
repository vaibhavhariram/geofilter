# Contributing

## Development setup

```bash
git clone https://github.com/geofilter/geofilter.git
cd geofilter
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"
```

## Running tests

```bash
pytest tests/ -v
```

## Code style

- **Ruff:** `ruff check .` and `ruff format .`
- **Mypy:** `mypy geofilter`

## Pull requests

1. Fork the repo and create a feature branch.
2. Ensure tests pass and lint/typecheck succeed.
3. Open a PR with a clear description.
