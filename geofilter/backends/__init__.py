"""Point-in-polygon backends."""

from geofilter.backends.python_pip import within_python

try:
    from geofilter.backends.numba_pip import within_numba

    NUMBA_AVAILABLE = True
except ImportError:
    within_numba = None  # type: ignore[assignment]
    NUMBA_AVAILABLE = False

__all__ = ["within_python", "within_numba", "NUMBA_AVAILABLE"]
