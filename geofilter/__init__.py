"""High-throughput point-in-polygon filtering for numpy arrays."""

from geofilter.api import within
from geofilter.polygon import Polygon

__all__ = ["Polygon", "within"]
__version__ = "0.1.1"
