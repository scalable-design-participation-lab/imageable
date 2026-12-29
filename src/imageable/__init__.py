"""
imageable: Computer Vision Library for Urban Building Analysis.

Extract 43+ building properties from street view images and footprints.
Designed for urban planners, architects, and climate resilience research.

Quick Start
-----------
>>> import geopandas as gpd
>>> import imageable
>>>
>>> gdf = gpd.read_file("buildings.geojson")
>>> buildings = imageable.get_building_data_from_gdf(gdf, api_key)
>>> print(buildings[["building_height", "material_percentages"]])

Modules
-------
core
    High-level functions
visualization
    Maps, charts and the clustering wheel
"""

from __future__ import annotations

# Data classes
from imageable._extraction.building import BuildingProperties

# Version - import first as it has no dependencies
from imageable._version import __version__
from imageable.core.building_data import (
    get_building_data_from_file,
    get_building_data_from_gdf,
    get_building_data_from_geojson,
)

# Single building / image utilities
from imageable.core.dataset import get_dataset
from imageable.core.framework import (
    get_framework_attributes_from_file,
    get_framework_attributes_from_gdf,
    get_framework_attributes_from_geojson,
)
from imageable.core.image import get_image, load_image

__all__ = [
    # Data classes
    "BuildingProperties",
    # Meta
    "__version__",
    # Main API (new)
    "get_building_data_from_file",
    "get_building_data_from_gdf",
    "get_building_data_from_geojson",
    # Single building
    "get_dataset",
    # Framework
    "get_framework_attributes_from_file",
    "get_framework_attributes_from_gdf",
    "get_framework_attributes_from_geojson",
    # Images
    "get_image",
    "load_image",
]
# Version tuple for programmatic access
__version_info__ = tuple(int(x) for x in __version__.split(".")[:3])

