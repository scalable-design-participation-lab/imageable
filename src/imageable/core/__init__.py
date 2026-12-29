"""
imageable: Computer Vision Library for Urban Building Analysis.

Extract 43+ building properties from street view images and footprints.
"""

# Core API - explicit input functions
# Data classes
from imageable._extraction.building import BuildingProperties

# Version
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
