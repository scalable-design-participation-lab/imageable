"""High-level dataset extraction API."""

from typing import Any

import geopandas as gpd
from shapely.geometry import Polygon

from imageable._extraction.building import BuildingProperties
from imageable._extraction.extract import extract_building_properties
from imageable.core.building_data import get_building_data_from_gdf


def get_dataset(
    key: str,
    building_footprint: Polygon,
    *,
    neighbor_radius: float = 100.0,
    crs: int = 4326,
    image: Any = None,
    verbose: bool = False,
) -> BuildingProperties:
    """
    Extract comprehensive building dataset from footprint and image.

    Parameters
    ----------
    key
        Google Street View API key.
    building_footprint
        Building footprint geometry.
    neighbor_radius
        Radius for neighbor analysis (meters).
    crs
        Coordinate reference system.
    image
        Pre-fetched street view image. If None, the image is downloaded, and the height and the materials are computed
        from it.
    verbose
        Print progress information.

    Returns
    -------
        Dataclass containing all 43+ extracted properties.

    Examples
    --------
    >>> from imageable import get_dataset
    >>> from shapely.geometry import Polygon
    >>>
    >>> footprint = Polygon([(-71.0533, 42.36589), (-71.05299, 42.36584), (-71.05302, 42.36567), (-71.05332, 42.36571)])
    >>> props = get_dataset(api_key, footprint)
    >>> print(f"Height: {props.building_height}m")
    """
    if image is None:
        gdf = gpd.GeoDataFrame(geometry=[building_footprint], crs=crs)
        results = get_building_data_from_gdf(
            gdf, key, neighbor_radius=neighbor_radius, output_format="dict", verbose=verbose
        )
        assert isinstance(results, list)
        return BuildingProperties.from_dict(results[0])

    # Use existing extract function
    return extract_building_properties(
        building_id="building_0",
        footprint=building_footprint,
        all_buildings=[],  # Single building mode
        neighbor_radius=neighbor_radius,
        crs=crs,
        street_view_image=image,
        verbose=verbose,
    )
