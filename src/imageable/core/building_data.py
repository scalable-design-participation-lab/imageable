"""
Public API for building data extraction.

Provides explicit input-specific functions following the pattern:
    get_building_data_from_gdf()
    get_building_data_from_geojson()
    get_building_data_from_file()
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Polygon, shape

from imageable._extraction.extract import extract_building_properties
from imageable._features.materials.building_materials import (
    BuildingMaterialProperties,
    get_building_materials_segmentation,
)
from imageable._images.image import CameraParameters  # type: ignore[attr-defined]

if TYPE_CHECKING:
    from imageable._extraction.building import BuildingProperties

# Type aliases
OutputFormat = Literal["gdf", "geojson", "dict"]
HeightMode = Literal["svi", "cluster_then_predict", "cluster_then_predict_yolo","footprint_based"]
ProviderType = Literal["google_street_view"]
HeightAggregationHeuristic = Literal["Mean", "Median", "Min", "Max"]


# =============================================================================
# Public API Functions
# =============================================================================

def get_building_data_from_gdf(
    gdf: gpd.GeoDataFrame,
    image_key: str,
    *,
    provider: ProviderType = "google_street_view",
    id_column: str | None = None,
    neighbor_radius: float = 100.0,
    output_format: OutputFormat = "gdf",
    height_mode: HeightMode = "cluster_then_predict_yolo",
    verbose: bool = False,
    all_city_buildings_gdf: gpd.GeoDataFrame | None = None,
    pictures_directory: str | Path | None = None,
    images_dir: str | Path | None = None
) -> gpd.GeoDataFrame | dict[str, Any] | list[dict[str, Any]]:
    """
    Extract building properties from a GeoDataFrame.

    Parameters
    ----------
    gdf
        Building footprints, one Polygon per row in longitude and latitude (EPSG:4326).
    image_key
        Google Street View API key for image acquisition.
    provider
        Provider for street view imagery.
    id_column
        Column name for building IDs. Auto-generates if not provided.
    neighbor_radius
        Radius for neighbor analysis in meters.
    output_format
        Output format for results.
    height_mode
        Method for height estimation.
    verbose
        Print progress information.
    all_city_buildings_gdf
        GeoDataFrame containing all city buildings for improved neighbor analysis.
    pictures_directory
        Directory to save fetched images and metadata when using the API.
    images_dir
        Directory with one folder per building ID, each with its image.jpg and metadata.json. If provided,
        image_key is ignored.

    Returns
    -------
        Building properties in requested format.

    Examples
    --------
    >>> import geopandas as gpd
    >>> gdf = gpd.read_file("buildings.geojson")
    >>> result = get_building_data_from_gdf(gdf, api_key)
    >>> print(result.columns)
    """
    if not isinstance(gdf, gpd.GeoDataFrame):
        msg = f"Expected GeoDataFrame, got {type(gdf).__name__}"
        raise TypeError(msg)

    if gdf.empty:
        msg = "GeoDataFrame is empty"
        raise ValueError(msg)

    images_dir = Path(images_dir) if images_dir is not None else None

    return _extract_building_data_core(
        gdf=gdf,
        image_key=image_key,
        id_column=id_column,
        neighbor_radius=neighbor_radius,
        output_format=output_format,
        height_mode=height_mode,
        verbose=verbose,
        provider = provider,
        all_city_buildings_gdf=all_city_buildings_gdf,
        pictures_directory=pictures_directory,
        images_dir = images_dir
    )


def get_building_data_from_geojson(
    source: str | Path | dict[str, Any],
    image_key: str,
    *,
    id_column: str | None = None,
    neighbor_radius: float = 100.0,
    output_format: OutputFormat = "gdf",
    height_mode: HeightMode = "cluster_then_predict_yolo",
    provider: ProviderType = "google_street_view",
    verbose: bool = False,
    all_city_buildings_gdf: str | Path | dict[str, Any] | gpd.GeoDataFrame| None = None,
    pictures_directory: str | Path | None = None,
    images_dir: str | Path | None = None
) -> gpd.GeoDataFrame | dict[str, Any] | list[dict[str, Any]]:
    """
    Extract building properties from GeoJSON file or dict.

    Parameters
    ----------
    source
        Path to GeoJSON file or GeoJSON dict/FeatureCollection.
    image_key
        Google Street View API key for image acquisition.
    id_column
        Property name for building IDs. Auto-generates if not provided.
    neighbor_radius
        Radius for neighbor analysis in meters.
    output_format
        Output format for results.
    verbose
        Print progress information.

    Returns
    -------
        Building properties in requested format.

    Examples
    --------
    >>> result = get_building_data_from_geojson("buildings.geojson", api_key)

    >>> geojson_dict = {"type": "FeatureCollection", "features": [...]}
    >>> result = get_building_data_from_geojson(geojson_dict, api_key)
    """
    gdf = _load_geojson_to_gdf(source)

    if all_city_buildings_gdf is not None:
        all_city_buildings_gdf = _load_geojson_to_gdf(all_city_buildings_gdf)

    images_dir = Path(images_dir) if images_dir is not None else None

    return _extract_building_data_core(
        gdf=gdf,
        image_key=image_key,
        id_column=id_column,
        neighbor_radius=neighbor_radius,
        output_format=output_format,
        height_mode=height_mode,
        provider = provider,
        verbose=verbose,
        all_city_buildings_gdf=all_city_buildings_gdf,
        pictures_directory=pictures_directory,
        images_dir = images_dir
    )


def get_building_data_from_file(
    footprints_path: str | Path,
    images_dir: str | Path,
    *,
    id_column: str | None = None,
    neighbor_radius: float = 100.0,
    output_format: OutputFormat = "gdf",
    height_mode: HeightMode = "cluster_then_predict_yolo",
    verbose: bool = False,
    all_city_buildings_gdf: str | Path | dict[str, Any] | gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame | dict[str, Any] | list[dict[str, Any]]:
    """
    Extract building properties from local footprints and pre-downloaded images.

    Use this when you have already downloaded street view images locally.
    No API key is needed.

    Parameters
    ----------
    footprints_path
        Path to footprints file (GeoJSON, Shapefile, etc.).
    images_dir
        Directory with one folder per building ID, each with its image.jpg and metadata.json.
    id_column
        Column name for building IDs. Must match the names of the folders.
    neighbor_radius
        Radius for neighbor analysis in meters.
    output_format
        Output format for results.
    verbose
        Print progress information.

    Returns
    -------
        Building properties in requested format.

    Examples
    --------
    >>> result = get_building_data_from_file(
    ...     "footprints.geojson",
    ...     "images/",
    ...     id_column="building_id"
    ... )
    """
    footprints_path = Path(footprints_path)
    images_dir = Path(images_dir)

    if not footprints_path.exists():
        msg = f"Footprints file not found: {footprints_path}"
        raise FileNotFoundError(msg)
    if not images_dir.exists():
        msg = f"Images directory not found: {images_dir}"
        raise FileNotFoundError(msg)

    gdf = _load_geojson_to_gdf(footprints_path)

    if all_city_buildings_gdf is not None:
        all_city_buildings_gdf = _load_geojson_to_gdf(all_city_buildings_gdf)

    return _extract_building_data_core(
        gdf=gdf,
        images_dir=images_dir,
        id_column=id_column,
        neighbor_radius=neighbor_radius,
        output_format=output_format,
        height_mode=height_mode,
        verbose=verbose,
        all_city_buildings_gdf=all_city_buildings_gdf,
    )


# =============================================================================
# Internal Core Logic
# =============================================================================

def _extract_building_data_core(
    gdf: gpd.GeoDataFrame,
    *,
    image_key: str | None = None,
    images_dir: Path | None = None,
    id_column: str | None = None,
    neighbor_radius: float = 100.0,
    output_format: OutputFormat = "gdf",
    height_mode: HeightMode = "cluster_then_predict_yolo",
    provider: ProviderType = "google_street_view",
    verbose: bool = False,
    all_city_buildings_gdf: gpd.GeoDataFrame | None = None,
    pictures_directory: str | Path | None = None,
) -> gpd.GeoDataFrame | dict[str, Any] | list[dict[str, Any]]:
    """
    Core extraction logic shared by all public functions.
    Either image_key OR images_dir should be provided, not both.
    Height estimation runs automatically when image_key is provided.
    """
    # Prepare IDs
    if id_column and id_column in gdf.columns:
        ids = gdf[id_column].astype(str).tolist()
    else:
        ids = [f"building_{i}" for i in range(len(gdf))]

    # Get all polygons for neighbor analysis
    if all_city_buildings_gdf is not None:
        if all_city_buildings_gdf.crs is not None and gdf.crs is not None and all_city_buildings_gdf.crs != gdf.crs:
            all_city_buildings_gdf = all_city_buildings_gdf.to_crs(gdf.crs)
        all_polygons = all_city_buildings_gdf.geometry.tolist()
    else:
        all_polygons = gdf.geometry.tolist()
    crs = gdf.crs.to_epsg() if gdf.crs else 4326

    results: list[BuildingProperties] = []

    for i in range(0,len(gdf)):
        row = gdf.iloc[i]
        building_id = ids[i]
        polygon = row.geometry

        if verbose:
            print(f"[{i+1}/{len(gdf)}] Processing {building_id}...")  # noqa: T201


        # Get image based on source
        image = None
        metadata = None
        has_image = False
        if images_dir:
            image, metadata = _load_local_image_and_metadata(images_dir, building_id)
            if image is None or not _has_valid_imagery(metadata):
                image = None
                metadata = None
                has_image = False
            else:
                try:
                    img_std = float(np.nanstd(image))
                    img_mean = float(np.nanmean(image))
                    if (not np.isfinite(img_std)) or (not np.isfinite(img_mean)) or img_std < 1.0:
                        image = None
                        metadata = None
                        has_image = False
                    else:
                        has_image = True
                except Exception:
                    logging.exception("Could not read the pixels of the image of %s", building_id)
                    image = None
                    metadata = None
                    has_image = False


        elif image_key and provider == "google_street_view":
            per_building_dir = None
            if pictures_directory is not None:
                per_building_dir = Path(pictures_directory) / building_id
                per_building_dir.mkdir(parents=True, exist_ok=True)

            image, metadata = _fetch_street_view_image_and_metadata(
                polygon,
                image_key,
                pictures_directory=per_building_dir,
            )

            if image is None or not _has_valid_imagery(metadata):
                image = None
                metadata = None
                has_image = False
            else:
                try:
                    img_std = float(np.nanstd(image))
                    img_mean = float(np.nanmean(image))
                    if (not np.isfinite(img_std)) or (not np.isfinite(img_mean)) or img_std < 1.0:
                        image = None
                        metadata = None
                        has_image = False
                    else:
                        has_image = True
                except Exception:
                    logging.exception("Could not read the pixels of the image of %s", building_id)
                    image = None
                    metadata = None
                    has_image = False
        elif(verbose):
            print("  No valid image source available, skipping image-based properties.")  # noqa: T201

        # Estimate height when API key is available or local cache is present
        height = None
        svi_height = None
        if images_dir and has_image:
            camera_parameters_dictionary = metadata.get("camera_parameters", None) if metadata is not None else None
            height, svi_height = _estimate_height(
                polygon,
                "",
                building_id=building_id,
                verbose=verbose,
                all_buildings=all_polygons,
                image=image,
                camera_parameters=camera_parameters_dictionary,
                height_mode=height_mode,
                provider=provider
            )
        elif image_key and has_image:
            if verbose:
                print("  Estimating height...")  # noqa: T201
            camera_parameters_dictionary = metadata.get("camera_parameters", None) if metadata is not None else None
            height, svi_height = _estimate_height(
                polygon,
                image_key,
                building_id=building_id,
                verbose=verbose,
                all_buildings=all_polygons,
                image=image,
                camera_parameters=camera_parameters_dictionary,
                height_mode=height_mode,
                provider=provider
            )


        if verbose:
            print(f"  Height: {height}")  # noqa: T201
        # Estimate the building materialpercentages
        materials_dictionary = None
        areas_dict = None
        units = None
        percentages_dict = None
        if(image is not None and has_image):
            camera_parameters_dictionary = metadata.get("camera_parameters",None) if metadata is not None else None
            if(height is None or metadata is None or camera_parameters_dictionary is None):
                building_material_properties = BuildingMaterialProperties(
                    img = image,
                    verbose = verbose,
                    return_percentages_and_areas = False,
                    restrict_calculations_to_mask=False
                )
                materials_dictionary = get_building_materials_segmentation(building_material_properties)
                percentages_dict = materials_dictionary
            else:
                camera_parameters = CameraParameters(
                    longitude = camera_parameters_dictionary["longitude"],
                    latitude = camera_parameters_dictionary["latitude"],
                    fov = camera_parameters_dictionary["fov"],
                    heading = camera_parameters_dictionary["heading"],
                    pitch = camera_parameters_dictionary["pitch"],
                    width = camera_parameters_dictionary["width"],
                    height = camera_parameters_dictionary["height"]
                )

                building_material_properties = BuildingMaterialProperties(
                    img = image,
                    camera_parameters = camera_parameters,
                    footprint = polygon,
                    verbose = verbose,
                    height = height,
                    return_percentages_and_areas = True,
                    restrict_calculations_to_mask=False
                )

                materials_dictionary = get_building_materials_segmentation(building_material_properties)
                #Verify that we have a dictionary with percentages and areas
                if(
                    isinstance(materials_dictionary, dict)
                    and materials_dictionary.get("percentages") is not None
                    and materials_dictionary.get("areas") is not None
                ):
                    percentages_dict = materials_dictionary.get("percentages")
                    areas_dict = materials_dictionary.get("areas")
                    units = materials_dictionary.get("areas_units", "m2")
                else:
                    percentages_dict = materials_dictionary
                    areas_dict = None
                    units = None

        if verbose:
            print(f"  Materials: {materials_dictionary}")  # noqa: T201
        # Extract properties
        props = extract_building_properties(
            building_id=building_id,
            footprint=polygon,
            all_buildings=all_polygons,
            neighbor_radius=neighbor_radius,
            crs=crs,
            street_view_image=image,
            svi_height=height,
            verbose=verbose,
            material_percentages = percentages_dict,
            material_areas = areas_dict,
            material_areas_units = units
        )
        props.svi_height = float(svi_height) if svi_height is not None else -1.0

        results.append(props)

    # Format output
    return _format_output(results, gdf, output_format)

def _load_geojson_to_gdf(source: str | Path | dict[str, Any] | gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Load GeoJSON from path or dict into GeoDataFrame."""
    if isinstance(source, dict):
        # Direct GeoJSON dict
        if source.get("type") == "FeatureCollection":
            return gpd.GeoDataFrame.from_features(source["features"])
        if source.get("type") == "Feature":
            return gpd.GeoDataFrame.from_features([source])
        if source.get("type") in ("Polygon", "MultiPolygon"):
            # Single geometry
            return gpd.GeoDataFrame(geometry=[shape(source)])
        msg = f"Unsupported GeoJSON type: {source.get('type')}"
        raise ValueError(msg)

    if isinstance(source, gpd.GeoDataFrame):
        return source

    # File path
    path = Path(source)
    if not path.exists():
        msg = f"GeoJSON file not found: {path}"
        raise FileNotFoundError(msg)
    return gpd.read_file(path)


def _load_local_image(images_dir: Path, building_id: str) -> np.ndarray | None:
    import numpy as np
    from PIL import Image

    img_path = images_dir / building_id / "image.jpg"
    if img_path.exists():
        return np.array(Image.open(img_path))

    return None


def _load_local_image_and_metadata(
    images_dir: Path, building_id: str
) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    import numpy as np
    from PIL import Image

    image = None
    metadata = None

    img_path = images_dir / building_id / "image.jpg"
    if img_path.exists():
        image = np.array(Image.open(img_path))

    metadata_path = images_dir / building_id / "metadata.json"
    if metadata_path.exists():
        with metadata_path.open("r") as f:
            metadata = json.load(f)

    return image, metadata


def _fetch_street_view_image(polygon: Any, api_key: str) -> np.ndarray | None:
    """Fetch street view image for polygon."""
    from imageable._images.download import download_street_view_image

    try:
        result = download_street_view_image(
            api_key=api_key,
            building_polygon_or_camera=polygon,
            save_path=None,
        )
        return result.get("image")  # type: ignore[union-attr]
    except (OSError, ValueError):
        return None



def _has_valid_imagery(metadata: dict[str, Any] | None) -> bool:
    if metadata is None:
        return False

    lat = metadata.get("latitude")
    lon = metadata.get("longitude")
    pano = metadata.get("pano_id")

    if lat is None or lon is None:
        return False

    # NaN check
    if isinstance(lat, float) and np.isnan(lat):
        return False
    if isinstance(lon, float) and np.isnan(lon):
        return False

    if pano in (None, "", "N/A"):
        return False

    return True

def _fetch_street_view_image_and_metadata(
    polygon: Any,
    api_key: str,
    pictures_directory: str | Path | None = None,
) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    from PIL import Image

    from imageable._images.camera.camera_adjustment import CameraParametersRefiner

    refiner = CameraParametersRefiner(polygon)

    camera_params, success, image, last_metadata_dict = refiner.adjust_parameters(
        api_key,
        pictures_directory=pictures_directory,  # type: ignore[arg-type]
        save_reel=False,
        overwrite_images=pictures_directory is not None,
        confidence_detection=0.1,
        max_number_of_images=5,
        polygon_buffer_constant=20,
    )

    if image is None:
        return None, None

    metadata = {} if last_metadata_dict is None else dict(last_metadata_dict)

    if camera_params is not None:
        metadata["camera_parameters"] = camera_params.to_dict()
        metadata["adjustment_success"] = success

    if pictures_directory is not None:
        pictures_directory = Path(pictures_directory)
        pictures_directory.mkdir(parents=True, exist_ok=True)

        Image.fromarray(image).save(pictures_directory / "image.jpg")
        with (pictures_directory / "metadata.json").open("w") as f:
            json.dump(metadata, f, indent=2)

    return image, metadata

def _estimate_height(
        polygon: Polygon,
        api_key: str,
        building_id: str,
        verbose: bool = False,
        all_buildings: list[Polygon]|None = None,
        image: np.ndarray|None = None,
        camera_parameters: dict[str, Any] | None = None,
        height_mode: HeightMode = "cluster_then_predict_yolo",
        provider: ProviderType = "google_street_view",
        aggregation_heuristic: HeightAggregationHeuristic = "Min"
) -> tuple[float | None, float | None]:
    """
    Compute the corrected height and the raw SVI height.

    Parameters
    ----------
    polygon
        The footprint of the polygon.
    api_key
        The api_key of the image provider (default: Google Street View).
    building_id
        Identifier of the building, which is used in the correction stage.
    verbose
        Shows progress messages and figures with results for SVI height estimation and material segmentation.
    all_buildings
        A list of all the city's footprints (polygons), which allows to compute contextual footprint features.
    image
        Front view image of the building.
    camera_parameters
        Camera parameters used to retrieve images and compute image-derived features.
    height_mode
        Height estimation method (default: cluster-then-predict-yolo).
    provider
        Provider of street view imagery (default: google_street_view).
    aggregation_heuristic
        Heuristic used to aggregate distinct vertical lines measured in building's image.

    Returns
    -------
    corrected_height
        Height corrected via CTP. If height_mode is SVI the svi_height corrected height is equal to svi_height.
    svi_height
        Uncorrected height calculated via single view metrology.
    """
    from imageable._features.height.building_height import (
        HeightEstimationParameters,
        building_height_from_single_view,
        corrected_height_from_single_view,
        estimate_height_from_image,
    )
    from imageable._images.camera.camera_parameters import CameraParameters as GSVCameraParameters
    from imageable._models.huggingface.yolo_segmentation import YOLOSegmentationWrapper

    if(
        provider != "google_street_view"
        and height_mode in ("svi", "cluster_then_predict", "cluster_then_predict_yolo")  # type: ignore[unreachable]
    ):
        logging.warning(  # type: ignore[unreachable]
            "Height estimation is currently only supported for Google Street View imagery. "
            "Skipping height estimation."
        )
        return None, None

    svi_height = None
    try:
        params = HeightEstimationParameters(
            gsv_api_key=api_key,
            footprint=polygon,
            verbose=verbose,
            heuristic = aggregation_heuristic
        )

        if image is not None:
            params.image = image

        if all_buildings is not None:
            params.all_buildings = all_buildings

        if height_mode == "cluster_then_predict_yolo":
            params.segmentation_model = YOLOSegmentationWrapper()

        if image is not None:
            if isinstance(camera_parameters, dict):
                height:int
                width:int
                height, width = image.shape[:2]
                camera_params = GSVCameraParameters(
                    longitude=float(camera_parameters.get("longitude", polygon.centroid.x)),
                    latitude=float(camera_parameters.get("latitude", polygon.centroid.y)),
                    fov=float(camera_parameters.get("fov", 90)),
                    heading=float(camera_parameters.get("heading", 0)),
                    pitch=float(camera_parameters.get("pitch", 0)),
                    width=int(camera_parameters.get("width", width)),
                    height=int(camera_parameters.get("height", height)),
                )
            else:
                height, width = image.shape[:2]
                camera_params = GSVCameraParameters(
                    longitude=float(polygon.centroid.x),
                    latitude=float(polygon.centroid.y),
                    fov=90,
                    heading=0,
                    pitch=0,
                    width=width,
                    height=height,
                )
            params.camera_parameters = camera_params

            # Only compute the raw single-view height for modes that consume it
            # directly. cluster_then_predict computes its raw height below and passes
            # it to corrected_height_from_single_view, so computing it here
            # would run the full pipeline twice.
            if height_mode == "svi":
                svi_height = estimate_height_from_image(
                    image=image,
                    camera_params=camera_params,
                    polygon=polygon,
                    config=params.to_estimation_config(),
                    all_buildings=getattr(params, "all_buildings", None),
                )
                return svi_height, svi_height
        elif height_mode == "svi":
            svi_height = building_height_from_single_view(params)
            return svi_height, svi_height

        if height_mode in ("cluster_then_predict", "cluster_then_predict_yolo"):
            svi_height = building_height_from_single_view(params)
            if svi_height is None:
                return None, None
            corrected_height = corrected_height_from_single_view(
                params,
                building_id,
                all_buildings=getattr(params, "all_buildings", None) or [],
                verbose=verbose,
                raw_height=svi_height,
            )
            return corrected_height, svi_height
        if height_mode == "footprint_based":
            if verbose:
                print("Footprint-based ")  # noqa: T201
            return None, None
    except Exception:
        logging.exception("Could not estimate the height of %s", building_id)
        return None, svi_height
    return None, None



def _format_output(
    results: list[BuildingProperties],
    original_gdf: gpd.GeoDataFrame,
    output_format: OutputFormat,
) -> gpd.GeoDataFrame | dict[str, Any] | list[dict[str, Any]]:
    """Convert results to requested output format."""
    # Build records
    records = [props.to_dict() for props in results]

    if output_format == "dict":
        return records

    if output_format == "geojson":
        features = []
        for i, record in enumerate(records):
            geom = original_gdf.geometry.iloc[i]
            features.append({
                "type": "Feature",
                "geometry": geom.__geo_interface__,
                "properties": record,
            })
        return {
            "type": "FeatureCollection",
            "features": features,
        }

    # The default is gdf
    df = pd.DataFrame(records)
    return gpd.GeoDataFrame(
        df,
        geometry=original_gdf.geometry.values,
        crs=original_gdf.crs,
    )
