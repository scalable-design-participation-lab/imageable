# imageable

[![Tests](https://github.com/scalable-design-participation-lab/imageable/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/scalable-design-participation-lab/imageable/actions/workflows/ci.yml)
[![PyPI version](https://badge.fury.io/py/urban-imageable.svg)](https://badge.fury.io/py/urban-imageable)
[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![License: BSD 2-Clause](https://img.shields.io/badge/License-BSD_2--Clause-blue.svg)](https://opensource.org/licenses/BSD-2-Clause)

Imageable is an easy-to-use library to create building datasets. You give it building footprints. It collects a street view image of each building, and estimates its height and façade materials.

![3D map of buildings colored by façade material](https://raw.githubusercontent.com/scalable-design-participation-lab/imageable/main/imageable.png)

## Installation

```bash
pip install urban-imageable
```

You need Python 3.13 or 3.14, and a [Google Street View Static API key](https://developers.google.com/maps/documentation/streetview/get-api-key) to download the images.

The first time you use the library, it downloads its models (about 1.2 GB).

## Creating a building dataset

You only need a file with the footprints of your buildings:

```python
import geopandas as gpd
import imageable

api_key = "YOUR_API_KEY"

gdf = gpd.read_file("buildings.geojson")

buildings = imageable.get_building_data_from_gdf(
    gdf,
    api_key,
    id_column="building_id",
    pictures_directory="images",
)
```

`buildings` is a GeoDataFrame with one row per building. The images are saved in the `images` folder.

Each footprint must be a Polygon in longitude and latitude (EPSG:4326).

If your footprints are in a GeoJSON file, you can give its path directly:

```python
buildings = imageable.get_building_data_from_geojson(
    "buildings.geojson",
    api_key,
    id_column="building_id",
    pictures_directory="images",
)
```

If you already have the images, you don't need an API key:

```python
buildings = imageable.get_building_data_from_file(
    "buildings.geojson",
    "images",
    id_column="building_id",
)
```

The `images` folder has one folder per building ID, with an `image.jpg` and a `metadata.json`. The first two functions create it when you give them a `pictures_directory`.

### Options

| Option | Description |
|---|---|
| `output_format` | Format of the result: `"gdf"` (default), `"geojson"` or `"dict"` |
| `height_mode` | How the height is estimated (see below) |
| `neighbor_radius` | Radius in meters used to find the neighbors of each building (100 by default) |
| `all_city_buildings_gdf` | All the buildings of the city. Use it when your buildings are only a sample, so that no neighbors are missing. |
| `verbose` | Print the progress and show the figures of each step (four per building) |

There are three height modes:

- `"svi"`: the height is measured in the street view image.
- `"cluster_then_predict"`: the measured height is corrected with our cluster-then-predict model.
- `"cluster_then_predict_yolo"` (default): the same, but the façade is segmented with YOLO instead of SegFormer.

## What you get

| Column | Description |
|---|---|
| `building_height` | Height in meters, or -1 if it could not be estimated |
| `svi_height` | Height measured in the image, before the correction |
| `material_percentages` | Dictionary with the fraction of the image covered by each material, from 0 to 1. The sky, the street and the trees are included. |
| `material_areas` | Dictionary with the area of each material in m² |

You also get the properties of each footprint:

- **Size:** `projected_area` (m²), `unprojected_area`, `shape_length` (perimeter), `longitude_difference`, `latitude_difference`, `n_vertices`
- **Shape:** `isoperimetric_quotient` (1 for a circle), `complexity` (perimeter divided by area), `vertices_per_area`, `average_complexity_per_segment`, `inverse_average_segment_length`
- **Neighbors:** `neighbor_count`, `nearest_neighbor_distance`, `mean_distance_to_neighbors`, `expected_nearest_neighbor_distance`, `nni` (nearest neighbor index), and the areas of the neighborhood: `n_size_mean`, `n_size_std`, `n_size_min`, `n_size_max`, `n_size_cv`

The areas in m² and the distances to the neighbors use the Web Mercator projection, so they are larger than the real ones far from the equator. The other sizes are in degrees.

The columns about the image, such as `average_brightness` or `number_of_windows`, are not computed by these functions, so they are 0.

## Maps

You can save the dataset as a GeoJSON file and see it on an interactive 3D map:

```python
from imageable.visualization.footprints import visualize_heights, visualize_materials

buildings.to_file("results.geojson", driver="GeoJSON")

visualize_heights("results.geojson", height_column="building_height", save_html="heights.html")
visualize_materials("results.geojson", height_column="building_height", save_html="materials.html")
```

Both functions return the map, so you can also see it in a notebook.

## Checking a sample first

Google may charge you for each image, and the library requests up to five images per building to find a full view. Before you collect the images of a whole city, you can check if they are useful with a small sample:

```python
attributes = imageable.get_framework_attributes_from_geojson(
    "sample.geojson",
    api_key,
    pictures_directory="sample_images",
)
```

The result is a list with one dictionary per building. These are the attributes of our framework to choose how to estimate the heights of a city:

| Attribute | Description |
|---|---|
| `facade_ratio` | Fraction of the image covered by façades |
| `vegetation_pct` | Fraction of the image covered by vegetation |
| `sky_ratio`, `ground_ratio` | Fraction of the image covered by sky and by ground |
| `n_lines`, `line_confidence` | Number of lines detected in the image, and their mean confidence |
| `sharpness` | Sharpness of the image |
| `refinement_success` | Whether a full view of the building was found |

You also get the `building_height`, `complexity` and `isoperimetric_quotient` of each building. Images help less when the façade is hidden or when there is a lot of vegetation.

`get_framework_attributes_from_gdf` and `get_framework_attributes_from_file` do the same for a GeoDataFrame, and for images you already have.

## A single building

```python
import imageable
from shapely.geometry import Polygon

api_key = "YOUR_API_KEY"

# A fire station in Boston
footprint = Polygon([
    (-71.05304, 42.36567), (-71.05316, 42.36569), (-71.05315, 42.36573), (-71.05332, 42.36575),
    (-71.05329, 42.36585), (-71.05309, 42.36582), (-71.05308, 42.36586), (-71.05299, 42.36584),
])

building = imageable.get_dataset(api_key, footprint)

print(building.building_height)
print(building.material_percentages)

building.to_json("building.json")
```

If you only need the image:

```python
image, camera_parameters, metadata = imageable.get_image(api_key, footprint)
```

## Common problems

**All the heights are -1.** Check that the Street View Static API is enabled for your key, and that Google has street view images of the area.

**"Error obtaining street network".** The camera is placed on the closest street, which is read from OpenStreetMap. This message means that the OpenStreetMap server did not answer, for example because of too many requests. The images may not show the buildings, so wait a few minutes and run it again.

## Development

```bash
git clone https://github.com/scalable-design-participation-lab/imageable.git
cd imageable
uv sync --group dev

uv run pytest
uv run ruff check src tests
uv run mypy src/imageable
```

```
src/imageable/
├── core/            # High-level functions
├── visualization/   # Maps, charts and the clustering wheel
├── _extraction/     # Properties of the footprints
├── _features/       # Height and materials
├── _images/         # Street view images and camera parameters
└── _models/         # Segmentation, line detection, vanishing points and height correction
```

## Citation

If you use imageable in your research, please cite:

```bibtex
@software{imageable2025,
  author = {Ngo, Khoi and Legaria, Uriel and Sandoval Olascoaga, Carlos},
  title = {imageable: Computer Vision Library for Urban Building Analysis},
  year = {2025},
  url = {https://github.com/scalable-design-participation-lab/imageable}
}
```

## License

BSD-2-Clause license - see [LICENSE](https://github.com/scalable-design-participation-lab/imageable/blob/main/LICENSE) for details.

## Authors

- Khoi Ngo ([Khoi Ngo](https://github.com/billnqk)) - ngo.kho@northeastern.edu
- Uriel Legaria
- Carlos Sandoval Olascoaga


Developed at the [Scalable Design Participation Lab](https://github.com/scalable-design-participation-lab), Northeastern University.
