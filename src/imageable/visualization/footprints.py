import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pydeck as pdk
from matplotlib.colors import Colormap

MATERIAL_NAMES = [
    "asphalt",
    "concrete",
    "metal",
    "road_marking",
    "fabric_leather",
    "glass",
    "plaster",
    "plastic",
    "rubber",
    "sand",
    "gravel",
    "ceramic",
    "cobblestone",
    "brick",
    "grass",
    "wood",
    "leaf",
    "water",
    "human_body",
    "sky",
]

MATERIAL_COLORS = [
    [160, 160, 160],    # asphalt
    [220, 220, 220],    # concrete
    [192, 192, 192],    # metal
    [255, 215, 0],      # road marking
    [139, 69, 19],      # fabric/leather
    [135, 206, 235],    # glass
    [245, 245, 220],    # plaster
    [255, 182, 193],    # plastic
    [0, 0, 0],          # rubber
    [210, 180, 140],    # sand
    [169, 169, 169],    # gravel
    [255, 228, 225],    # ceramic
    [112, 128, 144],    # cobblestone
    [178, 34, 34],      # brick
    [34, 139, 34],      # grass
    [160, 82, 45],      # wood
    [34, 139, 34],      # leaf
    [30, 144, 255],     # water
    [255, 224, 189],    # human body
    [135, 206, 250]     # sky
]


def _load_geojson(
        geojson: str|dict[str, Any]) -> dict[Any, Any]:
    if isinstance(geojson, str):
        with open(geojson) as f:
            return cast("dict[Any, Any]", json.load(f))
    return geojson


def _compute_view_state(geojson: dict[str, Any]) -> pdk.ViewState:
    coords = []
    for feature in geojson.get("features", []):
        geom = feature.get("geometry", {})
        gtype = geom.get("type")
        if gtype == "Polygon":
            coords.extend(geom["coordinates"][0])
        elif gtype == "MultiPolygon":
            coords.extend(geom["coordinates"][0][0])
    if not coords:
        return pdk.ViewState(latitude=0, longitude=0, zoom=1, pitch=45, bearing=0)

    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    return pdk.ViewState(
        longitude=float(np.mean(lons)),
        latitude=float(np.mean(lats)),
        zoom=15,
        pitch=45,
        bearing=0,
    )

def visualize_heights(
    path_geojson: str | dict[str, Any],
    height_column: str = "building_heights",
    cmap: Colormap | None = None,
    elevation_scale: float = 1.0,
    save_html: str | None = None,
    map_style:str ="https://basemaps.cartocdn.com/gl/positron-nolabels-gl-style/style.json",
    view_state: pdk.ViewState = None,
    default_color: list[int] | None = None,
) -> pdk.Deck:
    """
    Draw the buildings of a GeoJSON on an interactive 3D map, colored by their height.

    Parameters
    ----------
    path_geojson
        Path to the GeoJSON file, or its content as a dictionary. The coordinates must be in longitude and
        latitude (EPSG:4326).
    height_column
        Name of the property that contains the height of each building.
    cmap
        Colormap used to represent the heights, scaled between the minimum and the maximum height.
        If None, viridis is used.
    elevation_scale
        Factor that multiplies the heights when the buildings are drawn.
    save_html
        Path where the map is saved as an HTML file. If None, the map is not saved.
    map_style
        URL of the style of the basemap, which is the map drawn under the buildings. The default is
        CARTO Positron without labels, a light gray basemap.
    view_state
        Initial position of the camera. If None, the map is centered on the buildings.
    default_color
        RGB color, from 0 to 255, of the buildings that have no height. If None, light gray is used.

    Returns
    -------
    deck
        Interactive deck.gl map with the buildings, as a pydeck Deck.
    """
    if cmap is None:
        cmap = plt.get_cmap("viridis")
    if default_color is None:
        default_color = [200, 200, 200]

    data = _load_geojson(path_geojson)

    values = []
    for feature in data.get("features", []):
        v = feature.get("properties", {}).get(height_column)
        if v is not None:
            values.append(v)

    if values:
        min_height = float(np.min(values))
        max_height = float(np.max(values))
    else:
        min_height = 0.0
        max_height = 1.0

    for feature in data.get("features", []):
        properties = feature.setdefault("properties", {})
        v = properties.get(height_column)

        if v is None:
            r, g, b = default_color
            elevation = 0.0
        else:
            v = float(v)
            t = 0.0 if max_height == min_height else (v - min_height) / (max_height - min_height)
            r_f, g_f, b_f, *_ = cmap(t)
            r = int(255 * r_f)
            g = int(255 * g_f)
            b = int(255 * b_f)
            elevation = v * elevation_scale

        properties["r"] = int(r)
        properties["g"] = int(g)
        properties["b"] = int(b)
        properties["_elevation"] = float(elevation)

    if view_state is None:
        view_state = _compute_view_state(data)

    layer = pdk.Layer(
        "GeoJsonLayer",
        data,
        pickable=True,
        stroked=False,
        filled=True,
        extruded=True,
        wireframe=True,
        get_fill_color="[properties.r*1, properties.g*1, properties.b*1]",
        get_elevation="properties._elevation*1",
        get_line_color=[0, 0, 0, 80],
    )

    tooltip = {
        "html": "<b>Height:</b> {" + height_column + "}",
        "style": {"backgroundColor": "rgba(0,0,0,0.8)", "color": "white"},
    }

    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        map_style=map_style,
        tooltip=tooltip,
    )

    if save_html is not None:
        deck.to_html(save_html, notebook_display=False)

    return deck



def visualize_materials(
    path_geojson: str|dict[str, Any],
    cmap: Callable[[float], tuple[float, float, float]] | None = None,
    material_dict_column: str = "material_percentages",
    material_column_names: list[str] | None = None,
    elevation_scale: float = 1.0,
    height_column: str = "building_heights",
    save_html: str | None = None,
    map_style:str="https://basemaps.cartocdn.com/gl/positron-nolabels-gl-style/style.json",
    view_state: pdk.ViewState = None,
    default_color: list[int] | None = None,
    default_material_names: list[str] | None = None,
    default_material_colors: list[list[int]] | None = None,
    paths_building_images:list[str] | None = None
    ) -> pdk.Deck:
    """
    Draw the buildings of a GeoJSON on an interactive 3D map, colored by their dominant material.

    Parameters
    ----------
    path_geojson
        Path to the GeoJSON file, or its content as a dictionary. The coordinates must be in longitude and
        latitude (EPSG:4326).
    cmap
        Colormap used to give each material a color. If None, default_material_colors is used.
    material_dict_column
        Name of the property that contains the material percentages of each building, as a dictionary.
    material_column_names
        Names of the properties that contain the percentage of each material (e.g. mat_brick_pct). Only used
        for buildings without a dictionary in material_dict_column.
    elevation_scale
        Factor that multiplies the heights when the buildings are drawn.
    height_column
        Name of the property that contains the height of each building.
    save_html
        Path where the map is saved as an HTML file. If None, the map is not saved.
    map_style
        URL of the style of the basemap, which is the map drawn under the buildings. The default is
        CARTO Positron without labels, a light gray basemap.
    view_state
        Initial position of the camera. If None, the map is centered on the buildings.
    default_color
        RGB color, from 0 to 255, of the buildings that have no material. If None, light gray is used.
    default_material_names
        Names of the materials, in the same order as default_material_colors. They are matched by name with the
        dictionary keys or the material columns, so the order of those does not matter. If None, MATERIAL_NAMES
        is used.
    default_material_colors
        RGB color, from 0 to 255, of each material, in the same order as default_material_names. If None,
        MATERIAL_COLORS is used.
    paths_building_images
        Paths to the image of each building, in the same order as the buildings in the GeoJSON. The image
        appears when the mouse is over the building.

    Returns
    -------
    deck
        Interactive deck.gl map with the buildings, as a pydeck Deck.
    """
    if default_color is None:
        default_color = [200, 200, 200]
    if default_material_names is None:
        default_material_names = MATERIAL_NAMES.copy()
    if default_material_colors is None:
        default_material_colors = MATERIAL_COLORS.copy()

    #Open the data
    data = _load_geojson(path_geojson)
    material_order = default_material_names
    if cmap is not None:
        material_colors = []
        n = len(material_order)
        for i in range(n):
            r_f, g_f, b_f, *_ = cmap(i/max(n-1,1))
            material_colors.append([int(255 * r_f), int(255 * g_f), int(255 * b_f)])
    else:
        material_colors = default_material_colors

    material_color_map = {material_order[i]: material_colors[i] for i in range(0,len(material_order))}

    def _parse_material_dict(value: dict[str, Any] | str | None) -> dict[str, float] | None:
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                return None
            return parsed if isinstance(parsed, dict) else None
        return None

    def _material_values_from_columns(
            props: dict[str, Any])-> dict[str, float] | None:
        if material_column_names is None:
            return None
        values = {}
        for col in material_column_names:
            v = props.get(col)
            if v is not None:
                key = col.replace("mat_", "").replace("_pct", "")
                values[key] = float(v)
        return values or None


    # Assign the values to the features
    for feature in data.get("features", []):
        props = feature.setdefault("properties", {})
        #We will obtain the dominant material
        materials = _parse_material_dict(props.get(material_dict_column))
        if materials is None:
            materials = _material_values_from_columns(props)

        if not materials or all(float(v or 0.0) == 0.0 for v in materials.values()):
            r, g, b = default_color
            props["dominant_material"] = None
        else:
            dominant_material = max(materials.items(), key=lambda item: float(item[1] or 0.0))[0]
            props["dominant_material"] = dominant_material
            color = material_color_map.get(dominant_material)
            if color is None:
                r, g, b = default_color
            else:
                r, g, b = color

        height = props.get(height_column)
        if height is None:
            elevation = 0.0
        else:
            height = float(height)
            elevation = height * elevation_scale

        if paths_building_images is not None and len(paths_building_images) == len(data.get("features", [])):
            props["image_path"] = _file_to_base64(paths_building_images[data.get("features", []).index(feature)])
        else:
            props["image_path"] = None

        props["r"] = int(r)
        props["g"] = int(g)
        props["b"] = int(b)
        props["_elevation"] = float(elevation)

    if view_state is None:
        view_state = _compute_view_state(data)

    layer = pdk.Layer(
        "GeoJsonLayer",
        data,
        pickable=True,
        stroked=False,
        filled=True,
        extruded=True,
        wireframe=True,
        get_fill_color="[properties.r, properties.g, properties.b]",
        get_elevation="properties._elevation",
        get_line_color=[0, 0, 0, 80],
    )

    tooltip = {
        "html": """
        <div>
        <b>Height:</b> {""" + height_column + """}<br/>
        <b>Dominant material:</b> {dominant_material}<br/>
        <b>building_ID:</b> {building_id}<br/>
        <img src="{image_path}" style="max-width:200px; max-height:200px; margin-top:5px;"/>
        </div>
        """,
        "style": {"backgroundColor": "rgba(0,0,0,0.8)", "color": "white"},
    }


    deck = pdk.Deck(
        layers = [layer],
        initial_view_state = view_state,
        map_style = map_style,
        tooltip = tooltip
    )

    if save_html is not None:
        deck.to_html(save_html, notebook_display = False)

    return deck


def _file_to_base64(path:str | Path)-> str:
    import base64
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return "data:image/jpeg;base64," + encoded








