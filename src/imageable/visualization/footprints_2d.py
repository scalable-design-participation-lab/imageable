import logging
from typing import TYPE_CHECKING, Literal, cast

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Patch

from imageable._version import __version__

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def display_footprints_categorical(
    gdf: gpd.GeoDataFrame,
    column: str,
    colors: list[str] | None = None,
    width: int = 12,
    height: int = 10,
    add_basemap: bool = False,
    basemap_source: str = "OpenStreetMap.Mapnik",
    basemap_api_key: str | None = None,
    category_order: list[str] | None = None,
    buffer_meters: float = 0.0,
    n_rows_legend: int | None = None,
    subtitle_fontsize: int = 24,
    title: str | None = None,
    save_path: str | None = None,
    dpi: int = 300,
    subtitle: str | None = None,
    title_y: float = 1.14,
    subtitle_y: float = 1.03,
    title_fontsize: int = 36,
    legend_fontsize: int | None = None,
    annotate_counts: bool = True,
    base_gdf: gpd.GeoDataFrame | None = None,
    base_alpha: float = 0.6,
    focus_on_gdf_bounds: bool = True,
    ax: Axes | None = None,
    legend_orientation: Literal["vertical", "horizontal"] = "horizontal",
    legend_outside: bool = True,
    legend_y_offset: float = 0.02,
    legend_on_figure: bool = True,
    counts_in_subtitle: bool = False,
    base_color: str = "#6272a4",
    base_buffer_meters: float | None = None,
    clip_base_to_gdf_bounds: bool = True,
    bounds_pad: float = 0.0,
    basemap_attribution: bool = False,
)-> None:
    """
    Draw a styled choropleth map of building footprints. The property shown is categorical.

    Parameters
    ----------
    gdf
        Buildings to draw.
    column
        Name of the column that contains the categorical variable to display.
    colors
        Colors of the categories, in the same order as category_order. If None, the hsv palette of seaborn is used.
    width
        Width of the figure, in inches. Only used if ax is None.
    height
        Height of the figure, in inches. Only used if ax is None.
    add_basemap
        Whether to draw a basemap under the buildings.
    basemap_source
        Name of the basemap in contextily (e.g. CartoDB.Positron).
    basemap_api_key
        API key of the basemap provider, if it needs one.
    category_order
        Order of the categories in the legend.
    buffer_meters
        Distance, in meters, by which the footprints are enlarged so that they are easier to see.
    n_rows_legend
        Number of rows of the legend.
    subtitle_fontsize
        Font size of the subtitle.
    title
        Title of the map.
    save_path
        Path where the figure is saved. If None, the figure is not saved.
    dpi
        Resolution of the saved figure, in dots per inch.
    subtitle
        Text written under the title.
    title_y
        Vertical position of the title, where 0 is the bottom of the map and 1 is the top.
    subtitle_y
        Vertical position of the subtitle, where 0 is the bottom of the map and 1 is the top.
    title_fontsize
        Font size of the title.
    legend_fontsize
        Font size of the legend. If None, subtitle_fontsize is used.
    annotate_counts
        Whether to write the number of buildings of each category.
    base_gdf
        Other buildings to draw under the main ones in a single color (e.g. all the buildings of the city).
    base_alpha
        Opacity of the buildings of base_gdf.
    focus_on_gdf_bounds
        Whether to limit the map to the area covered by gdf.
    ax
        Matplotlib axes on which the map is drawn. If None, a new figure is created.
    legend_orientation
        Whether the categories of the legend go in one row (horizontal) or in one column (vertical). Only used
        if n_rows_legend is None.
    legend_outside
        Whether to place the legend at the height set by legend_y_offset. If False, the legend is placed inside
        the map.
    legend_y_offset
        Vertical position of the legend, where 0 is the bottom and 1 is the top. Only used if legend_outside
        is True.
    legend_on_figure
        Whether legend_y_offset is measured on the whole figure. If False, it is measured on the map.
    counts_in_subtitle
        Whether to write the number of buildings in the subtitle instead of the legend. Only used if subtitle
        is None.
    base_color
        Color of the buildings of base_gdf.
    base_buffer_meters
        Distance, in meters, by which the buildings of base_gdf are enlarged. If None, buffer_meters is used.
    clip_base_to_gdf_bounds
        Whether to draw only the buildings of base_gdf that are in the area covered by gdf.
    bounds_pad
        Margin added around the area covered by gdf. It is in meters if there is a basemap or a buffer, and in
        the units of the coordinates of gdf otherwise.
    basemap_attribution
        Whether to write the attribution of the basemap on the map.
    """
    created_ax = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(width, height))
        created_ax = True

    if legend_fontsize is None:
        legend_fontsize = subtitle_fontsize

    plot_gdf = gdf.copy()
    base_to_plot = base_gdf.copy() if base_gdf is not None else None
    effective_base_buffer = buffer_meters if base_buffer_meters is None else base_buffer_meters

    needs_mercator = (
        buffer_meters > 0
        or (base_to_plot is not None and effective_base_buffer > 0)
        or add_basemap
    )
    if needs_mercator:
        if plot_gdf.crs is None:
            msg = "`gdf.crs` is required when buffering in meters."
            raise ValueError(msg)
        plot_gdf = plot_gdf.to_crs(epsg=3857)
        if base_to_plot is not None:
            if base_to_plot.crs is None:
                msg = "`base_gdf.crs` is required when buffering in meters."
                raise ValueError(msg)
            base_to_plot = base_to_plot.to_crs(epsg=3857)

    if buffer_meters > 0:
        plot_gdf["geometry"] = plot_gdf.geometry.buffer(buffer_meters)

    if base_to_plot is not None and effective_base_buffer > 0:
        base_to_plot["geometry"] = base_to_plot.geometry.buffer(effective_base_buffer)

    plot_bounds = None
    if len(plot_gdf) > 0:
        xmin, ymin, xmax, ymax = plot_gdf.total_bounds
        plot_bounds = (
            xmin - bounds_pad,
            ymin - bounds_pad,
            xmax + bounds_pad,
            ymax + bounds_pad,
        )

    if (
        base_to_plot is not None
        and clip_base_to_gdf_bounds
        and plot_bounds is not None
    ):
        xmin, ymin, xmax, ymax = plot_bounds
        base_to_plot = base_to_plot.cx[xmin:xmax, ymin:ymax]

    if focus_on_gdf_bounds and plot_bounds is not None:
        xmin, ymin, xmax, ymax = plot_bounds
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

    if add_basemap:
        try:
            import contextily as ctx
            ctx.tile.USER_AGENT = f"imageable/{__version__}"
            provider = ctx.providers
            for part in basemap_source.split("."):
                provider = provider[part]
            if basemap_api_key is not None:
                provider = provider(key=basemap_api_key)
                if "{key}" not in provider["url"]:
                    joiner = "&" if "?" in provider["url"] else "?"
                    provider["url"] = f"{provider['url']}{joiner}key={{key}}"
            ctx.add_basemap(ax, source=provider, attribution=None if basemap_attribution else False)
        except (OSError, KeyError, ValueError, TypeError) as e:
            logging.warning("basemap failed: %s", e)

    if base_to_plot is not None:
        base_to_plot.plot(ax=ax, color=base_color, edgecolor="none", alpha=base_alpha)

    categories = plot_gdf[column].dropna().unique().tolist()
    categories_with_color = categories
    if category_order is not None:
        ordered_categories = [category for category in category_order if category in categories]
        unordered_categories = [category for category in categories if category not in ordered_categories]
        categories = ordered_categories + unordered_categories
        categories_with_color = list(category_order) + unordered_categories
    if colors is None:
        palette = sns.color_palette("hsv", len(categories))
    else:
        extra_count = max(0, len(categories_with_color) - len(colors))
        extra_colors = sns.color_palette("hsv", extra_count)
        category_to_color = dict(zip(categories_with_color, list(colors) + list(extra_colors), strict=False))
        palette = [category_to_color[category] for category in categories]

    legend_handles = []
    subtitle_bits = []
    for i, category in enumerate(categories):
        subgdf = plot_gdf[plot_gdf[column] == category]
        n = len(subgdf)
        subgdf.plot(ax=ax, color=palette[i], edgecolor="none")

        if annotate_counts and not counts_in_subtitle:
            label = f"{category} (n={n:,})"
        else:
            label = str(category)
        legend_handles.append(Patch(facecolor=palette[i], edgecolor="none", label=label))
        subtitle_bits.append(f"{category}: {n:,}")

    ax.set_axis_off()

    if title:
        ax.set_title(title, fontsize=title_fontsize, y=title_y)

    if subtitle is not None:
        ax.text(
            0.5,
            subtitle_y,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=subtitle_fontsize,
            family="monospace",
            color="#000000",
        )
    elif annotate_counts and counts_in_subtitle and len(subtitle_bits) > 0:
        ax.text(
            0.5,
            subtitle_y,
            "    ".join(subtitle_bits),
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=subtitle_fontsize,
            family="monospace",
            color="#000000",
        )

    if n_rows_legend is None or n_rows_legend <= 0:
        ncol = len(categories) if legend_orientation == "horizontal" else 1
        legend_rows = 1 if legend_orientation == "horizontal" else len(categories)
    else:
        ncol = max(1, int(np.ceil(len(categories) / n_rows_legend)))
        legend_rows = min(n_rows_legend, len(categories))

    if legend_outside and legend_on_figure:
        fig = cast("Figure", ax.figure)
        y = legend_y_offset if legend_y_offset >= 0 else 0.02
        for existing_legend in list(fig.legends):
            existing_legend.remove()
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, y),
            bbox_transform=fig.transFigure,
            ncol=ncol,
            fontsize=legend_fontsize,
            frameon=False,
            handlelength=2.0,
            handleheight=1.2,
        )
        min_bottom = max(0.18, y + 0.08 + max(0, legend_rows - 1) * 0.04)
        if fig.subplotpars.bottom < min_bottom:
            fig.subplots_adjust(bottom=min_bottom)
    else:
        legend_loc = "lower center" if legend_outside else "best"
        legend_anchor = (0.5, legend_y_offset) if legend_outside else None
        ax.legend(
            handles=legend_handles,
            loc=legend_loc,
            bbox_to_anchor=legend_anchor,
            ncol=ncol,
            fontsize=legend_fontsize,
            frameon=False,
            handlelength=2.0,
            handleheight=1.2,
        )

        if created_ax and legend_outside:
            ax.figure.subplots_adjust(bottom=max(0.18, 0.18 + max(0, legend_rows - 1) * 0.04))

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=dpi)


def display_footprints_continuous(
    gdf: gpd.GeoDataFrame,
    column: str,
    cmap: str,
    ax: Axes | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    title_y: float = 1.14,
    subtitle_y: float = 1.03,
    title_fontsize: int = 36,
    subtitle_fontsize: int = 24,
    colorbar_label: str | None = None,
    colorbar_fontsize: int = 16,
    colorbar_orientation: Literal["vertical", "horizontal"] = "vertical",
    min_quantile: float | None = None,
    max_quantile: float | None = None,
    width: int = 12,
    height: int = 10,
    base_gdf: gpd.GeoDataFrame | None = None,
    base_color: str = "#6272a4",
    base_alpha: float = 0.6,
    buffer_meters: float = 0.0,
    base_buffer_meters: float | None = None,
    focus_on_gdf_bounds: bool = True,
    clip_base_to_gdf_bounds: bool = True,
    bounds_pad: float = 0.0,
    add_basemap: bool = False,
    basemap_source: str = "OpenStreetMap.Mapnik",
    basemap_attribution: bool = False,
    basemap_api_key: str | None = None,
    save_path: str | None = None,
    dpi: int = 300,
)-> None:
    """
    Draw a styled choropleth map of building footprints. The property shown is continuous.

    Parameters
    ----------
    gdf
        Buildings to draw.
    column
        Name of the column that contains the continuous variable to display. Buildings without a value are not drawn.
    cmap
        Colormap used to represent the values.
    ax
        Matplotlib axes on which the map is drawn. If None, a new figure is created.
    title
        Title of the map.
    subtitle
        Text written under the title.
    title_y
        Vertical position of the title, where 0 is the bottom of the map and 1 is the top.
    subtitle_y
        Vertical position of the subtitle, where 0 is the bottom of the map and 1 is the top.
    title_fontsize
        Font size of the title.
    subtitle_fontsize
        Font size of the subtitle.
    colorbar_label
        Text written next to the colorbar. If None, the name of the column is used.
    colorbar_fontsize
        Font size of the label of the colorbar. The numbers of the colorbar are slightly smaller.
    colorbar_orientation
        Whether the colorbar goes under the map (horizontal) or to its right (vertical).
    min_quantile
        Quantile of the values, from 0 to 1, where the colormap starts. Buildings with lower values get the first
        color. If None, the colormap starts at the minimum value.
    max_quantile
        Quantile of the values, from 0 to 1, where the colormap ends. Buildings with higher values get the last
        color. If None, the colormap ends at the maximum value.
    width
        Width of the figure, in inches. Only used if ax is None.
    height
        Height of the figure, in inches. Only used if ax is None.
    base_gdf
        Other buildings to draw under the main ones in a single color (e.g. all the buildings of the city).
    base_color
        Color of the buildings of base_gdf.
    base_alpha
        Opacity of the buildings of base_gdf.
    buffer_meters
        Distance, in meters, by which the footprints are enlarged so that they are easier to see.
    base_buffer_meters
        Distance, in meters, by which the buildings of base_gdf are enlarged. If None, buffer_meters is used.
    focus_on_gdf_bounds
        Whether to limit the map to the area covered by gdf. If False, the map also covers the buildings of
        base_gdf that are drawn. It must be True if add_basemap is True.
    clip_base_to_gdf_bounds
        Whether to draw only the buildings of base_gdf that touch the rectangle around gdf. If False, all the
        buildings of base_gdf are drawn.
    bounds_pad
        Margin added around the area covered by gdf. It is in meters if there is a basemap or a buffer, and in
        the units of the coordinates of gdf otherwise.
    add_basemap
        Whether to draw a basemap under the buildings.
    basemap_source
        Name of the basemap in contextily (e.g. CartoDB.Positron).
    basemap_attribution
        Whether to write the attribution of the basemap on the map.
    basemap_api_key
        API key of the basemap provider, if it needs one.
    save_path
        Path where the figure is saved. If None, the figure is not saved.
    dpi
        Resolution of the saved figure, in dots per inch.
    """
    created_ax = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(width, height))
        created_ax = True

    plot_gdf = gdf.copy()
    base_to_plot = base_gdf.copy() if base_gdf is not None else None
    effective_base_buffer = buffer_meters if base_buffer_meters is None else base_buffer_meters

    needs_mercator = (
        buffer_meters > 0
        or (base_to_plot is not None and effective_base_buffer > 0)
        or add_basemap
    )
    if needs_mercator:
        if plot_gdf.crs is None:
            msg = "`gdf.crs` is required when buffering in meters."
            raise ValueError(msg)
        plot_gdf = plot_gdf.to_crs(epsg=3857)
        if base_to_plot is not None:
            if base_to_plot.crs is None:
                msg = "`base_gdf.crs` is required when buffering in meters."
                raise ValueError(msg)
            base_to_plot = base_to_plot.to_crs(epsg=3857)

    if buffer_meters > 0:
        plot_gdf["geometry"] = plot_gdf.geometry.buffer(buffer_meters)

    if base_to_plot is not None and effective_base_buffer > 0:
        base_to_plot["geometry"] = base_to_plot.geometry.buffer(effective_base_buffer)

    plot_bounds = None
    if len(plot_gdf) > 0:
        xmin, ymin, xmax, ymax = plot_gdf.total_bounds
        plot_bounds = (
            xmin - bounds_pad,
            ymin - bounds_pad,
            xmax + bounds_pad,
            ymax + bounds_pad,
        )

    if (
        base_to_plot is not None
        and clip_base_to_gdf_bounds
        and plot_bounds is not None
    ):
        xmin, ymin, xmax, ymax = plot_bounds
        base_to_plot = base_to_plot.cx[xmin:xmax, ymin:ymax]

    if focus_on_gdf_bounds and plot_bounds is not None:
        xmin, ymin, xmax, ymax = plot_bounds
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

    if add_basemap:
        try:
            import contextily as ctx
            ctx.tile.USER_AGENT = f"imageable/{__version__}"
            provider = ctx.providers
            for part in basemap_source.split("."):
                provider = provider[part]
            if basemap_api_key is not None:
                provider = provider(key=basemap_api_key)
                if "{key}" not in provider["url"]:
                    joiner = "&" if "?" in provider["url"] else "?"
                    provider["url"] = f"{provider['url']}{joiner}key={{key}}"
            ctx.add_basemap(ax, source=provider, attribution=None if basemap_attribution else False)
        except (OSError, KeyError, ValueError, TypeError) as e:
            logging.warning("basemap failed: %s", e)

    if base_to_plot is not None:
        base_to_plot.plot(ax=ax, color=base_color, edgecolor="none", alpha=base_alpha)

    if column not in plot_gdf.columns:
        msg = f"Column '{column}' not found in GeoDataFrame."
        raise ValueError(msg)

    values = np.asarray(plot_gdf[column], dtype=float)
    valid_mask = ~np.isnan(values)
    valid_gdf = plot_gdf.loc[valid_mask].copy()
    valid_values = values[valid_mask]

    if len(valid_values) == 0:
        msg = f"Column '{column}' has no valid numeric values to plot."
        raise ValueError(msg)

    if min_quantile is not None and not (0.0 <= min_quantile <= 1.0):
        msg = "`min_quantile` must be between 0 and 1."
        raise ValueError(msg)
    if max_quantile is not None and not (0.0 <= max_quantile <= 1.0):
        msg = "`max_quantile` must be between 0 and 1."
        raise ValueError(msg)
    if min_quantile is not None and max_quantile is not None and min_quantile > max_quantile:
        msg = "`min_quantile` cannot be greater than `max_quantile`."
        raise ValueError(msg)

    qmin = 0.0 if min_quantile is None else min_quantile
    qmax = 1.0 if max_quantile is None else max_quantile
    vmin = float(np.quantile(valid_values, qmin))
    vmax = float(np.quantile(valid_values, qmax))
    if vmax <= vmin:
        vmin = float(np.min(valid_values))
        vmax = float(np.max(valid_values))
        if vmax <= vmin:
            vmax = vmin + 1e-12

    norm = Normalize(vmin=vmin, vmax=vmax)

    valid_gdf.plot(
        ax=ax,
        column=column,
        cmap=cmap,
        edgecolor="none",
        legend=False,
        vmin=vmin,
        vmax=vmax,
    )

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    if colorbar_orientation == "horizontal":
        cbar = ax.figure.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02)
    else:
        cbar = ax.figure.colorbar(sm, ax=ax, orientation="vertical", fraction=0.03, pad=0.02)
    cbar_label = colorbar_label if colorbar_label is not None else column
    cbar.set_label(cbar_label, fontsize=colorbar_fontsize)
    cbar.ax.tick_params(labelsize=max(8, colorbar_fontsize - 2))

    ax.set_axis_off()

    if title:
        ax.set_title(title, fontsize=title_fontsize, y=title_y)

    if subtitle is not None:
        ax.text(
            0.5,
            subtitle_y,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=subtitle_fontsize,
            family="monospace",
            color="#000000",
        )

    if created_ax and colorbar_orientation == "vertical":
        ax.figure.subplots_adjust(right=0.88)

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=dpi)
