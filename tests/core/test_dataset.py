"""Tests for core.dataset module - high-level dataset extraction API."""

from unittest.mock import patch

import numpy as np
import pytest
from shapely.geometry import Polygon

from imageable._extraction.building import BuildingProperties
from imageable.core.dataset import get_dataset


@pytest.fixture
def simple_polygon():
    """Create a simple rectangular polygon for testing."""
    return Polygon([(0, 0), (10, 0), (10, 20), (0, 20)])


class TestGetDataset:
    """Tests for the get_dataset function."""

    @patch("imageable.core.dataset.get_building_data_from_gdf")
    def test_returns_building_properties(self, mock_get_building_data, simple_polygon):
        """Test that get_dataset returns BuildingProperties."""
        mock_props = BuildingProperties(building_id="test")
        mock_props.projected_area = 100.0
        mock_get_building_data.return_value = [mock_props.to_dict()]

        result = get_dataset("api_key", simple_polygon)

        assert isinstance(result, BuildingProperties)
        assert result.projected_area == 100.0

    @patch("imageable.core.dataset.get_building_data_from_gdf")
    def test_passes_parameters_correctly(self, mock_get_building_data, simple_polygon):
        """Test that the footprint, the key and the parameters are passed to the function that downloads the image."""
        mock_get_building_data.return_value = [BuildingProperties().to_dict()]

        get_dataset(
            "test_key",
            simple_polygon,
            neighbor_radius=200.0,
            crs=3857,
            verbose=True,
        )

        mock_get_building_data.assert_called_once()
        gdf, key = mock_get_building_data.call_args[0]
        call_kwargs = mock_get_building_data.call_args[1]
        assert gdf.geometry.tolist() == [simple_polygon]
        assert gdf.crs.to_epsg() == 3857
        assert key == "test_key"
        assert call_kwargs["neighbor_radius"] == 200.0
        assert call_kwargs["verbose"] is True

    @patch("imageable.core.dataset.extract_building_properties")
    def test_single_building_mode(self, mock_extract, simple_polygon):
        """Test that all_buildings is empty for single building mode, and that the key is not the building ID."""
        mock_extract.return_value = BuildingProperties()

        get_dataset("key", simple_polygon, image=np.zeros((100, 100, 3), dtype=np.uint8))

        call_kwargs = mock_extract.call_args[1]
        assert call_kwargs["all_buildings"] == []
        assert call_kwargs["building_id"] == "building_0"

    @patch("imageable.core.dataset.extract_building_properties")
    def test_passes_image_if_provided(self, mock_extract, simple_polygon):
        """Test that pre-fetched image is passed through."""
        mock_extract.return_value = BuildingProperties()
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)

        get_dataset("key", simple_polygon, image=test_image)

        call_kwargs = mock_extract.call_args[1]
        assert call_kwargs["street_view_image"] is test_image


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
