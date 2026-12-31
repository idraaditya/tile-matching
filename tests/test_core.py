import numpy as np
import pytest

from geoloc.cli import _parse_time
from geoloc.geo import haversine_m, latlon_to_tile, pixel_in_tile_to_latlon, tile_to_latlon_bounds
from geoloc.matcher import carve_query_crops, crop_sizes_for_frame


def test_parse_time_formats():
    assert _parse_time("90") == 90.0
    assert _parse_time("90.5") == 90.5
    assert _parse_time("1:30") == 90.0
    assert _parse_time("1:02:03") == 3723.0


def test_parse_time_rejects_bad():
    with pytest.raises(SystemExit):
        _parse_time("nope")


def test_crop_sizes_for_frame_profiles_and_nearest():
    assert crop_sizes_for_frame(720, 1280) == (192, 256, 384, 512)
    assert crop_sizes_for_frame(1080, 1920) == (256, 384, 512, 768)
    assert crop_sizes_for_frame(2160, 3840) == (512, 768, 1024, 1536)
    assert crop_sizes_for_frame(900, 1600) == (256, 384, 512, 768)  # nearest to 1080p
    assert crop_sizes_for_frame(480, 640) == (192, 256, 384, 512)    # nearest to 720p


def test_carve_query_crops_uses_profile_and_keeps_full_frame():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    crops = carve_query_crops(frame, crop_sizes=None, stride_ratio=0.5, max_crops=48)
    scales = {c["scale"] for c in crops}
    assert "full" in scales
    assert "center_256" in scales and "center_768" in scales
    assert 256 in scales
    assert 1024 not in scales and "center_1024" not in scales


def test_tile_pixel_roundtrip():
    lat, lon, z = 28.6139, 77.2090, 19
    x, y = latlon_to_tile(lat, lon, z)
    lat2, lon2 = pixel_in_tile_to_latlon(x, y, 128, 128, z)
    assert haversine_m(lat, lon, lat2, lon2) < 50.0
    min_lat, min_lon, max_lat, max_lon = tile_to_latlon_bounds(x, y, z)
    assert min_lat <= lat2 <= max_lat
    assert min_lon <= lon2 <= max_lon
