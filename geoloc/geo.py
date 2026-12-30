import math
from dataclasses import dataclass

EARTH_R = 6378137.0
MAX_LAT = 85.05112878


def clamp_lat(lat: float) -> float:
    return max(-MAX_LAT, min(MAX_LAT, lat))


def latlon_to_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    lat = clamp_lat(lat)
    n = 2 ** zoom
    xtile = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return max(0, min(n - 1, xtile)), max(0, min(n - 1, ytile))


def latlon_to_pixel_in_tile(lat: float, lon: float, zoom: int, tile_size: int = 256) -> tuple[int, int, int, int]:
    lat = clamp_lat(lat)
    n = 2 ** zoom
    x = (lon + 180.0) / 360.0 * n * tile_size
    lat_rad = math.radians(lat)
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n * tile_size
    xtile = int(x // tile_size)
    ytile = int(y // tile_size)
    px = int(x - xtile * tile_size)
    py = int(y - ytile * tile_size)
    xtile = max(0, min(n - 1, xtile))
    ytile = max(0, min(n - 1, ytile))
    px = max(0, min(tile_size - 1, px))
    py = max(0, min(tile_size - 1, py))
    return xtile, ytile, px, py


def tile_to_latlon_bounds(x: int, y: int, zoom: int) -> tuple[float, float, float, float]:
    n = 2.0 ** zoom
    lon_min = x / n * 360.0 - 180.0
    lon_max = (x + 1) / n * 360.0 - 180.0

    def merc_to_lat(yy: float) -> float:
        lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * yy / n)))
        return math.degrees(lat_rad)

    lat_max = merc_to_lat(y)
    lat_min = merc_to_lat(y + 1)
    return lat_min, lon_min, lat_max, lon_max


def pixel_in_tile_to_latlon(x: int, y: int, px: float, py: float, zoom: int, tile_size: int = 256) -> tuple[float, float]:
    n = 2.0 ** zoom
    gx = x * tile_size + px
    gy = y * tile_size + py
    lon = gx / (n * tile_size) * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * gy / (n * tile_size))))
    lat = math.degrees(lat_rad)
    return lat, lon


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    rlat1, rlat2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_R * math.asin(min(1.0, math.sqrt(a)))


def destination_latlon(lat: float, lon: float, bearing_deg: float, distance_m: float) -> tuple[float, float]:
    br = math.radians(bearing_deg)
    lat1 = math.radians(lat)
    lon1 = math.radians(lon)
    dr = distance_m / EARTH_R
    lat2 = math.asin(math.sin(lat1) * math.cos(dr) + math.cos(lat1) * math.sin(dr) * math.cos(br))
    lon2 = lon1 + math.atan2(math.sin(br) * math.sin(dr) * math.cos(lat1), math.cos(dr) - math.sin(lat1) * math.sin(lat2))
    return math.degrees(lat2), (math.degrees(lon2) + 540) % 360 - 180


@dataclass
class AOI:
    min_lat: float
    min_lon: float
    max_lat: float
    max_lon: float

    @staticmethod
    def from_center_radius(center_lat: float, center_lon: float, radius_m: float) -> "AOI":
        north, _ = destination_latlon(center_lat, center_lon, 0, radius_m)
        south, _ = destination_latlon(center_lat, center_lon, 180, radius_m)
        _, east = destination_latlon(center_lat, center_lon, 90, radius_m)
        _, west = destination_latlon(center_lat, center_lon, 270, radius_m)
        return AOI(min_lat=south, min_lon=west, max_lat=north, max_lon=east)

    @staticmethod
    def from_bbox(min_lat: float, min_lon: float, max_lat: float, max_lon: float) -> "AOI":
        if min_lat > max_lat:
            min_lat, max_lat = max_lat, min_lat
        if min_lon > max_lon:
            min_lon, max_lon = max_lon, min_lon
        return AOI(min_lat=min_lat, min_lon=min_lon, max_lat=max_lat, max_lon=max_lon)

    def contains(self, lat: float, lon: float) -> bool:
        return self.min_lat <= lat <= self.max_lat and self.min_lon <= lon <= self.max_lon

    def center(self) -> tuple[float, float]:
        return (self.min_lat + self.max_lat) / 2, (self.min_lon + self.max_lon) / 2


def aoi_to_tile_range(aoi: AOI, zoom: int) -> tuple[int, int, int, int]:
    x1, y1 = latlon_to_tile(aoi.max_lat, aoi.min_lon, zoom)  # NW
    x2, y2 = latlon_to_tile(aoi.min_lat, aoi.max_lon, zoom)  # SE
    xmin, xmax = min(x1, x2), max(x1, x2)
    ymin, ymax = min(y1, y2), max(y1, y2)
    return xmin, ymin, xmax, ymax


def meters_per_pixel(lat: float, zoom: int) -> float:
    return 156543.03392 * math.cos(math.radians(lat)) / (2 ** zoom)
