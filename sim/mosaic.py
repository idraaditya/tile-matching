from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from geoloc.geo import meters_per_pixel

TILE_RE = re.compile(r"z(\d+)_x(\d+)_y(\d+)\.png$")


@dataclass
class Mosaic:
    image: np.ndarray
    tile_x0: int
    tile_y0: int
    zoom: int
    tile_size: int
    present_tiles: set
    tiles_dir: Path

    @property
    def nx(self) -> int:
        return self.image.shape[1] // self.tile_size

    @property
    def ny(self) -> int:
        return self.image.shape[0] // self.tile_size

    def latlon_to_mosaic_px(self, lat: float, lon: float) -> tuple[float, float]:
        n = 2.0 ** self.zoom
        ts = self.tile_size
        gx = (lon + 180.0) / 360.0 * n * ts
        gy = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n * ts
        return gx - self.tile_x0 * ts, gy - self.tile_y0 * ts

    def mosaic_px_to_latlon(self, mx: float, my: float) -> tuple[float, float]:
        n = 2.0 ** self.zoom
        ts = self.tile_size
        gx = self.tile_x0 * ts + mx
        gy = self.tile_y0 * ts + my
        lon = gx / (n * ts) * 360.0 - 180.0
        lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * gy / (n * ts)))))
        return lat, lon

    def gsd_m(self, lat: float) -> float:
        return meters_per_pixel(lat, self.zoom)

    def safe_radius_m(self, lat: float, max_footprint_m: float) -> float:
        half_mosaic_m = min(self.image.shape[0], self.image.shape[1]) / 2.0 * self.gsd_m(lat)
        return max(20.0, half_mosaic_m - max_footprint_m * 0.85)


def load_mosaic(tiles_dir: str | Path, zoom: int, tile_size: int = 256) -> Mosaic:
    tiles_dir = Path(tiles_dir)
    coords = []
    for p in tiles_dir.glob("z*_x*_y*.png"):
        m = TILE_RE.search(p.name)
        if not m:
            continue
        z, x, y = map(int, m.groups())
        if z == zoom:
            coords.append((x, y, p))
    if not coords:
        raise RuntimeError(f"No z{zoom} tiles found in {tiles_dir}. Run build-index first.")

    x0 = min(c[0] for c in coords)
    x1 = max(c[0] for c in coords)
    y0 = min(c[1] for c in coords)
    y1 = max(c[1] for c in coords)
    h = (y1 - y0 + 1) * tile_size
    w = (x1 - x0 + 1) * tile_size
    image = np.zeros((h, w, 3), dtype=np.uint8)
    present = set()
    for x, y, p in coords:
        tile = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if tile is None:
            continue
        if tile.shape[0] != tile_size or tile.shape[1] != tile_size:
            tile = cv2.resize(tile, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        image[(y - y0) * tile_size : (y - y0 + 1) * tile_size, (x - x0) * tile_size : (x - x0 + 1) * tile_size] = tile
        present.add((x, y))
    return Mosaic(
        image=image,
        tile_x0=x0,
        tile_y0=y0,
        zoom=zoom,
        tile_size=tile_size,
        present_tiles=present,
        tiles_dir=tiles_dir,
    )
