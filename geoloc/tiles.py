import io
import logging
import time
from pathlib import Path

import requests
from PIL import Image

from .config import TILE_SOURCES
from .geo import AOI, aoi_to_tile_range, tile_to_latlon_bounds

log = logging.getLogger(__name__)
USER_AGENT = "drone-geoloc/0.1 (research; contact=local)"


def tile_url(source: str, tile_url_template: str | None, z: int, x: int, y: int) -> str:
    template = tile_url_template or TILE_SOURCES.get(source)
    if not template:
        raise ValueError(f"Unknown tile source '{source}'. Provide --tile-url or use one of {list(TILE_SOURCES)}")
    return template.format(z=z, x=x, y=y, s="a")


def fetch_tile(session: requests.Session, url: str, retries: int = 3, timeout: float = 20.0) -> Image.Image:
    last = None
    for i in range(retries):
        try:
            r = session.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            return img
        except Exception as e:
            last = e
            time.sleep(0.5 * (i + 1))
    raise RuntimeError(f"Failed to fetch tile {url}: {last}")


def download_aoi_tiles(
    aoi: AOI,
    zoom: int,
    out_dir: Path,
    source: str = "esri",
    tile_url_template: str | None = None,
    max_tiles: int = 400,
    force: bool = False,
    delay: float = 0.05,
) -> list[dict]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xmin, ymin, xmax, ymax = aoi_to_tile_range(aoi, zoom)
    total = (xmax - xmin + 1) * (ymax - ymin + 1)
    if total > max_tiles:
        raise ValueError(
            f"AOI requires {total} tiles at z{zoom} (max {max_tiles}). "
            f"Shrink AOI/radius, lower --zoom, or raise --max-tiles."
        )
    session = requests.Session()
    records = []
    downloaded = 0
    cached = 0
    for x in range(xmin, xmax + 1):
        for y in range(ymin, ymax + 1):
            path = out_dir / f"z{zoom}_x{x}_y{y}.png"
            url = tile_url(source, tile_url_template, zoom, x, y)
            if not path.exists() or force:
                img = fetch_tile(session, url)
                img.save(path)
                downloaded += 1
                if downloaded % 50 == 0 or downloaded == total:
                    log.info("tile download progress | %d/%d (downloaded=%d cached=%d)", downloaded + cached, total, downloaded, cached)
                time.sleep(delay)
            else:
                cached += 1
            lat_min, lon_min, lat_max, lon_max = tile_to_latlon_bounds(x, y, zoom)
            records.append(
                {
                    "z": zoom,
                    "x": x,
                    "y": y,
                    "path": str(path),
                    "url": url,
                    "lat_min": lat_min,
                    "lon_min": lon_min,
                    "lat_max": lat_max,
                    "lon_max": lon_max,
                }
            )
    log.info("tiles done | total=%d downloaded=%d cached=%d out=%s", total, downloaded, cached, out_dir)
    return records
