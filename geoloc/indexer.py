from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import faiss
import numpy as np
from tqdm import tqdm

from .embedder import Embedder
from .geo import AOI, pixel_in_tile_to_latlon
from .tiles import download_aoi_tiles

log = logging.getLogger(__name__)


def _carve_patches(img: np.ndarray, patch_sizes: tuple[int, ...], stride: int) -> list[dict]:
    h, w = img.shape[:2]
    patches = []
    for ps in patch_sizes:
        if ps > max(h, w):
            continue
        y = 0
        while y < h:
            x = 0
            while x < w:
                x2 = min(w, x + ps)
                y2 = min(h, y + ps)
                x1 = max(0, x2 - ps)
                y1 = max(0, y2 - ps)
                crop = img[y1:y2, x1:x2]
                if crop.shape[0] < ps // 2 or crop.shape[1] < ps // 2:
                    pass
                else:
                    patches.append({"px": x1, "py": y1, "pw": crop.shape[1], "ph": crop.shape[0], "crop": crop})
                if x2 >= w:
                    break
                x += stride
            if y2 >= h:
                break
            y += stride
    # dedupe by geometry
    seen = set()
    uniq = []
    for p in patches:
        k = (p["px"], p["py"], p["pw"], p["ph"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(p)
    return uniq


def _rotated_patch(img: np.ndarray, px: int, py: int, pw: int, ph: int, deg: float) -> np.ndarray:
    """Patch rotated `deg` about its center, sampled from a padded window of the tile.

    Corners of the rotated patch fall outside the original square; padding the
    source window by one patch size on each side (clamped to tile bounds) means
    those corners contain real adjacent imagery instead of fill.
    """
    if deg % 360.0 == 0.0:
        return img[py : py + ph, px : px + pw]
    m = max(pw, ph)
    x0, y0 = max(0, px - m), max(0, py - m)
    x1, y1 = min(img.shape[1], px + pw + m), min(img.shape[0], py + ph + m)
    window = img[y0:y1, x0:x1]
    cx, cy = px + pw / 2.0 - x0, py + ph / 2.0 - y0
    M = cv2.getRotationMatrix2D((cx, cy), deg, 1.0)
    return cv2.warpAffine(
        window,
        M,
        (pw, ph),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def build_index(
    aoi: AOI,
    out_dir: str | Path,
    zoom: int = 18,
    source: str = "esri",
    tile_url_template: str | None = None,
    patch_sizes: tuple[int, ...] = (128, 256),
    patch_stride: int = 64,
    embed_model: str = "mobilenet_v3_small",
    embed_batch: int = 16,
    max_tiles: int = 400,
    force_download: bool = False,
    rotation_steps: int = 1,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tiles_dir = out / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    log.info("AOI | lat[%.6f, %.6f] lon[%.6f, %.6f] zoom=%s source=%s", aoi.min_lat, aoi.max_lat, aoi.min_lon, aoi.max_lon, zoom, source)
    tile_records = download_aoi_tiles(
        aoi=aoi,
        zoom=zoom,
        out_dir=tiles_dir,
        source=source,
        tile_url_template=tile_url_template,
        max_tiles=max_tiles,
        force=force_download,
    )
    log.info("tiles ready | count=%d dir=%s", len(tile_records), tiles_dir)

    embedder = Embedder(model_name=embed_model, batch_size=embed_batch)
    log.info("embedder ready | model=%s backend=%s dim=%s batch=%s", embedder.model_name, embedder._backend, embedder.dim, embed_batch)

    if rotation_steps < 1:
        raise ValueError("rotation_steps must be >= 1")
    rot_angles = [i * 360.0 / rotation_steps for i in range(rotation_steps)]

    metadata = []
    vectors = []
    patch_id = 0
    batch_imgs = []
    batch_meta = []

    def flush():
        nonlocal batch_imgs, batch_meta, vectors
        if not batch_imgs:
            return
        vecs = embedder.embed_bgr(batch_imgs)
        vectors.append(vecs)
        metadata.extend(batch_meta)
        batch_imgs = []
        batch_meta = []

    if not tile_records:
        raise RuntimeError("No tiles downloaded. Check AOI/zoom/source.")

    # Stitch tiles into an AOI mosaic so patches and rotations span tile boundaries
    # cleanly instead of being clipped or reflected at 256x256 tile edges.
    tile_imgs: dict[tuple[int, int], np.ndarray] = {}
    tile_paths: dict[tuple[int, int], str] = {}
    tile_size = None
    for rec in tile_records:
        img = cv2.imread(rec["path"], cv2.IMREAD_COLOR)
        if img is None:
            log.warning("cannot read tile image: %s", rec["path"])
            continue
        if tile_size is None:
            tile_size = img.shape[1]
        tile_imgs[(rec["x"], rec["y"])] = img
        tile_paths[(rec["x"], rec["y"])] = rec["path"]

    if not tile_imgs or tile_size is None:
        raise RuntimeError("No readable tiles. Check AOI/zoom/source.")

    xmin = min(x for x, _ in tile_imgs)
    xmax = max(x for x, _ in tile_imgs)
    ymin = min(y for _, y in tile_imgs)
    ymax = max(y for _, y in tile_imgs)
    grid_w = xmax - xmin + 1
    grid_h = ymax - ymin + 1
    mosaic = np.zeros((grid_h * tile_size, grid_w * tile_size, 3), dtype=np.uint8)
    valid_tiles = np.zeros((grid_h, grid_w), dtype=bool)
    for (tx, ty), img in tile_imgs.items():
        gx, gy = tx - xmin, ty - ymin
        mosaic[gy * tile_size : (gy + 1) * tile_size, gx * tile_size : (gx + 1) * tile_size] = img
        valid_tiles[gy, gx] = True

    patches = _carve_patches(mosaic, patch_sizes=patch_sizes, stride=patch_stride)
    log.info("mosaic built | size=%dx%d tiles=%d/%d patch_candidates=%d rotations=%d", mosaic.shape[1], mosaic.shape[0], len(tile_imgs), grid_w*grid_h, len(patches), rotation_steps)
    for p in tqdm(patches, desc="indexing patches"):
        mx, my, pw, ph = p["px"], p["py"], p["pw"], p["ph"]
        gx0, gy0 = mx // tile_size, my // tile_size
        gx1, gy1 = (mx + pw - 1) // tile_size, (my + ph - 1) // tile_size
        if not valid_tiles[gy0 : gy1 + 1, gx0 : gx1 + 1].all():
            continue

        cx_m = mx + pw / 2.0
        cy_m = my + ph / 2.0
        cx_tile = xmin + int(cx_m // tile_size)
        cy_tile = ymin + int(cy_m // tile_size)
        if (cx_tile, cy_tile) not in tile_paths:
            cx_tile, cy_tile = xmin + gx0, ymin + gy0

        px_in_tile = int(mx - (cx_tile - xmin) * tile_size)
        py_in_tile = int(my - (cy_tile - ymin) * tile_size)
        lat, lon = pixel_in_tile_to_latlon(
            cx_tile,
            cy_tile,
            px_in_tile + pw / 2.0,
            py_in_tile + ph / 2.0,
            zoom,
            tile_size=tile_size,
        )
        for deg in rot_angles:
            meta = {
                "patch_id": patch_id,
                "tile_x": cx_tile,
                "tile_y": cy_tile,
                "z": zoom,
                "px": px_in_tile,
                "py": py_in_tile,
                "pw": pw,
                "ph": ph,
                "lat": lat,
                "lon": lon,
                "tile_path": tile_paths[(cx_tile, cy_tile)],
                "rot_deg": deg,
            }
            batch_imgs.append(_rotated_patch(mosaic, mx, my, pw, ph, deg))
            batch_meta.append(meta)
        patch_id += 1
        if len(batch_imgs) >= embed_batch:
            flush()
    flush()

    if not vectors:
        raise RuntimeError("No patches indexed. Check AOI/zoom/source.")

    mat = np.vstack(vectors).astype(np.float32)
    faiss.normalize_L2(mat)
    index = faiss.IndexFlatIP(mat.shape[1])
    index.add(mat)

    faiss_path = out / "index.faiss"
    meta_path = out / "metadata.jsonl"
    config_path = out / "config.json"
    faiss.write_index(index, str(faiss_path))
    with open(meta_path, "w", encoding="utf-8") as f:
        for m in metadata:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    config = {
        "aoi": asdict(aoi),
        "zoom": zoom,
        "source": source,
        "tile_url": tile_url_template,
        "patch_sizes": list(patch_sizes),
        "patch_stride": patch_stride,
        "embed_model": embedder.model_name,
        "embed_backend": embedder._backend,
        "dim": int(mat.shape[1]),
        "num_tiles": len(tile_records),
        "num_patches": len(metadata),
        "rotation_steps": rotation_steps,
        "tiles_dir": str(tiles_dir),
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    dt = time.perf_counter() - t0
    size_mb = faiss_path.stat().st_size / (1024 * 1024) if faiss_path.exists() else 0.0
    log.info("index saved | patches=%d vectors=%d dim=%d size=%.1fMB time=%.1fs", len(metadata), int(mat.shape[0]), int(mat.shape[1]), size_mb, dt)
    log.info("artifacts | index=%s meta=%s config=%s", faiss_path, meta_path, config_path)
    return config


def load_index(index_dir: str | Path):
    out = Path(index_dir)
    index = faiss.read_index(str(out / "index.faiss"))
    metadata = []
    with open(out / "metadata.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                metadata.append(json.loads(line))
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    return index, metadata, config
