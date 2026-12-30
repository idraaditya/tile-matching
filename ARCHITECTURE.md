# Architecture Guide — Drone Geolocation with FAISS

This document describes the complete design, data flow, algorithms, coordinate math, module contracts, performance model, and extension points of the `geoloc` package in `/home/adi/IDR/FAISS`.

For installation, commands, and tuning, see [README.md](README.md).

---

## 1. Purpose and design constraints

**Problem:** Given video from a downward-facing drone camera (50–100 m altitude) flying inside a known geographic area, estimate the drone's WGS84 `(lat, lon)` at ~5-second intervals using visual similarity against open satellite/orthophoto imagery, on a CPU-only machine, with <50 m typical error (hard ceiling <100 m).

**Constraints that shaped the design:**

| Constraint | Design consequence |
|---|---|
| CPU only, 5 s cadence (no real-time need) | Small CNN (MobileNetV3-Small), exact brute-force FAISS `IndexFlatIP` instead of IVF/HNSW approximate indexes, no GPU code paths. |
| 1080p frames, variable ground footprint | Multi-scale overlapping query crop carving (full frame + grid + center crops) rather than single whole-frame embedding. |
| Georeferenced output | Every reference patch carries exact `(lat, lon)` derived from WebMercator tile/pixel geometry; a match is a coordinate lookup, not learned regression. |
| <50 m accuracy target | Two-stage pipeline: coarse global-appearance retrieval (FAISS) + fine geometric verification (SIFT/ORB + RANSAC homography) for meter-level fixes. |
| Bounded, offline reference data | AOI specified as center+radius or bbox; tile download guarded by `--max-tiles`; tiles cached locally to allow repeated indexing without re-downloading. |
| Two input modes (MP4 / live) | Single `cv2.VideoCapture` ingestion abstraction; both modes feed the identical frame-processing pipeline. |
| Traceable outputs | CSV + GeoJSON with timestamp, confidence, estimated error, method, and `match_patch_id` linking back to `metadata.jsonl`. |

**Non-goals:** global (worldwide) search, oblique/tilted camera geometry, GPS/IMU sensor fusion, real-time (>5 Hz) tracking, object detection.

---

## 2. High-level architecture

The system has two phases connected by persisted artifacts on disk.

```mermaid
flowchart TD
    subgraph OFFLINE["Phase 1 — build-index (offline, once per AOI)"]
        A["AOI: --center-lat/lon/radius-m OR --bbox"] --> B["geo.py: aoi_to_tile_range"]
        B --> C["tiles.py: download_aoi_tiles (XYZ, cached)"]
        C --> D["tiles/*.png + tile geo bounds"]
        D --> E["indexer.py: _carve_patches (overlapping 128/256 px)"]
        E --> F["geo.py: pixel_in_tile_to_latlon → patch center"]
        F --> G["embedder.py: Embedder.embed_bgr (CNN, L2-normalized)"]
        G --> H["faiss.IndexFlatIP + faiss.normalize_L2"]
        H --> I["data/index/index.faiss"]
        E --> J["data/index/metadata.jsonl (patch_id → lat,lon,tile,px)"]
        A --> K["data/index/config.json"]
    end

    subgraph ONLINE["Phase 2 — locate (per video / live feed)"]
        L["--source MP4 / RTSP / camera"] --> M["video.py: iter_video_frames (interval sampling)"]
        M --> N["matcher.py: carve_query_crops (1080p → multi-scale crops)"]
        I --> P["matcher.py: locate_frame (FAISS top-k)"]
        J --> P
        N --> G2["embedder.py: embed crops"]
        G2 --> P
        P --> Q["softmax weighting + geo clustering → (lat,lon,confidence_m)"]
        Q --> R["refine.py: refine_with_orb (SIFT/ORB + RANSAC)"]
        J --> R
        D --> R
        R --> S["cli.py: status vs --max-error-m"]
        S --> T["io_out.py: track.csv (flushed) + track.geojson"]
    end
```

**Data flow summary:**
```
AOI ──► tile coordinates ──► downloaded tiles ──► reference patches ──► embeddings ──► FAISS index
                                    │                     │
                                    │                     └──► metadata.jsonl (patch → lat/lon)
                                    └───────────────┐
video ──► sampled frames ──► carved crops ──► embeddings ──► FAISS search ──► geo vote ──► geometric refine ──► CSV/GeoJSON
```

### Module dependency graph

```
cli.py
 ├── config.py                 (defaults, TILE_SOURCES)
 ├── geo.py                    (AOI, WebMercator, haversine)
 ├── indexer.py
 │    ├── tiles.py ──► geo.py, config.py
 │    ├── embedder.py
 │    └── geo.py
 ├── video.py                  (cv2)
 ├── matcher.py
 │    ├── embedder.py
 │    └── geo.py
 ├── refine.py ──► geo.py
 └── io_out.py                 (csv, json)

__main__.py ──► cli.main()
```

No circular dependencies; `geo.py` and `config.py` are leaf modules.

---

## 3. Coordinate system and georeferencing (`geoloc/geo.py`)

### 3.1 WebMercator slippy tiles
Reference imagery is addressed by XYZ tiles `(z, x, y)`, with `x` increasing east and `y` increasing south, `n = 2^z` tiles per axis. Latitude is clamped to ±85.05112878° (WebMercator domain).

- **Lat/Lon → tile:** `latlon_to_tile(lat, lon, z)` (geo.py:12)
  - `x = floor((lon + 180)/360 · n)`
  - `y = floor((1 - asinh(tan(lat_rad))/π)/2 · n)`
- **Lat/Lon → tile + pixel:** `latlon_to_pixel_in_tile(lat, lon, z, tile_size)` (geo.py:21) — global pixel coordinate `gx = (lon+180)/360 · n · tile_size`, `gy = (1 - asinh(tan lat)/π)/2 · n · tile_size`; tile = `floor(g/tile_size)`, offset = `g mod tile_size`.
- **Tile → geographic bounds:** `tile_to_latlon_bounds(x, y, z)` (geo.py:38) — inverse of the above; returns `(lat_min, lon_min, lat_max, lon_max)`.
- **Tile + pixel → Lat/Lon:** `pixel_in_tile_to_latlon(x, y, px, py, z, tile_size)` (geo.py:52)
  - `lon = (x·tile_size + px)/(n·tile_size) · 360 - 180`
  - `lat = degrees(atan(sinh(π · (1 - 2·(y·tile_size + py)/(n·tile_size)))))`

This is the core georeferencing invariant: **every index vector is tied to a specific `(tile_x, tile_y, px, py, z)` → `(lat, lon)`**, so a retrieval hit is directly convertible into a world coordinate.

### 3.2 Distances and AOI
- `haversine_m(lat1, lon1, lat2, lon2)` (geo.py:62): great-circle distance on `R = 6378137.0 m` (WGS84 semi-major axis). Used for clustering radius, candidate spread, and sanity checks.
- `destination_latlon(lat, lon, bearing, distance_m)` (geo.py:70): spherical direct geodesic; used by `AOI.from_center_radius` to walk 0/90/180/270° for `radius_m` to produce the enclosing box.
- `AOI` dataclass (geo.py:80): `min_lat, min_lon, max_lat, max_lon`, with `from_center_radius`, `from_bbox`, `contains`, `center`.
- `aoi_to_tile_range(aoi, z)` (geo.py:110): NW tile from `(max_lat, min_lon)` and SE tile from `(min_lat, max_lon)` → `(xmin, ymin, xmax, ymax)` inclusive.
- `meters_per_pixel(lat, z)` (geo.py:118): `156543.03392 · cos(lat) / 2^z` — used for resolution reasoning (not in the hot path).

### 3.3 Precision notes
- Outputs are rounded to 7 decimal degrees (~1 cm at the equator) in CSV/GeoJSON, far finer than the achievable ~5–50 m accuracy; rounding is not the limiting factor.
- Tiles are assumed to be standard 256×256 XYZ images. `pixel_in_tile_to_latlon` uses the actual loaded image width (`tile_size=ref.shape[1]`) during refinement so non-256 px tiles still georeference correctly.

---

## 4. Offline indexing pipeline

### 4.1 Tile acquisition (`geoloc/tiles.py`)
- `TILE_SOURCES` in `config.py:3` defines `esri` and `osm` URL templates with `{z}/{x}/{y}` placeholders (`{s}` also filled).
- `tile_url(source, template, z, x, y)` (tiles.py:14) resolves the template or raises on unknown source.
- `fetch_tile(session, url, retries=3, timeout=20)` (tiles.py:21) uses `requests.Session`, a descriptive `User-Agent`, exponential-ish backoff `0.5·(i+1)` s, and converts responses to RGB `PIL.Image`.
- `download_aoi_tiles(...)` (tiles.py:35):
  1. Calls `aoi_to_tile_range`, computes `total = (xmax-xmin+1)·(ymax-ymin+1)`.
  2. Enforces `total <= max_tiles` (default 400) — prevents accidental massive downloads.
  3. Iterates `x`, `y`; writes `<out>/tiles/z{z}_x{x}_y{y}.png`; skips existing files unless `force=True`; throttles with `delay=0.05 s` between requests.
  4. Returns records containing `z, x, y, path, url, lat_min, lon_min, lat_max, lon_max`.

### 4.2 Reference patch carving (`geoloc/indexer.py`)
`build_index` first stitches all downloaded tiles into a single AOI mosaic (`grid_h·tile_size × grid_w·tile_size`) and tracks a `valid_tiles` mask. `_carve_patches(mosaic, patch_sizes, stride)` then slides square windows of each size in `patch_sizes` (default `(128, 256)`) with step `stride` (default `64`), anchored to the bottom-right edges so boundary regions are covered. Patches smaller than half the requested size or touching missing tiles are dropped; patches are deduplicated by `(px, py, pw, ph)`.

**Why stitch + overlap:** stitching the AOI before carving ensures features straddling 256×256 tile seams appear intact in cross-tile patches, and overlapping strides center features inside neighboring patches for stronger global descriptor matches and denser georeferencing (patch center ≈ ±19 m at z19 for 128 px patches).

### 4.3 Rotation augmentation (`_rotated_patch`, indexer.py)
CNN global descriptors are not rotation-invariant, so a drone frame at arbitrary yaw would not match its north-up reference patch. Instead of rotating queries at locate time (tested: dilutes softmax clustering in repetitive areas), the **index** is rotation-augmented: each patch is embedded at `rotation_steps` evenly spaced angles (`0°, 360°/N, …`; default `N=8`).

- `_rotated_patch(mosaic, mx, my, pw, ph, deg)` extracts a window padded by one patch size on each side from the stitched mosaic (clamped to mosaic bounds), then `cv2.warpAffine` rotates about the patch center to output size `(pw, ph)` with `BORDER_REFLECT_101`. Sampling from the mosaic supplies real adjacent imagery across tile boundaries for rotated corners.
- All rotations of a patch share the same `patch_id`, `lat`, `lon`, and pixel box (`tile_x`, `tile_y` of the patch center's tile, with `px, py` relative to that tile) — `patch_id` is the dedup key at query time. Each metadata record adds `rot_deg`.

### 4.4 Geotagging and batching (`build_index`, indexer.py)
For each patch:
- center pixel `(px_in_tile + pw/2, py_in_tile + ph/2)` → `lat, lon = pixel_in_tile_to_latlon(cx_tile, cy_tile, ..., zoom, tile_size=tile_size)`.
- For each rotation angle: build a metadata record (`patch_id` shared across rotations, `tile_x`, `tile_y`, `z`, `px, py, pw, ph`, `lat, lon`, `tile_path`, `rot_deg`) and the rotated crop.
- Accumulate crops + metadata in batches of `--embed-batch`; `flush()` embeds and appends to `vectors`, extending `metadata` in the **same order**. **Order alignment between `metadata[i]` and FAISS vector `i` is a critical invariant.**

### 4.5 Embedding (`geoloc/embedder.py`)
`Embedder(model_name="mobilenet_v3_small", device="cpu", batch_size=16)`:

- **Torch backend (preferred):** loads pretrained `torchvision` weights (`MobileNet_V3_Small_Weights.DEFAULT` → 576-dim, or `ResNet18_Weights.DEFAULT` → 512-dim), replaces classifier/`fc` with `Identity` to get global pooled features, sets `eval()`, caps CPU threads at `min(4, affinity_count)`. Each BGR image → RGB → `Resize(224,224)` → ImageNet mean/std normalization → batched forward pass under `torch.inference_mode()` → numpy float32 → `l2_normalize`.
- **CV fallback:** if torch/torchvision import or weight loading fails, uses an 8×8×8 HSV color histogram + 8×8 grayscale thumbnail (padded/trimmed to 512 dims), L2-normalized. Lower accuracy, no external ML dependency.
- `l2_normalize(x)` (embedder.py:108) divides rows by their L2 norm (ε=1e-12).

### 4.6 FAISS index and persisted artifacts
- `mat = np.vstack(vectors).astype(np.float32)`; `faiss.normalize_L2(mat)` (defense in depth); `index = faiss.IndexFlatIP(D); index.add(mat)`. On unit vectors, inner product = cosine similarity; `IndexFlatIP` is exact (no quantization loss), and with ~10³–10⁴ patches on CPU this is fast enough for 5 s cadence.
- Written artifacts under `--out`:
  - `index.faiss` — `faiss.write_index`
  - `metadata.jsonl` — one JSON object per line, line index == FAISS id
  - `config.json` — `aoi`, `zoom`, `source`, `tile_url`, `patch_sizes`, `patch_stride`, `embed_model`, `embed_backend`, `dim`, `num_tiles`, `num_patches`, `rotation_steps`, `tiles_dir`
  - `tiles/` — cached tile PNGs (also used later by `refine.py`)
- `num_patches` counts **embeddings** (distinct patches × `rotation_steps`), so with the default `rotation_steps=8` a 640-patch AOI yields 5,120 vectors (~12 MB at 576-dim float32). Build time scales ~linearly with `rotation_steps` (~20 s vs ~3 s for 64 tiles); query time is unchanged.
- `load_index(index_dir)` (indexer.py:172) returns `(faiss_index, metadata_list, config_dict)`. Indexes built before rotation augmentation lack `rotation_steps`; consumers default it to `1`.

---

## 5. Online localization pipeline

### 5.1 Video ingestion (`geoloc/video.py`)
`iter_video_frames(source, interval_sec=5.0, max_frames=None, start_sec=0.0)` is a generator yielding `FrameSample(frame_idx, timestamp_s, image_bgr)`:
- `cv2.VideoCapture(source)` where source is a path (mp4), URL (RTSP/HTTP), or int camera index (converted in `cli.py` when `--source-type live` and the string is digits).
- Timestamp preference: `CAP_PROP_POS_MSEC / 1000` when >0, else `frame_idx / fps` (fps fallback 30.0).
- **Start offset (`start_sec`):** when >0, the capture is fast-forwarded with `cap.set(CAP_PROP_POS_MSEC, start_sec·1000)`. Because `get(POS_MSEC)` right after a seek can report the *previous* frame's time, `frame_idx` is not derived from that value; instead it is **anchored to the first frame actually read** (`frame_idx = round(t·fps)`), then incremented. If the seek does not land within `max(0.5, 2/fps)` s of the target (unsupported seek / VFR container), the code rewinds with `CAP_PROP_POS_FRAMES=0` and scans forward, skipping frames until `t >= start_sec` (decode-only, no embedding). Sampling then proceeds every `interval_sec` from the first frame at/after `start_sec`; `timestamp_s`/`frame_idx` stay absolute so results align with a full-video run.
- Samples frame 0 (when `start_sec=0`), then every frame where `t >= next_t`; `next_t` advances by `interval_sec` from the previous sample time. `max_frames` caps the number of yielded samples.
- Generators release the capture handle on exhaustion; `cli.py` wraps consumption in `try/finally` to always close the `ResultWriter`.

### 5.2 Query frame carving (`geoloc/matcher.py:24`)
`carve_query_crops(frame_bgr, crop_sizes, stride_ratio, max_crops)` produces a list of crop dicts `{crop, x, y, w, h, scale}`:
1. **Full frame** downscaled to 512×512 (`scale="full"`) — captures global context; matches a 256 px reference patch when the drone footprint ≈ one tile. No query-side rotations are needed because the index is rotation-augmented (§4.3).
2. **Sliding-window grid** for each size in `crop_sizes` (default `256, 384, 512, 768`) with `stride = max(32, int(cs · stride_ratio))`, plus bottom/right edge crops so no region is missed. Sizes larger than `min(h, w)` are skipped.
3. **Center crops** per size (`scale="center_{cs}"`) — the drone's nadir center is the most likely target for the reported coordinate.
4. Deduplicates by `(x, y, w, h)`. If count > `max_crops` (48), keeps `full` and all `center_*` crops first and uniformly subsamples the remaining grid crops to fill the budget.

Query-side rotation ensembles were tested and rejected: rotating crops at 45° steps produces high-scoring false candidates in repetitive areas that dilute the softmax-weighted clustering (worsening `full` median error ~56 m → ~89 m). Rotation is instead handled entirely on the reference side (§4.3).

**Why this works for 1080p at 50–100 m:** the drone's ground footprint varies with altitude and camera FOV; a single scale cannot cover all cases, and partial overlaps mean the matched satellite area may appear anywhere in the frame. Carving converts the frame into many patch-like queries.

### 5.3 Retrieval (`locate_frame`, matcher.py)
1. Batch-embed all crops with the **same `Embedder` used for indexing** (model choice is stored in `config.json` and enforced in `cli.py`). Normalize, then search deeper than `topk`: `search_k = min(index.ntotal, topk · index_rotations)` where `index_rotations = config["rotation_steps"]` (1 for legacy north-up indexes). With `topk=5`, `rotation_steps=8`, that is 40 neighbors per crop.
2. **Dedup per crop by `patch_id`:** a rotation-augmented index stores one vector per (patch, angle), so the raw top-40 is mostly rotated copies of the same few patches. For each crop keep only the highest-scoring angle per distinct patch, then retain the top `topk` (5) spatially distinct patches. This preserves the downstream invariant that each crop contributes a small set of *geographically diverse* candidates.
3. Flatten into `candidates`: `{score, lat, lon, patch_id, tile_path, meta, crop_index}`. `meta["rot_deg"]` records which reference angle won (informational — `refine.py` matches against the unrotated tile and SIFT is rotation-invariant).

### 5.4 Softmax-weighted geo clustering (`matcher.py:76-115`)
Raw CNN cosine scores are compressed (e.g., 0.70 vs 0.998); if treated linearly, dozens of mediocre sub-crop hits would outvote one excellent full-frame hit. Instead:
- `weight_c = exp((score_c - max_score) / T)` with **temperature `T = 0.04`** (≈0.998 → 1.0, 0.70 → ~5e-4). Effectively a sharp softmax over all candidates.
- Greedy clustering ordered by raw score: each candidate joins the first existing cluster whose centroid is within `vote_radius_m` (60 m), otherwise starts a new cluster. Each insertion recomputes:
  - weighted centroid: `lat = Σ(w·lat)/Σw`, `lon = Σ(w·lon)/Σw`
  - `score = Σ(weights in cluster) / Σ(all weights)` (evidence mass)
  - `best` = highest raw-score member
- Clusters sorted by evidence mass; the top cluster's weighted centroid is the FAISS-only location estimate.

### 5.5 Confidence and error estimate (`matcher.py:165-178`)
Let `best_score` = top candidate's raw cosine, `second_score` = top candidate of the second cluster, `mass` = best cluster's evidence fraction, `margin = max(0, best_score - second_score)`:
```
confidence = clip(0.5·best_score + 0.5·mass + 0.8·margin, 0, 1)
strong     = members with weight > 0.05 · max(weight over all candidates)
spread     = median(haversine(best_centroid, m.lat/m.lon) for m in strong)
confidence_m = max(10, spread + (1 - confidence)·80)
status     = "ok" if confidence >= min_confidence and confidence_m <= 100 else "low_confidence"
```
`confidence_m` is a heuristic estimate of positional error; `cli.py` later overrides status using `--max-error-m` (default 50 m).

`MatchResult` (matcher.py:12) carries `lat, lon, confidence, confidence_m, method, match_patch_id, status, candidates`. `candidates` holds up to `refine_topn` (default 3) distinct best-scoring candidates from different geo clusters, each with full `meta`, so rotation-tolerant geometric verification can try several spatially distinct hypotheses instead of only the top FAISS vote.

### 5.6 Geometric verification / refinement (`geoloc/refine.py`)
Global CNN embeddings localize coarsely; local-feature geometry pins down the exact pixel. `refine_with_orb(frame_bgr, match_meta, est_lat, est_lon, min_inliers=15)` (name retained for compatibility; tries SIFT first):

1. Stitch the 3×3 tile neighborhood around `(tile_x, tile_y)` via `_load_3x3_neighborhood(tile_path, tx, ty, z)` so cross-tile footprints are preserved.
2. Crop a padded reference window around the matched patch: `margin = max(pw, ph, tile_size)`, clamped to the 3×3 stitched neighborhood → `ref_crop`, with origin `(x1, y1)` in stitched pixels.
3. Resize `frame_bgr` **preserving aspect ratio** (`scale = min(ref_w / fw, ref_h / fh)`) so feature scales are comparable without squashing 16:9 frames into 1:1.
4. For `detector in ("sift", "orb")`:
   - `cv2.SIFT_create(3000)` + `NORM_L2` + Lowe ratio `0.75`, else `cv2.ORB_create(3000)` + `NORM_HAMMING` + ratio `0.78`.
   - k-NN (`k=2`) BFMatcher ratio test → `good` matches; require `≥ min_inliers`.
   - `cv2.findHomography(src, dst, cv2.RANSAC, 5.0)` → `H`, inlier mask; require `inliers ≥ min_inliers` and `_is_valid_homography(H, qw, qh, ref_w, ref_h)` (positive determinant, singular-value scale in `[0.2, 5.0]` with aspect ratio `≤ 2.5`, bounded perspective tilt, mapped center inside `ref_crop`, convex quad area in `[0.04, 4.0]` of `ref_crop`). First detector that succeeds wins.
5. Map the **query frame center** `(qw/2, qh/2)` through `H` to `ref_crop` coordinates, convert to `(rel_px, rel_py)` relative to tile `(tx, ty)`, and convert with `pixel_in_tile_to_latlon(tx, ty, rel_px, rel_py, z, tile_size=tile_size)`.
6. Sanity guards: haversine shift from FAISS estimate must be ≤500 m. Otherwise return `None` (FAISS-only fix kept).
7. Return `{lat, lon, confidence_m: max(5, 40·(1 - inlier_ratio) + 5), inliers, inlier_ratio, method: "faiss+sift_ransac"|"faiss+orb_ransac", refine_shift_m}`.

`cli.py:run_locate` applies refinement across `res.candidates[:refine_topn]` (`--refine-topn`, default 3), picking the refined pose with the most RANSAC inliers (tie-break: lower `confidence_m`). It updates `lat/lon`, takes `min` of error estimates, sets `method`, and sets confidence to `max(conf, min(0.99, 0.4 + 0.35·min(1.0, inliers/40) + 0.25·inlier_ratio))`. If all candidates fail geometric verification, the FAISS-only vote is kept.

**Assumption:** `H` maps the full frame (resized) to the tile plane, so the frame center corresponds to the drone's nadir ground point. This holds for nadir cameras; tilted cameras would need projective rectification of the optical axis instead.

### 5.7 Status decision and outputs (`geoloc/cli.py`, `geoloc/io_out.py`)
- Final `status = "ok"` if `confidence_m <= args.max_error_m` (50 m) and not `no_match`, else `"low_confidence"`.
- `ResultWriter.write(row)` (io_out.py:31) flushes the CSV row immediately, appends to an in-memory list, and rewrites `track.geojson` with a `Point` feature per valid fix + a `LineString` feature `drone_track` when ≥2 points exist. `(0,0)` no-match rows are excluded from GeoJSON.
- Each row is also printed to stdout as compact JSON for live monitoring/logging.

---

## 6. Configuration and defaults

All defaults live in `geoloc/config.py` as `IndexConfig`, `LocateConfig`, and `TILE_SOURCES`; CLI flags override them in `cli.py:build_parser`.

**IndexConfig**
| Field | Default | Purpose |
|---|---|---|
| `zoom` | 18 | Tile zoom (19 recommended for <50 m). |
| `tile_size` | 256 | Expected XYZ tile dimensions. |
| `patch_sizes` | `(128, 256)` | Reference patch side lengths (px). |
| `patch_stride` | 64 | Reference patch stride (px). |
| `source` | `esri` | Built-in XYZ source. |
| `tile_url` | `None` | Optional custom template. |
| `embed_model` | `mobilenet_v3_small` | CNN backbone. |
| `embed_batch` | 16 | Batch size for embedding. |
| `max_tiles` | 400 | Download safety guard. |
| `rotation_steps` | 8 | Reference patches embedded at N evenly spaced angles (§4.3). `1` = north-up only. |

**LocateConfig**
| Field | Default | Purpose |
|---|---|---|
| `interval_sec` | 5.0 | Frame sampling cadence. |
| `start_sec` | 0.0 | Skip to this video time before sampling (§5.1). CLI `--start-time` accepts seconds or `MM:SS`/`HH:MM:SS`. |
| `crop_sizes` | `(256, 384, 512, 768)` | Query crop side lengths (px). |
| `crop_stride_ratio` | 0.5 | Query crop stride / size. |
| `topk` | 5 | FAISS neighbors per crop. |
| `max_crops` | 48 | Max crops embedded per frame. |
| `embed_batch` | 16 | Batch size for embedding. |
| `vote_radius_m` | 60.0 | Clustering distance threshold. |
| `min_confidence` | 0.20 | Initial vote confidence floor. |
| `refine` | True | Enable SIFT/ORB refinement. |
| `refine_topn` | 3 | Number of distinct top candidates to geometrically verify; the one with most RANSAC inliers wins (§5.6). |
| `min_inliers` | 15 | RANSAC inlier threshold. |
| `max_error_m` | 50.0 | `ok`/`low_confidence` threshold. |
| `max_speed_mps` | 25.0 | Max drone speed (m/s) for temporal gating & EMA smoothing (`0` disables). |

Hard-coded algorithm constants: softmax temperature `0.04` (`matcher.py:76`), RANSAC reprojection threshold `5.0 px` (`refine.py:70`), refinement jump guard `500 m` (`refine.py:99`), full-frame downscale `512×512` (`matcher.py:28`), torch thread cap `4` (`embedder.py:33`).

---

## 7. Performance and capacity model

Let the AOI span `W × H` meters at latitude `φ`, zoom `z`, tile width `T_m = 156543.03392 · cos(φ) / 2^z · 256`:
- **Tiles:** `N_tiles ≈ (W/T_m + 1) · (H/T_m + 1)` (bounded by `--max-tiles`).
- **Patches/tile:** ~10 with defaults (9 at 128 px, 1 at 256 px).
- **Index vectors:** `N_embeddings ≈ 10 · N_tiles · rotation_steps`; memory `≈ 4 · D · N_embeddings` bytes (`D = 576` or `512`). 64 tiles, `rotation_steps=8` → 5,120 vectors ≈ 12 MB; 400 tiles → 32,000 vectors ≈ 74 MB; plus tile PNGs (~100–300 KB each).
- **Build time:** download (`~0.05 s` throttle + latency per tile) + embedding (~35 tiles/s observed for 10 patches/tile on CPU, scaled by `rotation_steps`; ~20 s for 64 tiles at 8 rotations).
- **Per-frame locate time:** `N_crops ≤ 48` embeddings + `N_crops × topk × rotation_steps` exact flat inner products over `N_embeddings` (deduped to `topk` distinct patches per crop) + up to `refine_topn` SIFT+RANSAC passes. Observed ~2.7 s for 250 patches on CPU → fits a 5 s cadence with headroom. For much larger AOIs, FAISS flat search remains sub-millisecond, so cost stays dominated by embedding + SIFT.

**Scaling limits:** AOI is inherently bounded (single local index). To cover larger areas, partition into regional indexes or switch to an approximate FAISS index (IVF-PQ) with a recall/accuracy tradeoff — see §10.

---

## 8. Error budget and accuracy analysis

| Stage | Error source | Magnitude (z19) | Mitigation |
|---|---|---|---|
| Georeferencing | WebMercator/pixel math, tile alignment | <1–2 m (assuming accurate tiles) | Exact inverse formulas; actual image width used |
| Reference quantization | Patch center vs true matched center | up to ~19 m (128 px patch ≈ 38 m) | Dense 64 px stride; SIFT refinement |
| Retrieval | CNN appearance ambiguity, scale gap | ~10–80 m | Multi-scale crops; softmax-weighted clustering |
| Geometry | Homography fit quality, feature scarcity | ~3–15 m with inliers; fails → fallback | RANSAC + inlier guard + 500 m jump reject |
| External | Imagery date/season, lighting, tilt, motion blur | unbounded | Fresh high-res imagery; nadir assumption; `low_confidence` flag |

Observed reference validation (synthetic 1080p nadir frame carved from z19 tiles):
- FAISS-only vote: ~29 m error (within <50 m target).
- SIFT+RANSAC refinement: ~3.5–10 m error.
- Confidence estimates (`confidence_m`) were conservative (9–45 m) and correctly marked `ok`.

Real-world accuracy must be measured against flight GPS/RTK logs; no such fusion is performed by the software.

---

## 9. Failure modes and error handling

| Condition | Handling | Code location |
|---|---|---|
| Missing AOI / incomplete center+radius / bad bbox | `SystemExit` with usage message | `cli.py:_parse_aoi` |
| Tile count > `max_tiles` | `ValueError` with remediation hint | `tiles.py:49` |
| Tile HTTP error / timeout | 3 retries with backoff; `RuntimeError` if all fail | `tiles.py:21` |
| Unreadable cached tile | `[warn]` and skip tile | `indexer.py:106` |
| No patches indexed | `RuntimeError` | `indexer.py:134` |
| Missing index directory | `SystemExit` | `cli.py:56` |
| Video source cannot open | `RuntimeError` | `video.py:17` |
| Empty FAISS results | `MatchResult(status="no_match", confidence_m=9999)` excluded from GeoJSON | `matcher.py:158`, `io_out.py:51` |
| Refinement fails (few features / bad homography / >500 m jump) | Returns `None`; FAISS-only fix retained | `refine.py:20,74,99` |
| Torch unavailable | Transparently switches to CV histogram backend (`backend=cv`) | `embedder.py:57` |
| Interrupted `locate` | `try/finally` closes CSV; GeoJSON already up to date | `cli.py:73,132` |

---

## 10. Extension points

Ordered by expected accuracy gain:

1. **Stronger global embeddings:** swap backbone to DINOv2-small/ViT (self-supervised aerial features generalize better across domains) by extending `Embedder` and keeping `dim` in `config.json`.
2. **Deep local feature matching:** replace SIFT/ORB with LightGlue/SuperPoint or LoFTR in `refine.py` for difficult low-texture scenes.
3. **Larger cross-tile patch sizes:** now that `build_index` stitches the AOI mosaic, test larger `patch_sizes` (e.g. `384`, `512`) for high-altitude or 4K feeds.
4. **Learned / adaptive motion model:** replace the constant-speed anchor + EMA smoother in `cli.py` with a Kalman filter over velocity/heading for high-speed or aggressive maneuvers.
5. **Multi-scale / multi-zoom index:** index at two zooms and select by estimated altitude/FOV; improves robustness when altitude varies beyond 50–100 m.
6. **Vector index scaling:** for large AOIs, use `faiss.IndexIVFFlat` or `IndexIVFPQ` with training, or shard by geographic quadrant; monitor recall against `IndexFlatIP`.
7. **Camera calibration:** incorporate focal length/FOV to predict ground footprint in meters from altitude, restricting `--crop-sizes` dynamically.
8. **Licensed/local imagery:** plug an orthomosaic tile server into `--tile-url` for guaranteed freshness and legal caching.

---

## 11. Security, privacy, and licensing

- **Secrets:** `--source` may contain RTSP credentials; avoid logging them (currently `cv2` errors may echo the URL — sanitize if sharing logs).
- **Imagery terms:** Esri World Imagery and OSM tiles have usage restrictions on bulk caching/redistribution. Default configuration is intended for local testing; production use requires a permitted source via `--tile-url`.
- **Data locality:** all tiles, indexes, and tracks stay on the local machine; no telemetry is sent anywhere except tile requests to the configured imagery server.

---

## 12. Verification methodology

1. **Unit-level math:** round-trip `latlon_to_tile` ↔ `tile_to_latlon_bounds` and `pixel_in_tile_to_latlon`; AOI coverage for center+radius and bbox; haversine sanity (1° latitude ≈ 111 km).
2. **Index integrity:** `len(metadata) == index.ntotal`; each `metadata[i]` has finite `lat/lon` inside the AOI bounds (plus tile margin).
3. **Known-location video:** synthesize a 1080p frame from a known tile crop, upscale to 1920×1080, encode MP4, run `locate`, compute haversine error per row; expect <10 m with `faiss+sift_ransac`, <50 m with `faiss_vote`.
4. **Output schema:** validate `track.csv` header/row count (≈ `duration / interval`), GeoJSON `FeatureCollection` with `Point` features + `LineString`, coordinates `[lon, lat]`.
5. **Cadence:** measure per-frame wall time < `--interval` to confirm sustainable live operation.
6. **Realistic flight simulation (`sim/`):** `python -m sim run --preset all --trials 3 --out results/sim` builds a tile mosaic, generates smooth random flights, renders 1080p MP4 with yaw/tilt/motion blur/appearance shifts/compression, and calls `geoloc.cli.run_locate` directly. Per-preset `eval.csv` joins fixes to ground truth by `timestamp_s`; `report.md` / `report.json` aggregate mean/median/p90/max error, <=10/50/100 m rates, method counts, and confidence calibration. Earlier results are preserved in `results/sim_baseline/` (original north-up index, single-candidate refinement) and `results/sim_northup/` (north-up index + `--refine-topn 3`).

**Measured accuracy, rotation-augmented index `rotation_steps=8` (3 trials, 39 fixes/preset):** `clean` median 2.79 m (92.3% <=50 m), `rotation` 7.10 m (89.7%), `motion_blur` 1.26 m (97.4%), `tilt` 1.21 m (92.3%), `appearance` 5.38 m (84.6%), `full` 14.07 m (92.3%), `stress` 25.03 m (84.6%). Rotation augmentation removed the arbitrary-yaw failure mode (north-up index: `rotation` 61.40 m, `full` 55.97 m). Remaining outliers (max 143–323 m) come from false SIFT homographies on low-texture frames and are mostly flagged by `confidence_m`.

See `README.md` §"Realistic simulation benchmark" and §"Verification / smoke test" for concrete commands.
