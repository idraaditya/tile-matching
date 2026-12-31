# Drone Geolocation from Video with FAISS

Estimate a drone's latitude/longitude from video frames by matching them against open-source satellite imagery using FAISS vector search, followed by local-feature geometric verification.

Designed for:
- **Top-down (nadir) camera** at **50–100 m altitude**
- **1080p frames**, carved into overlapping sections for accurate local matching
- **CPU-only** execution; ~5 seconds between fixes (speed is not critical)
- **Accuracy target:** <50 m typical (often <10 m with geometric verification; hard ceiling <100 m)
- **Inputs:** MP4 video file or live feed (RTSP/HTTP/camera index)
- **Outputs:** CSV track + GeoJSON track (points + LineString)

---

## Table of contents
1. [How it works](#how-it-works)
2. [Project layout](#project-layout)
3. [Setup](#setup)
4. [Quick start](#quick-start)
5. [AOI specification](#aoi-specification)
6. [Imagery sources and licensing](#imagery-sources-and-licensing)
7. [CLI reference](#cli-reference)
8. [Outputs](#outputs)
9. [Accuracy, confidence, and status](#accuracy-confidence-and-status)
10. [Tuning guide](#tuning-guide)
11. [Performance](#performance)
12. [Realistic simulation benchmark](#realistic-simulation-benchmark)
13. [Verification / smoke test](#verification--smoke-test)
14. [Limitations and troubleshooting](#limitations-and-troubleshooting)
15. [Using the package from Python](#using-the-package-from-python)

---

## How it works

Two distinct phases:

### Phase 1 — Build the reference index (offline, once per area)
1. Take an **area of interest (AOI)** as either `center + radius` or a `bounding box`.
2. Convert the AOI into WebMercator slippy tile coordinates `(z, x, y)` and download the tiles from a free XYZ imagery server.
3. **Carve each tile into overlapping patches** (default `128x128` and `256x256` px, stride `64` px). Overlap ensures a feature near a patch edge still appears centered in some patch. Each patch is assigned its exact center `(lat, lon)` from WebMercator math.
4. **Rotation-augment each patch:** embed every patch at `--rotation-steps` evenly spaced angles (default 8: 0°/45°/…/315°), rotated about its center from a padded tile window so corners contain real adjacent imagery. All rotations of a patch share its `(lat, lon)`. This makes retrieval robust to arbitrary drone yaw (CNN descriptors are not rotation-invariant).
5. Embed with a pretrained CNN (MobileNetV3-Small by default, CPU), L2-normalize the vectors, and add them to a **FAISS `IndexFlatIP`** index (inner product on unit vectors = cosine similarity).
6. Save `index.faiss`, `metadata.jsonl` (one record per patch-rotation → lat/lon + tile + pixel box + `rot_deg`), and `config.json`.

### Phase 2 — Locate frames from video (online)
1. Sample one frame every `--interval` seconds (default 5 s) from an MP4 or a live stream.
2. **Carve the 1080p frame into overlapping multi-scale sections** (downscaled full frame + grid of 256/384/512/768 px crops + center crops). This handles partial overlaps and scale differences between 50–100 m drone footage and satellite tiles.
3. Embed all crops in batches, query FAISS deeper (`topk × rotation_steps`) and keep the best-scoring rotation per distinct patch, so each crop contributes `topk` spatially distinct candidates mapped to patch lat/lon via `metadata.jsonl`.
4. Convert similarities to softmax weights (temperature `0.04`) so the very best matches dominate over mediocre sub-crop matches. Greedily cluster candidate locations within 60 m, compute a weighted centroid, and derive confidence + an estimated error radius.
5. **Geometric verification/refinement:** for each of the top `--refine-topn` (default 3) distinct candidates, detect SIFT (fallback ORB) features in both the frame and a padded reference window, fit a RANSAC homography, and map the frame center through the homography into tile pixels → refined `(lat, lon)`. Keep the refinement with the most inliers. Reject implausible jumps (>500 m).
6. Write a row to `track.csv` (flushed immediately) and regenerate `track.geojson` (Point per fix + LineString track).

---

## Project layout

```
FAISS/
├── README.md                # this file — usage and operational guide
├── ARCHITECTURE.md          # comprehensive design and internals
├── requirements.txt         # pip dependencies (CPU)
├── pyproject.toml           # package metadata / optional torch extra
├── .gitignore               # ignores .venv, data/, results/, __pycache__/
├── geoloc/
│   ├── __init__.py          # package version
│   ├── __main__.py          # python -m geoloc entrypoint
│   ├── cli.py               # argparse: build-index, locate
│   ├── config.py            # defaults + XYZ tile URL templates
│   ├── geo.py               # WebMercator, AOI, tile/pixel math, haversine
│   ├── tiles.py             # XYZ tile download + caching + retry
│   ├── indexer.py           # reference patch carving, FAISS build/load
│   ├── embedder.py          # CPU image embedding (torch or cv fallback)
│   ├── video.py             # timestamp-based frame sampling (mp4 / live)
│   ├── matcher.py           # query crop carving, FAISS retrieval, voting
│   ├── refine.py            # SIFT/ORB + RANSAC geometric refinement
│   └── io_out.py            # streaming CSV + GeoJSON writer
├── data/                    # created at runtime: tiles + index artifacts
└── results/                 # created at runtime: track.csv, track.geojson
```

---

## Setup

Tested on Linux with Python 3.14, CPU-only. Python ≥3.10 required.

```bash
cd /home/adi/IDR/FAISS
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- `--system-site-packages` reuses already-installed `torch`, `torchvision`, `opencv-python`, `numpy` if available; `faiss-cpu` gets installed into `.venv`.
- If torch is not installed, `pip install torch torchvision` (CPU wheels from pytorch.org) is recommended for best accuracy. Without torch, the embedder falls back to a color/gray histogram descriptor (works, but markedly less accurate).
- Dependencies: `numpy`, `opencv-python`, `faiss-cpu`, `requests`, `tqdm`, `Pillow`; optional `torch` + `torchvision`.

---

## Quick start

### 1. Build an index for your flight area

Center + radius (meters):
```bash
source .venv/bin/activate
python -m geoloc build-index \
  --center-lat 28.6139 --center-lon 77.2090 --radius-m 1000 \
  --zoom 19 --source esri \
  --out data/index
```

Bounding box (`min_lat,min_lon,max_lat,max_lon`):
```bash
python -m geoloc build-index \
  --bbox "28.60,77.20,28.62,77.22" \
  --zoom 19 --source esri --out data/index
```

Output summary:
```
[index] AOI lat[28.604917,28.622883] lon[77.198767,77.219233] z=19 source=esri
[index] tiles: 256
[index] embedder: mobilenet_v3_small backend=torch dim=576
[index] saved: data/index/index.faiss
[index] patches: 2560 dim=576
{"status": "ok", "out": "data/index", "num_patches": 2560}
```

### 2. Locate a drone from MP4

```bash
source .venv/bin/activate
python -m geoloc locate \
  --source /path/to/drone.mp4 --source-type mp4 \
  --index data/index --interval 5 \
  --out results/
```

Each fix is appended to `results/track.csv`/`track.geojson` and logged on screen with status, confidence, crop/refine details, and timing. Use `--json` to also emit one JSON line per fix to stdout:
```json
{"timestamp_s": 0.0, "frame_idx": 0, "lat": 28.6140773, "lon": 77.2084494, "confidence": 0.95, "confidence_m": 9.0, "status": "ok", "method": "faiss+sift_ransac", "match_patch_id": 64}
```

To skip the first part of a recording (e.g. takeoff/parking) and only process from 90 s onward, add `--start-time`:
```bash
python -m geoloc locate --source /path/to/drone.mp4 --index data/index --interval 5 --start-time 90 --out results/
# clock format also works:
python -m geoloc locate --source /path/to/drone.mp4 --index data/index --start-time 1:30 --out results/
```
Fixes are then sampled every `--interval` seconds starting from the first frame at/after `--start-time`. Output `timestamp_s`/`frame_idx` remain **absolute** video time/frame, so results line up with a full-video run and with flight logs.

### 3. Locate from a live feed (optional)

```bash
python -m geoloc locate --source "rtsp://user:pass@host/stream" --source-type live --index data/index --interval 5 --out results/
# webcam index 0:
python -m geoloc locate --source 0 --source-type live --index data/index --interval 5 --out results/
```

Live feeds use the identical pipeline; only the `cv2.VideoCapture` source changes.

---

## AOI specification

Exactly one of the following must be supplied to `build-index`:

| Form | Flags | Behavior |
|---|---|---|
| Center + radius | `--center-lat LAT --center-lon LON --radius-m M` | Computes the bounding square that reaches `M` meters north/south/east/west of the center using great-circle `destination_latlon` bearings 0/90/180/270°. |
| Bounding box | `--bbox "min_lat,min_lon,max_lat,max_lon"` | Uses the given box directly (swaps reversed min/max pairs). |

The AOI is converted to a rectangle of slippy tiles via `aoi_to_tile_range` (NW corner → SE corner). A `--max-tiles` guard (default 400) raises an error if the AOI/zoom combination is too large; shrink the AOI, lower zoom, or raise the guard.

### Zoom / ground sample distance (approximate, at the equator)
| Zoom | Meters/pixel (equator) | 256 px tile width | Typical use |
|---|---|---|---|
| 18 | ~0.61 m | ~156 m | Fast, coarse index; 50 m target |
| 19 | ~0.30 m | ~78 m | Recommended default for <50 m / <10 m |
| 20 | ~0.15 m | ~39 m | Finest detail; 4× more tiles than z19 |

Ground resolution scales with `cos(latitude)` (see `meters_per_pixel` in `geoloc/geo.py`). Higher latitude → better meters/pixel.

**Rule of thumb for tile count:** `tiles ≈ ceil((width_m / tile_width_m) + 1) × ceil((height_m / tile_height_m) + 1)`. A 1 km radius at z19 (~78 m/tile) is roughly `27×27 = 729` tiles — exceed the default `--max-tiles 400`, so either pass `--max-tiles 1000` or use z18 (~156 m/tile → ~196 tiles).

**Index size:** with default patch sizes `(128, 256)` and stride `64`, each 256×256 tile yields about 10 overlapping patches; 729 tiles ≈ 7,290 patches × 576 dims × 4 bytes ≈ 17 MB for vectors (plus cached PNG tiles).

---

## Imagery sources and licensing

Configured via `--source` or a custom `--tile-url`:

| `--source` | URL template | Notes |
|---|---|---|
| `esri` (default) | `https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}` | High-resolution aerial/satellite imagery, free to view; **check Esri terms before bulk downloading/redistributing**. Good for testing. |
| `osm` | `https://tile.openstreetmap.org/{z}/{x}/{y}.png` | OpenStreetMap map tiles (not true orthophoto; poor visual match to drone photos; useful for pipeline testing only). Respect OSM tile usage policy. |
| custom | `--tile-url "https://.../{z}/{x}/{y}.png"` | Any XYZ tile service or your own orthophoto tile server. `{s}` is also supported. |

Tiles are cached under `<out>/tiles/z{z}_x{x}_y{y}.png` and reused on subsequent builds (`--force-download` to refresh).

For production, use an imagery source you are licensed to download and cache (e.g., your own orthomosaic, a national open-data aerial program, or OpenAerialMap).

---

## CLI reference

### `python -m geoloc build-index`

| Flag | Type / default | Description |
|---|---|---|
| `--center-lat`, `--center-lon`, `--radius-m` | float | Center + radius in meters (all three required together). |
| `--bbox` | string | `min_lat,min_lon,max_lat,max_lon` (alternative to center+radius). |
| `--zoom` | int, `18` | XYZ zoom level (19 recommended). |
| `--source` | `esri` \| `osm`, `esri` | Built-in tile source. |
| `--tile-url` | str, `None` | Custom XYZ template `{z}/{x}/{y}` (or `{s}`). Overrides `--source`. |
| `--out` | path, `data/index` | Output index directory. |
| `--patch-sizes` | int..., `128 256` | Reference patch side lengths in pixels. |
| `--patch-stride` | int, `64` | Sliding-window stride in pixels. |
| `--embed-model` | `mobilenet_v3_small` \| `resnet18`, `mobilenet_v3_small` | CNN backbone (dim 576 / 512). |
| `--embed-batch` | int, `16` | Images per embedding batch. |
| `--max-tiles` | int, `400` | Tile count safety cap. |
| `--rotation-steps` | int, `8` | Reference patches are embedded at N evenly spaced angles (0°…360°). `1` = north-up only (smaller/faster index, but arbitrary drone yaw degrades retrieval). |
| `--force-download` | flag | Re-download tiles even if cached. |
| `--log-level` | `DEBUG`/`INFO`/`WARNING`/`ERROR`, `INFO` | Screen/file log detail. |
| `--log-file` | path, `None` | Also write logs to a file. |

### `python -m geoloc locate`

| Flag | Type / default | Description |
|---|---|---|
| `--source` | required | MP4 path, RTSP/HTTP URL, or numeric camera index (with `--source-type live`). |
| `--source-type` | `mp4` \| `live`, `mp4` | Capture source kind (same processing pipeline). |
| `--index` | path, `data/index` | Directory from `build-index`. |
| `--interval` | float, `5.0` | Seconds between sampled frames. |
| `--start-time` | str, `None` | Begin processing at this video time: seconds (`90`, `90.5`) or clock format (`1:30`, `1:02:03`). MP4 sources only; ignored with a warning for live. |
| `--out` | path, `results` | Directory for `track.csv` and `track.geojson`. |
| `--crop-sizes` | int..., auto | Query crop side lengths. Omitted: auto-picks closest profile (720p: `192 256 384 512`, 1080p: `256 384 512 768`, 4k: `512 768 1024 1536`) by frame short side. Explicit value overrides. |
| `--crop-stride-ratio` | float, `0.5` | Stride as a fraction of crop size. |
| `--topk` | int, `5` | FAISS neighbors per crop. |
| `--max-crops` | int, `48` | Maximum crops per frame. |
| `--embed-batch` | int, `16` | Images per embedding batch. |
| `--vote-radius-m` | float, `60.0` | Radius for clustering candidate locations. |
| `--min-confidence` | float, `0.20` | Minimum confidence in the initial FAISS vote. |
| `--refine` / `--no-refine` | bool, enabled | Toggle SIFT/ORB geometric refinement. |
| `--refine-topn` | int, `3` | How many distinct top candidates to geometrically verify (keeps the one with most inliers). |
| `--min-inliers` | int, `15` | Minimum RANSAC inliers to accept refinement. |
| `--max-error-m` | float, `50.0` | Estimated-error threshold for `ok` vs `low_confidence`. |
| `--max-speed-mps` | float, `25.0` | Max drone speed (m/s) for temporal gating and EMA smoothing (`0` disables). |
| `--max-frames` | int, `None` | Stop after N sampled frames (handy for testing). |
| `--log-level` | `DEBUG`/`INFO`/`WARNING`/`ERROR`, `INFO` | Screen/file log detail. |
| `--log-file` | path, `None` | Also write logs to a file. |
| `--json` | flag | Also emit one JSON result line per frame to stdout (screen logs stay pretty on stderr). |

Run `python -m geoloc build-index --help` or `python -m geoloc locate --help` for the generated help text.

---

## Outputs

### `track.csv`
Header: `timestamp_s,frame_idx,lat,lon,confidence,confidence_m,status,method,match_patch_id`

| Column | Meaning |
|---|---|
| `timestamp_s` | Video timestamp of the sampled frame in seconds. |
| `frame_idx` | Frame index within the source video. |
| `lat`, `lon` | Estimated WGS84 coordinates (7 decimals ≈ 1 cm formatting precision). |
| `confidence` | 0..1 score from retrieval margin + cluster evidence (or boosted after geometric verification). |
| `confidence_m` | Estimated error radius in meters (lower is better). |
| `status` | `ok`, `low_confidence`, or `no_match`. Controlled by `--max-error-m` and `--min-confidence`. |
| `method` | `faiss_vote`, `faiss+sift_ransac`, `faiss+orb_ransac`, or `none`. |
| `match_patch_id` | Index of the best FAISS reference patch (traceability into `metadata.jsonl`). |

CSV is flushed after every fix so results survive interruption.

### `track.geojson`
Standard GeoJSON `FeatureCollection`:
- One `Point` feature per fix, `[lon, lat]` ordering, with all CSV columns as properties.
- One `LineString` feature named `drone_track` connecting consecutive fixes (when ≥2 fixes).
- Open directly in [geojson.io](https://geojson.io), QGIS, or any GIS tool.

### Index artifacts (`data/index/`)
- `index.faiss` — FAISS `IndexFlatIP` with all L2-normalized patch vectors.
- `metadata.jsonl` — row `i` corresponds to FAISS vector `i`: `patch_id`, `tile_x`, `tile_y`, `z`, `px`, `py`, `pw`, `ph`, `lat`, `lon`, `tile_path`.
- `config.json` — AOI, zoom, source, patch sizes, embedder model/backend, dimensions, counts.
- `tiles/` — cached source tiles `z{z}_x{x}_y{y}.png`.

---

## Accuracy, confidence, and status

**What "accuracy" means here:** geometric distance between estimated `(lat, lon)` and true drone position, measured with haversine (`geoloc/geo.py:62`).

**Error budget contributors:**
1. **Reference GSD** — patch center quantization is ~half a patch diagonal in meters (at z19, a 128 px patch ≈ 38 m wide → ±~19 m if only FAISS voting succeeds).
2. **Scale/FOV mismatch** — drone at 50–100 m sees a different ground footprint than a patch; multi-scale query crops mitigate this.
3. **Season/lighting/development changes** — appearance gap between drone frame and satellite tile.
4. **Camera tilt** — designed for nadir; oblique views break the top-down assumption.
5. **Homography quality** — SIFT+RANSAC typically reduces error to a few meters when enough inliers exist.

**Method semantics:**
- `faiss+sift_ransac`: best — geometric verification matched ≥`--min-inliers` SIFT features; `confidence_m` derived from inlier ratio (typically 5–45 m).
- `faiss+orb_ransac`: geometric verification with ORB fallback.
- `faiss_vote`: FAISS-only centroid; `confidence_m` from weighted candidate spread; treat larger values cautiously.
- `none`: no candidates (status `no_match`, coordinates 0,0 — filtered out of GeoJSON).

**Status logic:**
- `ok` when the final `confidence_m <= --max-error-m` (default 50 m); `matcher.py` first flags weak votes using `--min-confidence` and a 100 m ceiling, then `cli.py` applies the final `--max-error-m` check.
- `low_confidence` when estimated error exceeds `--max-error-m` or vote confidence is weak. Don't trust these fixes for navigation.

`confidence_m` is an *estimate*, not a guaranteed bound. Validate against ground truth for your specific imagery/area.

---

## Tuning guide

| Symptom | Adjustment |
|---|---|
| Most fixes `low_confidence` | Use `--zoom 19`/`20`, tighten AOI to the actual flight area, `--source esri` with fresh imagery. |
| Good matches but ~30–80 m offset | Enable refinement (default on), lower `--min-inliers` to 10 if few features, `--zoom 19`. |
| False matches in repetitive areas (fields, grids) | Shrink AOI, increase `--vote-radius-m` penalties indirectly via smaller `--topk`, prefer refined (`sift_ransac`) fixes only. |
| Too slow per frame | Reduce `--max-crops` (e.g. 24), `--crop-sizes 256 512`, `--topk 3`, use `--no-refine`. |
| Query frame is 4K or FOV very wide/narrow | Scale `--crop-sizes` to match frame resolution & ground footprint (e.g., `--crop-sizes 1024 1536 2048` for 4K 3840×2160). |
| Reference tiles missing/corrupt | Delete cached tile file or pass `--force-download`. |

Defaults are tuned for 1080p nadir frames at 50–100 m against z18–19 imagery.

---

## Performance

CPU-only, measured on a synthetic 1080p nadir test (25 tiles, 250 patches, 48 crops/frame, SIFT refinement):
- ~2.7 s per frame end-to-end (dominated by embedding 48 crops + SIFT).
- At a 5-second sampling interval, inference is comfortably faster than the cadence.
- Index build speed: ~35 tiles/s embedding (~10 patches/tile), plus network download time for uncached tiles.

Cost scales with: `tiles × patches_per_tile` (build) and `crops × (embed + FAISS topk) + SIFT` (locate). Torch thread count is capped at 4 in `Embedder`.

---

## Real video evaluation (`eval_videos.py`)

Evaluate one or more real drone videos against ground-truth coordinates, optionally rebuilding the index with a new bounding box or keeping the existing one.

Interactive mode (prompts for index bbox/keep, video paths, start times, and `lat,lon`):
```bash
python eval_videos.py
```

Non-interactive batch mode:
```bash
python eval_videos.py \
  --index data/index \
  --video "~/Videos/Drone/test.mp4|1:35|28.463742,77.492024|test_drone" \
  --crop-sizes 1024 1536 2048 \
  --out results/eval_videos
```
Pass `--bbox min_lat,min_lon,max_lat,max_lon` (or `--center-lat/--center-lon/--radius-m`) to rebuild the index before running, or `--config videos.json` for a list of `{source, start_time, gt_lat, gt_lon, name}` entries. Outputs per-video `track.csv` / `track.geojson` plus `summary.csv`, `summary.json`, and `summary.md` with overall and RANSAC-verified `min`, `median`, `mean`, and `max` errors.

---

## Realistic simulation benchmark

`python -m sim run` synthesizes a smooth drone flight over an actual tile mosaic and evaluates the **exact production `locate` path** (`geoloc.cli.run_locate`) against known ground truth. It builds the index if missing, renders 1920×1080 MP4 at `video_fps=0.2` (one frame every 5 s), and writes per-preset `sim_video.mp4`, `ground_truth.csv`, `eval.csv`, `locate/track.csv`, `locate/track.geojson`, plus aggregate `report.md` / `report.json`.

```bash
source .venv/bin/activate
python -m sim run --preset all --trials 3 --out results/sim
```

Presets (progressive ablation): `clean` (position+scale) → `rotation` (arbitrary yaw) → `motion_blur` → `tilt` (pitch/roll) → `appearance` (noise/exposure/vignette/haze/gamma/MP4 compression) → `full` (all) → `stress` (faster flight, 1/20 s shutter, stronger distortions). Defaults: AOI center `(28.6139, 77.2090)`, radius `250 m`, z19 Esri, altitude `50–100 m`, speed `5–12 m/s`, HFOV `84°`, 60 s flight.

Final results (`results/sim/report.md`, 3 independent trials, 39 fixes/preset). The index is built with `--rotation-steps 8` (each reference patch embedded at 0°/45°/…/315°), which removes the arbitrary-yaw failure mode; query-side rotation crops are no longer used:

| Preset | Mean (m) | Median (m) | P90 (m) | <=10m | <=50m | <=100m |
|---|---:|---:|---:|---:|---:|---:|
| clean | 17.80 | 2.79 | 34.71 | 56.4% | 92.3% | 97.4% |
| rotation | 21.50 | 7.10 | 49.18 | 51.3% | 89.7% | 94.9% |
| motion_blur | 12.16 | 1.26 | 32.21 | 69.2% | 97.4% | 97.4% |
| tilt | 17.46 | 1.21 | 35.40 | 71.8% | 92.3% | 94.9% |
| appearance | 17.68 | 5.38 | 57.53 | 61.5% | 84.6% | 94.9% |
| full | 19.63 | 14.07 | 49.85 | 48.7% | 92.3% | 97.4% |
| stress | 39.67 | 25.03 | 60.61 | 30.8% | 84.6% | 92.3% |

Findings:
- **Rotation-augmented indexing fixes arbitrary yaw**: `rotation` median drops from 61.40 m (north-up index, `results/sim_northup/`) to **7.10 m**, and `full` from 55.97 m to **14.07 m**. Every preset now reaches ≥84.6% of fixes <=50 m and ≥92.3% <=100 m.
- Median error is **1.2–7.1 m** across all non-stress presets; SIFT+RANSAC refinement succeeds on 55–80% of frames.
- `stress` (1/20 s shutter, 8–14 m/s, strong distortion) is the remaining weak spot: median 25.03 m, 84.6% <=50 m.
- Occasional large outliers (max 143–323 m) occur when a low-texture frame gets a false SIFT homography or the wrong patch wins the vote; the `confidence_m`/`status` flags catch most of these.

Prior results are preserved for comparison: `results/sim_baseline/` (original north-up index, single-candidate refinement) and `results/sim_northup/` (north-up index + `--refine-topn 3`, before rotation augmentation). Runtime: ~2.4 min for 3 trials across all 7 presets on CPU; index build with 8 rotations takes ~20 s for 64 tiles (vs ~3 s north-up).

---

## Verification / smoke test

A reproducible way to validate the pipeline on your own machine:

1. Pick a small area (e.g., 150 m radius) with distinctive texture and build a z19 index.
2. Create a synthetic 1080p "drone frame" from a known crop of the downloaded tiles, upscaled to 1920×1080, and record the exact ground-truth center `(lat, lon)` of that crop.
3. Encode it into a short MP4 and run `locate`.
4. Compute haversine error between truth and each `track.csv` row.

Reference result observed during development: FAISS-only vote ≈ 29 m error; SIFT+RANSAC refinement ≈ 3.5–10 m error; flags confirmed in CSV/GeoJSON.

For real footage, compare estimates against the drone's flight log (GPS/RTK) to measure actual accuracy.

---

## Limitations and troubleshooting

- **AOI-bounded:** the drone must stay inside the indexed AOI; outside it the nearest patch will be a false match.
- **Visual-only:** no GPS/IMU/altitude fusion; no temporal smoothing between fixes (each frame is independent).
- **Imagery freshness:** construction, crops, snow, or lighting differences hurt matching.
- **Licensing:** Esri tiles are for testing; verify terms for bulk use or switch to a licensed source via `--tile-url`.
- **`Could not open video source`:** check the path/URL/codec; OpenCV must support the container (H.264 MP4 works in most builds).
- **`AOI requires N tiles (max M)`:** reduce radius/zoom or pass `--max-tiles`.
- **`No patches indexed`:** check tile downloads (`data/index/tiles/`) and `--patch-sizes` vs tile size (patch sizes larger than the tile are skipped).
- **Fallback embedder active (`backend=cv`):** torch/torchvision missing or failed to load; install CPU torch wheels for accurate matching.

---

## Using the package from Python

```python
from geoloc.config import IndexConfig, LocateConfig
from geoloc.geo import AOI
from geoloc.indexer import build_index, load_index
from geoloc.embedder import Embedder
from geoloc.matcher import locate_frame
from geoloc.refine import refine_with_orb
from geoloc.video import iter_video_frames

aoi = AOI.from_center_radius(28.6139, 77.2090, 500)
cfg = build_index(aoi, "data/index", zoom=19)
index, metadata, index_cfg = load_index("data/index")
embedder = Embedder(model_name=index_cfg["embed_model"])

for sample in iter_video_frames("drone.mp4", interval_sec=LocateConfig.interval_sec):
    res = locate_frame(sample.image_bgr, index, metadata, embedder)
    refined = refine_with_orb(sample.image_bgr, res.candidates[0]["meta"], res.lat, res.lon)
    fix = refined if refined else {"lat": res.lat, "lon": res.lon, "confidence_m": res.confidence_m, "method": res.method}
    print(sample.timestamp_s, fix["lat"], fix["lon"], fix["method"])
```

See `ARCHITECTURE.md` for the full internal design, formulas, module contracts, and extension points.
