from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import IndexConfig, LocateConfig
from .embedder import Embedder
from .geo import AOI, haversine_m
from .indexer import build_index, load_index
from .io_out import ResultWriter
from .matcher import locate_frame
from .refine import refine_with_orb
from .video import iter_video_frames


def _parse_time(value) -> float:
    """Parse '90', '90.5', '1:30', or '1:02:03' into seconds."""
    v = str(value).strip()
    try:
        return float(v)
    except ValueError:
        pass
    parts = v.split(":")
    if not 1 <= len(parts) <= 3 or not all(p.isdigit() for p in parts):
        raise SystemExit(f"--start-time must be seconds (90.5) or clock time (1:30, 1:02:03), got '{value}'")
    total = 0.0
    for p in parts:
        total = total * 60.0 + float(p)
    return total


def _parse_aoi(args) -> AOI:
    has_center = args.center_lat is not None or args.center_lon is not None or args.radius_m is not None
    has_bbox = args.bbox is not None
    if has_center:
        if args.center_lat is None or args.center_lon is None or args.radius_m is None:
            raise SystemExit("--center-lat, --center-lon, and --radius-m must be provided together")
        return AOI.from_center_radius(args.center_lat, args.center_lon, args.radius_m)
    if has_bbox:
        parts = [p.strip() for p in args.bbox.split(",")]
        if len(parts) != 4:
            raise SystemExit("--bbox must be min_lat,min_lon,max_lat,max_lon")
        min_lat, min_lon, max_lat, max_lon = map(float, parts)
        return AOI.from_bbox(min_lat, min_lon, max_lat, max_lon)
    raise SystemExit("Provide AOI via --center-lat/--center-lon/--radius-m or --bbox")


def cmd_build_index(args) -> None:
    aoi = _parse_aoi(args)
    cfg = IndexConfig()
    config = build_index(
        aoi=aoi,
        out_dir=args.out,
        zoom=args.zoom or cfg.zoom,
        source=args.source or cfg.source,
        tile_url_template=args.tile_url,
        patch_sizes=tuple(args.patch_sizes) if args.patch_sizes else cfg.patch_sizes,
        patch_stride=args.patch_stride or cfg.patch_stride,
        embed_model=args.embed_model or cfg.embed_model,
        embed_batch=args.embed_batch or cfg.embed_batch,
        max_tiles=args.max_tiles or cfg.max_tiles,
        force_download=args.force_download,
        rotation_steps=args.rotation_steps or cfg.rotation_steps,
    )
    print(json.dumps({"status": "ok", "out": str(args.out), "num_patches": config.get("num_patches")}, ensure_ascii=False))


def cmd_locate(args) -> None:
    run_locate(args)


def run_locate(args) -> list[dict]:
    cfg = LocateConfig()
    # Validate start time before loading the index/embedder (fail fast).
    start_sec = _parse_time(args.start_time) if getattr(args, "start_time", None) is not None else cfg.start_sec
    if start_sec < 0:
        raise SystemExit("--start-time must be >= 0")

    index_dir = Path(args.index)
    if not index_dir.exists():
        raise SystemExit(f"Index not found: {index_dir}. Run build-index first.")
    index, metadata, index_config = load_index(index_dir)
    print(f"[locate] loaded index: patches={len(metadata)} dim={index.d} backend={index_config.get('embed_backend')}")

    embedder = Embedder(model_name=index_config.get("embed_model", "mobilenet_v3_small"), batch_size=args.embed_batch or cfg.embed_batch)

    source = args.source
    # allow webcam index
    if args.source_type == "live" and source.isdigit():
        source = int(source)

    interval = args.interval if args.interval is not None else cfg.interval_sec
    if start_sec > 0 and args.source_type == "live":
        print("[locate] warning: --start-time is ignored for live sources")
        start_sec = 0.0
    elif start_sec > 0:
        print(f"[locate] starting from t={start_sec:g}s")
    out_dir = Path(args.out)
    writer = ResultWriter(out_dir)

    max_speed_mps = getattr(args, "max_speed_mps", cfg.max_speed_mps)
    if max_speed_mps is None:
        max_speed_mps = cfg.max_speed_mps
    anchor: tuple[float, float, float] | None = None  # (lat, lon, timestamp_s)
    last_pos: tuple[float, float] | None = None

    rows: list[dict] = []
    n = 0
    try:
        for sample in iter_video_frames(source, interval_sec=interval, max_frames=args.max_frames, start_sec=start_sec):
            n += 1
            prior = None
            prior_radius_m = None
            if max_speed_mps > 0 and anchor is not None:
                dt_anchor = max(0.0, float(sample.timestamp_s) - anchor[2])
                prior = (anchor[0], anchor[1])
                prior_radius_m = max(120.0, float(max_speed_mps) * dt_anchor + 80.0)

            res = locate_frame(
                frame_bgr=sample.image_bgr,
                index=index,
                metadata=metadata,
                embedder=embedder,
                crop_sizes=tuple(args.crop_sizes) if args.crop_sizes else cfg.crop_sizes,
                crop_stride_ratio=args.crop_stride_ratio or cfg.crop_stride_ratio,
                topk=args.topk or cfg.topk,
                max_crops=args.max_crops or cfg.max_crops,
                vote_radius_m=args.vote_radius_m or cfg.vote_radius_m,
                min_confidence=args.min_confidence or cfg.min_confidence,
                refine_topn=args.refine_topn or cfg.refine_topn,
                index_rotations=int(index_config.get("rotation_steps", 1)),
                prior=prior,
                prior_radius_m=prior_radius_m,
            )

            method = res.method
            lat, lon = res.lat, res.lon
            confidence = res.confidence
            confidence_m = res.confidence_m
            status = res.status
            match_patch_id = res.match_patch_id

            # geometric verification on top-N distinct candidates
            if args.refine and res.candidates:
                best_refined = None
                for cand in res.candidates[: max(1, args.refine_topn or cfg.refine_topn)]:
                    best_meta = cand.get("meta")
                    if not best_meta:
                        continue
                    refined = refine_with_orb(
                        frame_bgr=sample.image_bgr,
                        match_meta=best_meta,
                        est_lat=lat,
                        est_lon=lon,
                        min_inliers=args.min_inliers or cfg.min_inliers,
                    )
                    if refined and (
                        best_refined is None
                        or (
                            refined["inliers"],
                            -float(refined["confidence_m"]),
                        )
                        > (best_refined["inliers"], -float(best_refined["confidence_m"]))
                    ):
                        best_refined = refined
                if best_refined:
                    lat = best_refined["lat"]
                    lon = best_refined["lon"]
                    confidence_m = min(confidence_m, float(best_refined["confidence_m"]))
                    method = best_refined["method"]
                    inliers = int(best_refined.get("inliers", 0))
                    inlier_ratio = float(best_refined.get("inlier_ratio", 0.0))
                    geom_conf = 0.4 + 0.35 * min(1.0, inliers / 40.0) + 0.25 * inlier_ratio
                    confidence = max(confidence, min(0.99, geom_conf))

            # final status against requested threshold
            if status != "no_match":
                status = "ok" if confidence_m <= args.max_error_m else "low_confidence"

            # Temporal motion gating + EMA smoothing
            if max_speed_mps > 0 and status != "no_match":
                is_ransac = "ransac" in method
                if is_ransac:
                    anchor = (lat, lon, float(sample.timestamp_s))
                    if last_pos is not None:
                        lat = 0.85 * lat + 0.15 * last_pos[0]
                        lon = 0.85 * lon + 0.15 * last_pos[1]
                    last_pos = (lat, lon)
                else:
                    if anchor is not None and prior_radius_m is not None:
                        jump_m = haversine_m(anchor[0], anchor[1], lat, lon)
                        if jump_m > prior_radius_m and last_pos is not None:
                            # Reject unverified teleport; hold last smoothed position
                            lat, lon = last_pos
                            confidence_m = max(confidence_m, args.max_error_m + 10.0)
                            status = "low_confidence"
                    if last_pos is not None:
                        lat = 0.4 * lat + 0.6 * last_pos[0]
                        lon = 0.4 * lon + 0.6 * last_pos[1]
                    last_pos = (lat, lon)
                    if anchor is None and status == "ok":
                        anchor = (lat, lon, float(sample.timestamp_s))

            row = {
                "timestamp_s": round(sample.timestamp_s, 3),
                "frame_idx": sample.frame_idx,
                "lat": round(lat, 7),
                "lon": round(lon, 7),
                "confidence": round(confidence, 4),
                "confidence_m": round(confidence_m, 2),
                "status": status,
                "method": method,
                "match_patch_id": match_patch_id,
            }
            writer.write(row)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
            sys.stdout.flush()
    finally:
        writer.close()

    print(f"[locate] done. frames={n} csv={writer.csv_path} geojson={writer.geojson_path}")
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="geoloc", description="Drone geolocation from video using satellite imagery + FAISS")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-index", help="Download tiles for AOI and build FAISS index")
    b.add_argument("--center-lat", type=float)
    b.add_argument("--center-lon", type=float)
    b.add_argument("--radius-m", type=float)
    b.add_argument("--bbox", help="min_lat,min_lon,max_lat,max_lon")
    b.add_argument("--zoom", type=int, default=IndexConfig.zoom)
    b.add_argument("--source", default=IndexConfig.source, choices=["esri", "osm"])
    b.add_argument("--tile-url", help="Custom XYZ tile URL template with {z}/{x}/{y}")
    b.add_argument("--out", default="data/index")
    b.add_argument("--patch-sizes", type=int, nargs="+", default=list(IndexConfig.patch_sizes))
    b.add_argument("--patch-stride", type=int, default=IndexConfig.patch_stride)
    b.add_argument("--embed-model", default=IndexConfig.embed_model, choices=["mobilenet_v3_small", "resnet18"])
    b.add_argument("--embed-batch", type=int, default=IndexConfig.embed_batch)
    b.add_argument("--max-tiles", type=int, default=IndexConfig.max_tiles)
    b.add_argument("--rotation-steps", type=int, default=IndexConfig.rotation_steps, help="Reference patches are embedded at N evenly spaced angles (1 = north-up only)")
    b.add_argument("--force-download", action="store_true")
    b.set_defaults(func=cmd_build_index)

    l = sub.add_parser("locate", help="Locate drone from mp4/live feed")
    l.add_argument("--source", required=True, help="MP4 path, RTSP/HTTP URL, or camera index")
    l.add_argument("--source-type", choices=["mp4", "live"], default="mp4")
    l.add_argument("--index", default="data/index")
    l.add_argument("--interval", type=float, default=LocateConfig.interval_sec, help="Seconds between sampled frames")
    l.add_argument("--start-time", default=None, help="Start processing at this video time: seconds ('90', '90.5') or clock ('1:30', '1:02:03'). MP4 only (ignored with a warning for live).")
    l.add_argument("--out", default="results")
    l.add_argument("--crop-sizes", type=int, nargs="+", default=list(LocateConfig.crop_sizes))
    l.add_argument("--crop-stride-ratio", type=float, default=LocateConfig.crop_stride_ratio)
    l.add_argument("--topk", type=int, default=LocateConfig.topk)
    l.add_argument("--max-crops", type=int, default=LocateConfig.max_crops)
    l.add_argument("--embed-batch", type=int, default=LocateConfig.embed_batch)
    l.add_argument("--vote-radius-m", type=float, default=LocateConfig.vote_radius_m)
    l.add_argument("--min-confidence", type=float, default=LocateConfig.min_confidence)
    l.add_argument("--refine", action=argparse.BooleanOptionalAction, default=LocateConfig.refine)
    l.add_argument("--min-inliers", type=int, default=LocateConfig.min_inliers)
    l.add_argument("--refine-topn", type=int, default=LocateConfig.refine_topn)
    l.add_argument("--max-error-m", type=float, default=LocateConfig.max_error_m)
    l.add_argument("--max-speed-mps", type=float, default=LocateConfig.max_speed_mps, help="Max drone speed (m/s) for temporal gating/smoothing (0 to disable)")
    l.add_argument("--max-frames", type=int, default=None)
    l.set_defaults(func=cmd_locate)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
