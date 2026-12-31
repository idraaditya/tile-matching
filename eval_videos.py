"""Batch and interactive video evaluation harness for drone geolocation.

Supports keeping an existing FAISS index or rebuilding it with a new bounding
box / center-radius AOI, running `geoloc.cli.run_locate` on one or more video
feeds (each with a start time and ground-truth lat,lon), and writing overall
and RANSAC-verified error metrics (min, median, mean, max) to CSV, JSON, and
Markdown summary files.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

from geoloc.cli import _parse_time, _setup_logging, run_locate
from geoloc.config import IndexConfig, LocateConfig
from geoloc.geo import AOI, haversine_m
from geoloc.indexer import build_index

log = logging.getLogger("eval_videos")


@dataclass
class VideoSpec:
    source: str
    start_time: str
    gt_lat: float
    gt_lon: float
    name: str


def _parse_latlon(text: str) -> tuple[float, float]:
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Expected 'lat,lon', got '{text}'")
    return float(parts[0]), float(parts[1])


def _parse_video_flag(spec: str) -> VideoSpec:
    """Parse 'source|start_time|lat,lon[|name]'."""
    parts = [p.strip() for p in spec.split("|")]
    if len(parts) < 3 or len(parts) > 4:
        raise ValueError(f"--video must be 'source|start_time|lat,lon[|name]', got '{spec}'")
    source = str(Path(parts[0]).expanduser()) if not parts[0].isdigit() and "://" not in parts[0] else parts[0]
    start_time = parts[1] or "0"
    _parse_time(start_time)
    gt_lat, gt_lon = _parse_latlon(parts[2])
    name = parts[3] if len(parts) == 4 and parts[3] else Path(source).stem or "feed"
    return VideoSpec(source=source, start_time=start_time, gt_lat=gt_lat, gt_lon=gt_lon, name=name)


def _compute_stats(errors: list[float]) -> dict[str, float | None]:
    if not errors:
        return {"min_m": None, "median_m": None, "mean_m": None, "max_m": None}
    return {
        "min_m": round(min(errors), 2),
        "median_m": round(statistics.median(errors), 2),
        "mean_m": round(statistics.mean(errors), 2),
        "max_m": round(max(errors), 2),
    }


def _evaluate_rows(rows: list[dict], gt_lat: float, gt_lon: float) -> dict:
    all_errors: list[float] = []
    ransac_errors: list[float] = []
    ok_count = 0
    for r in rows:
        if r.get("status") == "no_match":
            continue
        err = haversine_m(gt_lat, gt_lon, float(r["lat"]), float(r["lon"]))
        r["error_m"] = round(err, 2)
        all_errors.append(err)
        if "ransac" in str(r.get("method", "")):
            ransac_errors.append(err)
        if r.get("status") == "ok":
            ok_count += 1

    overall = _compute_stats(all_errors)
    ransac = _compute_stats(ransac_errors)
    return {
        "frames_total": len(rows),
        "frames_matched": len(all_errors),
        "ok_count": ok_count,
        "ransac_count": len(ransac_errors),
        **overall,
        "ransac_min_m": ransac["min_m"],
        "ransac_median_m": ransac["median_m"],
        "ransac_mean_m": ransac["mean_m"],
        "ransac_max_m": ransac["max_m"],
    }


def _describe_index(index_dir: Path) -> str:
    cfg_path = index_dir / "config.json"
    if not cfg_path.exists():
        return f"{index_dir} (not built yet)"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    aoi = cfg.get("aoi", {})
    return (
        f"{index_dir} (z{cfg.get('zoom')}, patches={cfg.get('num_patches')}, "
        f"bbox={aoi.get('min_lat', 0):.6f},{aoi.get('min_lon', 0):.6f},"
        f"{aoi.get('max_lat', 0):.6f},{aoi.get('max_lon', 0):.6f})"
    )


def _prompt_index_rebuild(args) -> None:
    index_dir = Path(args.index)
    print(f"\nCurrent index: {_describe_index(index_dir)}")
    has_index = (index_dir / "index.faiss").exists() and (index_dir / "config.json").exists()
    if has_index:
        ans = input("Keep existing index [K] or rebuild with a new bounding box [R]? [K/r]: ").strip().lower()
        if ans not in ("r", "rebuild"):
            return

    mode = input("Define AOI by [1] bbox (min_lat,min_lon,max_lat,max_lon) or [2] center + radius_m? [1/2]: ").strip()
    if mode == "2":
        lat, lon = _parse_latlon(input("Center lat,lon: ").strip())
        radius_m = float(input("Radius in meters (e.g. 1200): ").strip())
        aoi = AOI.from_center_radius(lat, lon, radius_m)
    else:
        raw = input("Bounding box (min_lat,min_lon,max_lat,max_lon): ").strip()
        parts = [float(p.strip()) for p in raw.split(",")]
        if len(parts) != 4:
            raise SystemExit("Bounding box must have 4 comma-separated floats.")
        aoi = AOI.from_bbox(*parts)

    cfg = IndexConfig()
    build_index(
        aoi=aoi,
        out_dir=index_dir,
        zoom=args.zoom or cfg.zoom,
        source=args.tile_source or cfg.source,
        patch_sizes=tuple(args.patch_sizes) if args.patch_sizes else cfg.patch_sizes,
        patch_stride=args.patch_stride or cfg.patch_stride,
        rotation_steps=args.rotation_steps or cfg.rotation_steps,
    )


def _prompt_videos() -> list[VideoSpec]:
    videos: list[VideoSpec] = []
    idx = 1
    while True:
        print(f"\n--- Video feed #{idx} ---")
        raw_src = input("Video path or stream URL: ").strip()
        if not raw_src:
            if videos:
                break
            raise SystemExit("At least one video feed is required.")
        source = str(Path(raw_src).expanduser()) if not raw_src.isdigit() and "://" not in raw_src else raw_src
        start_time = input("Start time (seconds like '95' or '1:35', default '0'): ").strip() or "0"
        _parse_time(start_time)
        gt_lat, gt_lon = _parse_latlon(input("Ground truth lat,lon (e.g. 28.463742, 77.492024): ").strip())
        default_name = Path(source).stem or f"feed_{idx}"
        name = input(f"Label for this run (default '{default_name}'): ").strip() or default_name
        videos.append(VideoSpec(source=source, start_time=start_time, gt_lat=gt_lat, gt_lon=gt_lon, name=name))
        idx += 1
        more = input("Add another video feed? [y/N]: ").strip().lower()
        if more not in ("y", "yes"):
            break
    return videos


def _maybe_rebuild_from_flags(args) -> None:
    index_dir = Path(args.index)
    aoi = None
    if args.bbox:
        parts = [float(p.strip()) for p in args.bbox.split(",")]
        if len(parts) != 4:
            raise SystemExit("--bbox must be min_lat,min_lon,max_lat,max_lon")
        aoi = AOI.from_bbox(*parts)
    elif args.center_lat is not None or args.center_lon is not None or args.radius_m is not None:
        if args.center_lat is None or args.center_lon is None or args.radius_m is None:
            raise SystemExit("--center-lat, --center-lon, and --radius-m must be provided together")
        aoi = AOI.from_center_radius(args.center_lat, args.center_lon, args.radius_m)

    if aoi is not None:
        cfg = IndexConfig()
        build_index(
            aoi=aoi,
            out_dir=index_dir,
            zoom=args.zoom or cfg.zoom,
            source=args.tile_source or cfg.source,
            patch_sizes=tuple(args.patch_sizes) if args.patch_sizes else cfg.patch_sizes,
            patch_stride=args.patch_stride or cfg.patch_stride,
            rotation_steps=args.rotation_steps or cfg.rotation_steps,
        )


def _write_outputs(out_dir: Path, results: list[dict], index_dir: Path, locate_params: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "name",
        "source",
        "start_time",
        "gt_lat",
        "gt_lon",
        "frames_total",
        "frames_matched",
        "ok_count",
        "min_m",
        "median_m",
        "mean_m",
        "max_m",
        "ransac_count",
        "ransac_min_m",
        "ransac_median_m",
        "ransac_mean_m",
        "ransac_max_m",
        "track_csv",
    ]

    csv_path = out_dir / "summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)

    json_path = out_dir / "summary.json"
    payload = {
        "index": str(index_dir),
        "locate_params": locate_params,
        "videos": results,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _fmt(val) -> str:
        return "-" if val is None else f"{val:.1f}"

    md_lines = [
        "# Video Evaluation Summary",
        "",
        f"- **Index:** `{_describe_index(index_dir)}`",
        f"- **Crop sizes:** `{locate_params['crop_sizes'] or 'auto'}` | **Interval:** `{locate_params['interval']}s` | **Refine:** `{locate_params['refine']}` (min_inliers={locate_params['min_inliers']}) | **Max speed:** `{locate_params['max_speed_mps']} m/s`",
        "",
        "| Video | Start | Matched | Min (m) | Median (m) | Mean (m) | Max (m) | RANSAC N | RANSAC Min | RANSAC Median | RANSAC Mean | RANSAC Max |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| {r['name']} | {r['start_time']} | {r['frames_matched']}/{r['frames_total']} | "
            f"{_fmt(r['min_m'])} | {_fmt(r['median_m'])} | {_fmt(r['mean_m'])} | {_fmt(r['max_m'])} | "
            f"{r['ransac_count']} | {_fmt(r['ransac_min_m'])} | {_fmt(r['ransac_median_m'])} | {_fmt(r['ransac_mean_m'])} | {_fmt(r['ransac_max_m'])} |"
        )
    md_path = out_dir / "summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(md_lines))
    log.info("saved summary | csv=%s json=%s md=%s", csv_path, json_path, md_path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate geoloc on one or more video feeds against ground truth.")
    p.add_argument("--index", default="data/index", help="Path to FAISS index directory (default: data/index)")
    p.add_argument("--bbox", help="Rebuild index with bbox: min_lat,min_lon,max_lat,max_lon")
    p.add_argument("--center-lat", type=float)
    p.add_argument("--center-lon", type=float)
    p.add_argument("--radius-m", type=float)
    p.add_argument("--zoom", type=int, default=IndexConfig.zoom)
    p.add_argument("--tile-source", default=IndexConfig.source, choices=["esri", "osm"])
    p.add_argument("--patch-sizes", type=int, nargs="+", default=list(IndexConfig.patch_sizes))
    p.add_argument("--patch-stride", type=int, default=IndexConfig.patch_stride)
    p.add_argument("--rotation-steps", type=int, default=IndexConfig.rotation_steps)

    p.add_argument("--video", action="append", help="Video spec: 'source|start_time|lat,lon[|name]' (repeatable)")
    p.add_argument("--config", help="JSON file with list of {source, start_time, gt_lat, gt_lon, name}")
    p.add_argument("--interactive", action="store_true", help="Prompt interactively for index bbox and video feeds")
    p.add_argument("--out", default="results/eval_videos", help="Output directory for summary files and tracks")

    p.add_argument("--interval", type=float, default=LocateConfig.interval_sec)
    p.add_argument("--crop-sizes", type=int, nargs="+", default=None, help="Query crop side lengths (auto: closest of 720p/1080p/4k profiles; explicit value overrides)")
    p.add_argument("--crop-stride-ratio", type=float, default=LocateConfig.crop_stride_ratio)
    p.add_argument("--topk", type=int, default=LocateConfig.topk)
    p.add_argument("--max-crops", type=int, default=LocateConfig.max_crops)
    p.add_argument("--embed-batch", type=int, default=LocateConfig.embed_batch)
    p.add_argument("--vote-radius-m", type=float, default=LocateConfig.vote_radius_m)
    p.add_argument("--min-confidence", type=float, default=LocateConfig.min_confidence)
    p.add_argument("--refine", action=argparse.BooleanOptionalAction, default=LocateConfig.refine)
    p.add_argument("--refine-topn", type=int, default=LocateConfig.refine_topn)
    p.add_argument("--min-inliers", type=int, default=LocateConfig.min_inliers)
    p.add_argument("--max-error-m", type=float, default=LocateConfig.max_error_m)
    p.add_argument("--max-speed-mps", type=float, default=LocateConfig.max_speed_mps)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG","INFO","WARNING","ERROR"])
    p.add_argument("--log-file", default=None, help="Also write logs to this file")
    p.add_argument("--json", dest="json_out", action="store_true", help="Also emit one JSON result line per frame to stdout")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    _setup_logging(args.log_level, args.log_file)
    out_dir = Path(args.out)
    log.info("eval start | index=%s out=%s", args.index, out_dir)

    videos: list[VideoSpec] = []
    if args.config:
        raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
        for item in raw:
            videos.append(
                VideoSpec(
                    source=str(Path(item["source"]).expanduser()) if "://" not in str(item["source"]) else str(item["source"]),
                    start_time=str(item.get("start_time", "0")),
                    gt_lat=float(item["gt_lat"]),
                    gt_lon=float(item["gt_lon"]),
                    name=str(item.get("name") or Path(item["source"]).stem),
                )
            )
    if args.video:
        for spec in args.video:
            videos.append(_parse_video_flag(spec))

    if args.interactive or not videos:
        _prompt_index_rebuild(args)
        if not videos:
            videos = _prompt_videos()
    else:
        _maybe_rebuild_from_flags(args)

    index_dir = Path(args.index)
    if not (index_dir / "index.faiss").exists():
        raise SystemExit(f"Index not found at {index_dir}. Provide --bbox or run interactively to build it.")

    locate_params = {
        "interval": args.interval,
        "crop_sizes": args.crop_sizes,
        "refine": args.refine,
        "min_inliers": args.min_inliers,
        "max_error_m": args.max_error_m,
        "max_speed_mps": args.max_speed_mps,
        "max_frames": args.max_frames,
    }

    summary_rows: list[dict] = []
    used_names: dict[str, int] = {}
    for v in videos:
        cnt = used_names.get(v.name, 0) + 1
        used_names[v.name] = cnt
        run_name = v.name if cnt == 1 else f"{v.name}_{cnt}"
        run_out = out_dir / run_name
        log.info("=== Evaluating '%s' (%s, start=%s, gt=%.6f,%.6f) ===", run_name, v.source, v.start_time, v.gt_lat, v.gt_lon)

        locate_args = SimpleNamespace(
            source=v.source,
            source_type="live" if "://" in v.source or v.source.isdigit() else "mp4",
            index=str(index_dir),
            interval=args.interval,
            start_time=v.start_time,
            out=str(run_out),
            crop_sizes=args.crop_sizes,
            crop_stride_ratio=args.crop_stride_ratio,
            topk=args.topk,
            max_crops=args.max_crops,
            embed_batch=args.embed_batch,
            vote_radius_m=args.vote_radius_m,
            min_confidence=args.min_confidence,
            refine=args.refine,
            refine_topn=args.refine_topn,
            min_inliers=args.min_inliers,
            max_error_m=args.max_error_m,
            max_speed_mps=args.max_speed_mps,
            max_frames=args.max_frames,
            log_level=args.log_level,
            log_file=args.log_file,
            json_out=args.json_out,
        )
        rows = run_locate(locate_args)
        metrics = _evaluate_rows(rows, v.gt_lat, v.gt_lon)
        log.info(
            "result '%s' | matched=%s/%s ok=%s min=%sm median=%sm mean=%sm max=%sm ransac=%s (min=%s med=%s mean=%s max=%s)",
            run_name,
            metrics["frames_matched"], metrics["frames_total"], metrics["ok_count"],
            metrics["min_m"], metrics["median_m"], metrics["mean_m"], metrics["max_m"],
            metrics["ransac_count"], metrics["ransac_min_m"], metrics["ransac_median_m"], metrics["ransac_mean_m"], metrics["ransac_max_m"],
        )
        summary_rows.append(
            {
                "name": run_name,
                **asdict(v),
                **metrics,
                "track_csv": str(run_out / "track.csv"),
            }
        )

    _write_outputs(out_dir, summary_rows, index_dir, locate_params)


if __name__ == "__main__":
    main()
