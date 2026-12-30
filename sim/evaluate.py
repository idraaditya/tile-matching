from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from geoloc.cli import run_locate
from geoloc.geo import haversine_m
from sim.config import PRESET_ORDER, SimConfig, config_for_preset
from sim.flight import generate_flight
from sim.mosaic import Mosaic
from sim.render import render_frame, write_video


def _locate_args(source: str | Path, index_dir: str | Path, out_dir: str | Path, interval: float) -> argparse.Namespace:
    return argparse.Namespace(
        source=str(source),
        source_type="mp4",
        index=str(index_dir),
        interval=interval,
        start_time=None,
        out=str(out_dir),
        crop_sizes=None,
        crop_stride_ratio=None,
        topk=None,
        max_crops=None,
        embed_batch=None,
        vote_radius_m=None,
        min_confidence=None,
        refine=True,
        min_inliers=None,
        refine_topn=None,
        max_error_m=50.0,
        max_frames=None,
    )


def _write_gt(path: Path, poses, blur_px: list[float]) -> None:
    fields = [
        "timestamp_s",
        "lat",
        "lon",
        "altitude_m",
        "yaw_deg",
        "pitch_deg",
        "roll_deg",
        "speed_mps",
        "heading_deg",
        "blur_px",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for p, b in zip(poses, blur_px):
            w.writerow(
                {
                    "timestamp_s": round(p.timestamp_s, 3),
                    "lat": round(p.lat, 7),
                    "lon": round(p.lon, 7),
                    "altitude_m": round(p.altitude_m, 2),
                    "yaw_deg": round(p.yaw_deg, 2),
                    "pitch_deg": round(p.pitch_deg, 2),
                    "roll_deg": round(p.roll_deg, 2),
                    "speed_mps": round(p.speed_mps, 2),
                    "heading_deg": round(p.heading_deg, 2),
                    "blur_px": round(b, 2),
                }
            )


def compute_metrics(records: list[dict]) -> dict:
    if not records:
        return {"n": 0}
    errs = np.array([r["error_m"] for r in records], dtype=np.float64)
    conf = np.array([r["confidence_m"] for r in records], dtype=np.float64)
    status_counts: dict[str, int] = {}
    method_counts: dict[str, int] = {}
    for r in records:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
        method_counts[r["method"]] = method_counts.get(r["method"], 0) + 1
    return {
        "n": len(records),
        "mean_m": round(float(errs.mean()), 2),
        "median_m": round(float(np.median(errs)), 2),
        "p90_m": round(float(np.percentile(errs, 90)), 2),
        "p95_m": round(float(np.percentile(errs, 95)), 2),
        "max_m": round(float(errs.max()), 2),
        "within_10m_pct": round(float((errs <= 10.0).mean() * 100), 1),
        "within_50m_pct": round(float((errs <= 50.0).mean() * 100), 1),
        "within_100m_pct": round(float((errs <= 100.0).mean() * 100), 1),
        "confidence_calibrated_pct": round(float((errs <= conf).mean() * 100), 1),
        "status_counts": status_counts,
        "method_counts": method_counts,
        "avg_frame_time_s": round(float(np.mean([r["frame_time_s"] for r in records])), 3),
    }


def aggregate_metrics(results: list[dict], records: list[dict] | None = None, last: dict | None = None) -> dict:
    if not results:
        return {"n": 0}
    if records:
        out = compute_metrics(records)
    else:
        total_n = sum(r.get("n", 0) for r in results)
        numeric = [
            "mean_m",
            "median_m",
            "p90_m",
            "p95_m",
            "max_m",
            "within_10m_pct",
            "within_50m_pct",
            "within_100m_pct",
            "confidence_calibrated_pct",
            "avg_frame_time_s",
            "total_time_s",
        ]
        out = {"n": total_n}
        for k in numeric:
            vals = [float(r[k]) for r in results if k in r]
            if vals:
                out[k] = round(float(np.mean(vals)), 2)
        for key in ("status_counts", "method_counts"):
            merged: dict[str, int] = {}
            for r in results:
                for k, v in r.get(key, {}).items():
                    merged[k] = merged.get(k, 0) + int(v)
            out[key] = merged
    out["preset"] = results[0]["preset"]
    out["trials"] = len(results)
    ref = last or results[-1]
    out["video"] = ref.get("video")
    out["ground_truth"] = ref.get("ground_truth")
    out["eval_csv"] = ref.get("eval_csv")
    return out


def evaluate_preset(base_cfg: SimConfig, preset: str, mosaic: Mosaic, out_root: Path, preset_offset: int = 0) -> dict:
    cfg = config_for_preset(base_cfg, preset)
    seed = cfg.seed + preset_offset * 997
    poses = generate_flight(cfg, mosaic, seed=seed)
    rng = np.random.default_rng(seed + 17)
    frames, blur_px = [], []
    for pose in poses:
        frame, b = render_frame(mosaic, pose, cfg, rng)
        frames.append(frame)
        blur_px.append(b)

    preset_dir = out_root / preset
    preset_dir.mkdir(parents=True, exist_ok=True)
    video_path = preset_dir / "sim_video.mp4"
    write_video(frames, video_path, fps=cfg.video_fps)
    _write_gt(preset_dir / "ground_truth.csv", poses, blur_px)

    args = _locate_args(video_path, cfg.index_dir, preset_dir / "locate", cfg.interval_s)
    t0 = time.perf_counter()
    rows = run_locate(args)
    elapsed = time.perf_counter() - t0
    avg_frame_time = elapsed / max(1, len(rows))

    truth_by_t = {round(p.timestamp_s, 3): (idx, p) for idx, p in enumerate(poses)}
    records = []
    for row in rows:
        t = round(float(row["timestamp_s"]), 3)
        match = truth_by_t.get(t)
        if match is None:
            idx = min(range(len(poses)), key=lambda i: abs(poses[i].timestamp_s - t))
            p = poses[idx]
        else:
            idx, p = match
        err = haversine_m(p.lat, p.lon, float(row["lat"]), float(row["lon"]))
        records.append(
            {
                "preset": preset,
                "timestamp_s": t,
                "truth_lat": round(p.lat, 7),
                "truth_lon": round(p.lon, 7),
                "est_lat": row["lat"],
                "est_lon": row["lon"],
                "error_m": round(err, 2),
                "confidence": row["confidence"],
                "confidence_m": row["confidence_m"],
                "status": row["status"],
                "method": row["method"],
                "match_patch_id": row["match_patch_id"],
                "frame_time_s": round(avg_frame_time, 3),
                "altitude_m": round(p.altitude_m, 2),
                "yaw_deg": round(p.yaw_deg, 2),
                "pitch_deg": round(p.pitch_deg, 2),
                "roll_deg": round(p.roll_deg, 2),
                "speed_mps": round(p.speed_mps, 2),
                "blur_px": round(blur_px[min(idx, len(blur_px) - 1)], 2),
            }
        )

    eval_path = preset_dir / "eval.csv"
    fields = list(records[0].keys()) if records else ["preset", "timestamp_s", "error_m"]
    with open(eval_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow(r)

    metrics = compute_metrics(records)
    metrics["preset"] = preset
    metrics["total_time_s"] = round(elapsed, 2)
    metrics["seed"] = seed
    metrics["video"] = str(video_path)
    metrics["ground_truth"] = str(preset_dir / "ground_truth.csv")
    metrics["eval_csv"] = str(eval_path)
    return {"metrics": metrics, "records": records}


def write_reports(results: list[dict], out_root: Path, cfg: SimConfig) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    report = {
        "config": {
            "center_lat": cfg.center_lat,
            "center_lon": cfg.center_lon,
            "radius_m": cfg.radius_m,
            "zoom": cfg.zoom,
            "duration_s": cfg.duration_s,
            "interval_s": cfg.interval_s,
            "fov_deg": cfg.fov_deg,
            "altitude_range_m": [cfg.altitude_min_m, cfg.altitude_max_m],
            "speed_range_mps": [cfg.speed_min_mps, cfg.speed_max_mps],
            "index_dir": cfg.index_dir,
            "seed": cfg.seed,
        },
        "presets": results,
    }
    (out_root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Drone Simulation Accuracy Report",
        "",
        f"AOI center ({cfg.center_lat}, {cfg.center_lon}), radius {cfg.radius_m} m, z{cfg.zoom}; "
        f"altitude {cfg.altitude_min_m}–{cfg.altitude_max_m} m, speed {cfg.speed_min_mps}–{cfg.speed_max_mps} m/s, "
        f"HFOV {cfg.fov_deg}°, {cfg.duration_s:.0f} s flight, fix every {cfg.interval_s:.0f} s, seed {cfg.seed}.",
        "",
        "| Preset | n | Mean (m) | Median (m) | P90 (m) | Max (m) | <=10m | <=50m | <=100m | ok% | Calib% | Methods |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        statuses = r.get("status_counts", {})
        ok_pct = round(100.0 * statuses.get("ok", 0) / max(1, r.get("n", 0)), 1)
        methods = ", ".join(f"{k}:{v}" for k, v in sorted(r.get("method_counts", {}).items()))
        lines.append(
            f"| {r['preset']} | {r.get('n', 0)} | {r.get('mean_m', '-')} | {r.get('median_m', '-')} | "
            f"{r.get('p90_m', '-')} | {r.get('max_m', '-')} | {r.get('within_10m_pct', '-')}% | "
            f"{r.get('within_50m_pct', '-')}% | {r.get('within_100m_pct', '-')}% | {ok_pct}% | "
            f"{r.get('confidence_calibrated_pct', '-')}% | {methods} |"
        )
    lines += [
        "",
        "Preset progression: `clean` (sub-pixel position + scale) → `rotation` (yaw) → `motion_blur` → "
        "`tilt` (pitch/roll) → `appearance` (noise/exposure/vignette/compression) → `full` (all) → `stress` (extreme).",
        "",
        "Note: ground truth and reference come from the same tile source; appearance shifts partially emulate "
        "the drone-vs-satellite domain gap but cross-sensor/season differences are not fully captured.",
        "",
    ]
    (out_root / "report.md").write_text("\n".join(lines), encoding="utf-8")
