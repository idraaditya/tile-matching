from __future__ import annotations

import argparse

import logging
from geoloc.cli import _setup_logging, cmd_build_index
from geoloc.indexer import load_index
from sim.config import PRESET_ORDER, SimConfig
from sim.evaluate import aggregate_metrics, evaluate_preset, write_reports
from sim.mosaic import load_mosaic


def cmd_run(args) -> None:
    _setup_logging(getattr(args, "log_level", "INFO"), getattr(args, "log_file", None))
    cfg = SimConfig(
        center_lat=args.center_lat,
        center_lon=args.center_lon,
        radius_m=args.radius_m,
        zoom=args.zoom,
        duration_s=args.duration,
        interval_s=args.interval,
        fov_deg=args.fov,
        altitude_min_m=args.alt_min,
        altitude_max_m=args.alt_max,
        speed_min_mps=args.speed_min,
        speed_max_mps=args.speed_max,
        seed=args.seed,
        out_dir=args.out,
        index_dir=args.index,
    )

    from pathlib import Path

    index_path = Path(cfg.index_dir)
    if not (index_path / "index.faiss").exists():
        print(f"[sim] building index at {index_path} ...")
        cmd_build_index(
            argparse.Namespace(
                center_lat=cfg.center_lat,
                center_lon=cfg.center_lon,
                radius_m=cfg.radius_m,
                bbox=None,
                zoom=cfg.zoom,
                source="esri",
                tile_url=None,
                out=cfg.index_dir,
                patch_sizes=None,
                patch_stride=None,
                embed_model=None,
                embed_batch=None,
                max_tiles=400,
                force_download=False,
                rotation_steps=8,
            )
        )

    _, _, index_cfg = load_index(index_path)
    mosaic = load_mosaic(index_cfg["tiles_dir"], zoom=int(index_cfg["zoom"]))
    print(f"[sim] mosaic {mosaic.image.shape[1]}x{mosaic.image.shape[0]} px, tiles={len(mosaic.present_tiles)}, z={mosaic.zoom}")

    presets = PRESET_ORDER if args.preset == "all" else [args.preset]
    out_root = Path(cfg.out_dir)
    results_by_preset: dict[str, list[dict]] = {p: [] for p in presets}
    records_by_preset: dict[str, list[dict]] = {p: [] for p in presets}
    for trial in range(args.trials):
        for i, preset in enumerate(presets):
            offset = trial * len(PRESET_ORDER) + i
            print(f"[sim] preset={preset} trial={trial + 1}/{args.trials} ...")
            out = evaluate_preset(cfg, preset, mosaic, out_root, preset_offset=offset)
            r, records = out["metrics"], out["records"]
            results_by_preset[preset].append(r)
            records_by_preset[preset].extend(records)
            print(
                f"[sim] {preset}: n={r['n']} mean={r['mean_m']}m median={r['median_m']}m "
                f"p90={r['p90_m']}m max={r['max_m']}m <=50m={r['within_50m_pct']}% "
                f"methods={r['method_counts']}"
            )

    results = [
        aggregate_metrics(results_by_preset[p], records_by_preset[p], results_by_preset[p][-1])
        for p in presets
    ]

    write_reports(results, out_root, cfg)
    print(f"[sim] report: {out_root / 'report.md'}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sim", description="Realistic drone-simulation accuracy benchmark for geoloc")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="Generate simulated drone footage and evaluate accuracy")
    r.add_argument("--index", default="data/index")
    r.add_argument("--out", default="results/sim")
    r.add_argument("--preset", default="all", choices=["all"] + PRESET_ORDER)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--trials", type=int, default=1)
    r.add_argument("--center-lat", type=float, default=28.6139)
    r.add_argument("--center-lon", type=float, default=77.2090)
    r.add_argument("--radius-m", type=float, default=250.0)
    r.add_argument("--zoom", type=int, default=19)
    r.add_argument("--duration", type=float, default=60.0)
    r.add_argument("--interval", type=float, default=5.0)
    r.add_argument("--fov", type=float, default=84.0)
    r.add_argument("--alt-min", type=float, default=50.0)
    r.add_argument("--alt-max", type=float, default=100.0)
    r.add_argument("--speed-min", type=float, default=5.0)
    r.add_argument("--speed-max", type=float, default=12.0)
    r.add_argument("--log-level", default="INFO", choices=["DEBUG","INFO","WARNING","ERROR"])
    r.add_argument("--log-file", default=None)
    r.set_defaults(func=cmd_run)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)
