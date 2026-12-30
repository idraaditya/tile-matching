from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from geoloc.geo import destination_latlon, haversine_m
from sim.config import SimConfig
from sim.mosaic import Mosaic


@dataclass
class Pose:
    timestamp_s: float
    lat: float
    lon: float
    altitude_m: float
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    speed_mps: float
    heading_deg: float
    v_east_mps: float
    v_north_mps: float


def angle_diff_deg(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def bearing_to(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dlat = lat2 - lat1
    dlon = (lon2 - lon1) * math.cos(math.radians(lat1))
    return (math.degrees(math.atan2(dlon, dlat)) + 360.0) % 360.0


def footprint_m(altitude_m: float, fov_deg: float, aspect: float = 16.0 / 9.0) -> tuple[float, float]:
    w = 2.0 * altitude_m * math.tan(math.radians(fov_deg / 2.0))
    return w, w / aspect


def generate_flight(cfg: SimConfig, mosaic: Mosaic, seed: int | None = None) -> list[Pose]:
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    dt = 0.25
    n_samples = int(round(cfg.duration_s / cfg.interval_s)) + 1
    sample_times = [i * cfg.interval_s for i in range(n_samples)]

    max_w, max_h = footprint_m(cfg.altitude_max_m, cfg.fov_deg, cfg.frame_w / cfg.frame_h)
    diag = math.hypot(max_w, max_h)
    safe_r = min(cfg.radius_m, mosaic.safe_radius_m(cfg.center_lat, diag))

    lat, lon = cfg.center_lat, cfg.center_lon
    heading = float(rng.uniform(0, 360))
    yaw = float(rng.uniform(0, 360)) if cfg.yaw_free else float(cfg.yaw_start_deg)
    pitch = 0.0
    roll = 0.0

    alt_mid = (cfg.altitude_min_m + cfg.altitude_max_m) / 2.0
    alt_amp = (cfg.altitude_max_m - cfg.altitude_min_m) / 2.0
    spd_mid = (cfg.speed_min_mps + cfg.speed_max_mps) / 2.0
    spd_amp = (cfg.speed_max_mps - cfg.speed_min_mps) / 2.0
    alt_phase = float(rng.uniform(0, 2 * math.pi))
    spd_phase = float(rng.uniform(0, 2 * math.pi))
    alt_period = float(rng.uniform(28.0, 55.0))
    spd_period = float(rng.uniform(20.0, 40.0))

    poses: list[Pose] = []
    next_sample = 0
    t = 0.0
    while next_sample < len(sample_times) and t <= sample_times[-1] + 1e-9:
        if next_sample < len(sample_times) and abs(t - sample_times[next_sample]) < 1e-6:
            alt = alt_mid + alt_amp * math.sin(2 * math.pi * t / alt_period + alt_phase)
            alt = max(cfg.altitude_min_m, min(cfg.altitude_max_m, alt))
            spd = spd_mid + spd_amp * math.sin(2 * math.pi * t / spd_period + spd_phase)
            spd = max(cfg.speed_min_mps, min(cfg.speed_max_mps, spd))
            hr = math.radians(heading)
            poses.append(
                Pose(
                    timestamp_s=float(t),
                    lat=lat,
                    lon=lon,
                    altitude_m=float(alt),
                    yaw_deg=float(yaw % 360.0),
                    pitch_deg=float(pitch),
                    roll_deg=float(roll),
                    speed_mps=float(spd),
                    heading_deg=float(heading % 360.0),
                    v_east_mps=float(spd * math.sin(hr)),
                    v_north_mps=float(spd * math.cos(hr)),
                )
            )
            next_sample += 1

        # advance state by dt
        dist_center = haversine_m(lat, lon, cfg.center_lat, cfg.center_lon)
        if dist_center > 0.65 * safe_r:
            to_center = bearing_to(lat, lon, cfg.center_lat, cfg.center_lon)
            strength = min(1.0, (dist_center - 0.65 * safe_r) / (0.35 * safe_r + 1e-6))
            heading += strength * angle_diff_deg(to_center, heading) * min(1.0, dt * 1.2)
        heading += float(rng.normal(0.0, 18.0 * math.sqrt(dt)))
        heading %= 360.0

        if cfg.yaw_free:
            yaw += float(rng.normal(0.0, cfg.yaw_rate_sigma_deg_s * math.sqrt(dt)))
            yaw %= 360.0

        if cfg.tilt_enabled:
            # smooth bounded random walk
            pitch += float(rng.normal(0.0, 1.2 * math.sqrt(dt))) - 0.25 * pitch * dt
            roll += float(rng.normal(0.0, 1.2 * math.sqrt(dt))) - 0.25 * roll * dt
            pitch = max(-cfg.tilt_max_deg, min(cfg.tilt_max_deg, pitch))
            roll = max(-cfg.tilt_max_deg, min(cfg.tilt_max_deg, roll))

        alt = alt_mid + alt_amp * math.sin(2 * math.pi * (t + dt) / alt_period + alt_phase)
        alt = max(cfg.altitude_min_m, min(cfg.altitude_max_m, alt))
        spd = spd_mid + spd_amp * math.sin(2 * math.pi * (t + dt) / spd_period + spd_phase)
        spd = max(cfg.speed_min_mps, min(cfg.speed_max_mps, spd))
        lat, lon = destination_latlon(lat, lon, heading, spd * dt)
        t += dt

    return poses
