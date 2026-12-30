from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SimConfig:
    center_lat: float = 28.6139
    center_lon: float = 77.2090
    radius_m: float = 250.0
    zoom: int = 19
    duration_s: float = 60.0
    interval_s: float = 5.0
    video_fps: float = 0.2
    frame_w: int = 1920
    frame_h: int = 1080
    fov_deg: float = 84.0
    altitude_min_m: float = 50.0
    altitude_max_m: float = 100.0
    speed_min_mps: float = 5.0
    speed_max_mps: float = 12.0
    shutter_s: float = 1.0 / 60.0
    yaw_rate_sigma_deg_s: float = 25.0
    yaw_start_deg: float = 0.0
    yaw_free: bool = False
    tilt_max_deg: float = 3.0
    blur_scale: float = 1.0
    noise_sigma: float = 4.0
    defocus_px: float = 0.7
    vignette: float = 0.14
    exposure_shift: float = 0.06
    color_shift: float = 0.05
    haze: float = 0.02
    appearance: bool = False
    tilt_enabled: bool = False
    blur_enabled: bool = False
    seed: int = 42
    out_dir: str = "results/sim"
    index_dir: str = "data/index"


PRESETS: dict[str, dict] = {
    "clean": {
        "yaw_free": False,
        "yaw_rate_sigma_deg_s": 0.0,
        "yaw_start_deg": 0.0,
        "blur_enabled": False,
        "tilt_enabled": False,
        "appearance": False,
    },
    "rotation": {
        "yaw_free": True,
        "yaw_rate_sigma_deg_s": 45.0,
        "blur_enabled": False,
        "tilt_enabled": False,
        "appearance": False,
    },
    "motion_blur": {
        "yaw_free": False,
        "yaw_rate_sigma_deg_s": 0.0,
        "blur_enabled": True,
        "shutter_s": 1.0 / 60.0,
        "tilt_enabled": False,
        "appearance": False,
    },
    "tilt": {
        "yaw_free": False,
        "yaw_rate_sigma_deg_s": 0.0,
        "blur_enabled": False,
        "tilt_enabled": True,
        "tilt_max_deg": 3.0,
        "appearance": False,
    },
    "appearance": {
        "yaw_free": False,
        "yaw_rate_sigma_deg_s": 0.0,
        "blur_enabled": False,
        "tilt_enabled": False,
        "appearance": True,
        "noise_sigma": 6.0,
        "defocus_px": 0.9,
        "vignette": 0.18,
        "exposure_shift": 0.10,
        "color_shift": 0.08,
        "haze": 0.03,
    },
    "full": {
        "yaw_free": True,
        "yaw_rate_sigma_deg_s": 35.0,
        "blur_enabled": True,
        "shutter_s": 1.0 / 60.0,
        "tilt_enabled": True,
        "tilt_max_deg": 3.0,
        "appearance": True,
        "noise_sigma": 5.0,
        "defocus_px": 0.8,
        "vignette": 0.15,
        "exposure_shift": 0.08,
        "color_shift": 0.06,
        "haze": 0.02,
    },
    "stress": {
        "yaw_free": True,
        "yaw_rate_sigma_deg_s": 60.0,
        "blur_enabled": True,
        "shutter_s": 1.0 / 20.0,
        "tilt_enabled": True,
        "tilt_max_deg": 5.0,
        "appearance": True,
        "noise_sigma": 10.0,
        "defocus_px": 1.4,
        "vignette": 0.25,
        "exposure_shift": 0.16,
        "color_shift": 0.14,
        "haze": 0.06,
        "speed_min_mps": 8.0,
        "speed_max_mps": 14.0,
    },
}

PRESET_ORDER = ["clean", "rotation", "motion_blur", "tilt", "appearance", "full", "stress"]


def config_for_preset(base: SimConfig, preset: str) -> SimConfig:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Available: {list(PRESETS)}")
    return SimConfig(**{**base.__dict__, **PRESETS[preset]})
