from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from sim.config import SimConfig
from sim.flight import Pose, footprint_m
from sim.mosaic import Mosaic


def _motion_kernel(length_px: float, angle_rad: float) -> np.ndarray:
    k = max(3, int(round(length_px)) | 1)
    canvas = np.zeros((k, k), dtype=np.float32)
    c = (k - 1) / 2.0
    half = min(k / 2.0, max(length_px / 2.0, 0.75))
    dx = math.cos(angle_rad) * half
    dy = math.sin(angle_rad) * half
    p1 = (int(round(c - dx)), int(round(c - dy)))
    p2 = (int(round(c + dx)), int(round(c + dy)))
    cv2.line(canvas, p1, p2, 1.0, 1, lineType=cv2.LINE_8)
    total = canvas.sum()
    if total > 0:
        canvas /= total
    return canvas


def render_frame(mosaic: Mosaic, pose: Pose, cfg: SimConfig, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    W, H = cfg.frame_w, cfg.frame_h
    cx, cy = mosaic.latlon_to_mosaic_px(pose.lat, pose.lon)
    gsd = mosaic.gsd_m(pose.lat)
    w_m, h_m = footprint_m(pose.altitude_m, cfg.fov_deg, W / H)
    fw, fh = w_m / gsd, h_m / gsd
    s = W / max(fw, 1e-6)

    theta = math.radians(pose.yaw_deg)
    c, sn = math.cos(theta), math.sin(theta)
    inv_s = 1.0 / s
    a, b = c * inv_s, -sn * inv_s
    d, e = sn * inv_s, c * inv_s
    tx = cx - a * (W / 2.0) - b * (H / 2.0)
    ty = cy - d * (W / 2.0) - e * (H / 2.0)
    H_yaw = np.array([[a, b, tx], [d, e, ty], [0.0, 0.0, 1.0]], dtype=np.float64)

    if cfg.tilt_enabled:
        p = math.tan(math.radians(pose.pitch_deg)) * 0.25
        r = math.tan(math.radians(pose.roll_deg)) * 0.25
        sx = max(0.6, 1.0 / max(0.4, math.cos(math.radians(pose.roll_deg))))
        sy = max(0.6, 1.0 / max(0.4, math.cos(math.radians(pose.pitch_deg))))
        T = np.array([[sx, r, 0.0], [p, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        C = np.array([[1.0, 0.0, W / 2.0], [0.0, 1.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        Ci = np.array([[1.0, 0.0, -W / 2.0], [0.0, 1.0, -H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_total = H_yaw @ (C @ T @ Ci)
    else:
        H_total = H_yaw

    frame = cv2.warpPerspective(
        mosaic.image,
        H_total,
        (W, H),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    blur_px = 0.0
    if cfg.blur_enabled:
        # ground velocity in mosaic pixels -> output pixels via inverse of H_yaw linear part
        v_mx = pose.v_east_mps / gsd
        v_my = -pose.v_north_mps / gsd
        du = s * (c * v_mx + sn * v_my)
        dv = s * (-sn * v_mx + c * v_my)
        blur_px = math.hypot(du, dv) * cfg.shutter_s * cfg.blur_scale
        if blur_px >= 1.0:
            kernel = _motion_kernel(blur_px, math.atan2(dv, du))
            frame = cv2.filter2D(frame, -1, kernel)

    if cfg.appearance:
        f = frame.astype(np.float32)
        if cfg.defocus_px > 0:
            f = cv2.GaussianBlur(f, (0, 0), cfg.defocus_px)

        exp = float(rng.uniform(-cfg.exposure_shift, cfg.exposure_shift))
        f *= 1.0 + exp

        cs = float(rng.uniform(-cfg.color_shift, cfg.color_shift))
        gains = np.array([1.0 + cs, 1.0 + 0.3 * cs, 1.0 - 0.8 * cs], dtype=np.float32)
        f *= gains.reshape(1, 1, 3)

        gray = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        sat = 1.0 + float(rng.uniform(-0.12, 0.12))
        f = f * sat + gray[:, :, None] * (1.0 - sat)

        if cfg.haze > 0:
            hz = float(rng.uniform(0.0, cfg.haze * 2.0))
            f = f * (1.0 - hz) + np.array([225.0, 215.0, 200.0], dtype=np.float32) * hz

        gamma = 1.0 + float(rng.uniform(-0.06, 0.06))
        f = np.power(np.clip(f / 255.0, 0.0, 1.0), gamma) * 255.0

        if cfg.vignette > 0:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            nx = (xx - W / 2.0) / (W / 2.0)
            ny = (yy - H / 2.0) / (H / 2.0)
            r2 = (nx * nx + ny * ny) / 2.0
            vig = np.clip(1.0 - cfg.vignette * r2, 0.5, 1.0)
            f *= vig[:, :, None]

        if cfg.noise_sigma > 0:
            f += rng.normal(0.0, cfg.noise_sigma, f.shape).astype(np.float32)

        frame = np.clip(f, 0, 255).astype(np.uint8)

    return frame, float(blur_px)


def write_video(frames: list[np.ndarray], path: str | Path, fps: float = 0.2) -> None:
    if not frames:
        raise ValueError("No frames to write")
    h, w = frames[0].shape[:2]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {path}")
    try:
        for fr in frames:
            writer.write(fr)
    finally:
        writer.release()
