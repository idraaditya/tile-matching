from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .geo import haversine_m, pixel_in_tile_to_latlon


def _load_3x3_neighborhood(tile_path: str, tx: int, ty: int, z: int) -> tuple[np.ndarray | None, int, int, int]:
    """Stitch the 3x3 tile neighborhood around (tx, ty).

    Returns (stitched_bgr, origin_x, origin_y, tile_size) where (origin_x, origin_y)
    is the top-left pixel of tile (tx, ty) inside `stitched_bgr`.
    """
    center = cv2.imread(tile_path, cv2.IMREAD_COLOR)
    if center is None:
        return None, 0, 0, 0
    ts = center.shape[1]
    tiles_dir = Path(tile_path).parent

    stitched = np.zeros((ts * 3, ts * 3, 3), dtype=np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                img = center
            else:
                p = tiles_dir / f"z{z}_x{tx + dx}_y{ty + dy}.png"
                img = cv2.imread(str(p), cv2.IMREAD_COLOR) if p.exists() else None
            if img is not None and img.shape[0] == ts and img.shape[1] == ts:
                y0, x0 = (dy + 1) * ts, (dx + 1) * ts
                stitched[y0 : y0 + ts, x0 : x0 + ts] = img
    return stitched, ts, ts, ts


def _is_valid_homography(H: np.ndarray, wq: int, hq: int, wr: int, hr: int) -> bool:
    """Reject degenerate, reflected, or wildly distorted homographies."""
    if abs(H[2, 2]) < 1e-8:
        return False
    Hn = H / H[2, 2]

    # Reject extreme perspective tilt
    if abs(Hn[2, 0]) * wq + abs(Hn[2, 1]) * hq >= 0.5:
        return False

    A = Hn[:2, :2]
    if np.linalg.det(A) <= 0.0:
        return False

    sv = np.linalg.svd(A, compute_uv=False)
    s1, s2 = float(sv[0]), float(sv[1])
    if s2 < 0.2 or s1 > 5.0 or (s1 / max(s2, 1e-6)) > 2.5:
        return False

    center = np.float32([[[wq / 2.0, hq / 2.0]]])
    mapped_c = cv2.perspectiveTransform(center, Hn)[0, 0]
    if not (0.0 <= mapped_c[0] < wr and 0.0 <= mapped_c[1] < hr):
        return False

    corners = np.float32([[[0, 0]], [[wq, 0]], [[wq, hq]], [[0, hq]]])
    mc = cv2.perspectiveTransform(corners, Hn).reshape(-1, 2)
    if not cv2.isContourConvex(mc.astype(np.float32)):
        return False
    area = float(cv2.contourArea(mc.astype(np.float32)))
    ref_area = float(wr * hr)
    if area < 0.04 * ref_area or area > 4.0 * ref_area:
        return False
    return True


def _match_features(q_gray: np.ndarray, r_gray: np.ndarray, detector: str = "sift"):
    if detector == "sift" and hasattr(cv2, "SIFT_create"):
        det = cv2.SIFT_create(3000)
        norm = cv2.NORM_L2
        ratio = 0.75
    else:
        det = cv2.ORB_create(3000)
        norm = cv2.NORM_HAMMING
        ratio = 0.78
    k1, d1 = det.detectAndCompute(q_gray, None)
    k2, d2 = det.detectAndCompute(r_gray, None)
    if d1 is None or d2 is None or len(k1) < 6 or len(k2) < 6:
        return [], None, None
    knn = cv2.BFMatcher(norm).knnMatch(d1, d2, k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    return good, k1, k2


def refine_with_orb(
    frame_bgr: np.ndarray,
    match_meta: dict,
    est_lat: float,
    est_lon: float,
    min_inliers: int = 15,
) -> dict | None:
    """Verify/refine a FAISS candidate using local features + RANSAC homography.
    Returns dict with lat,lon,confidence_m,inliers,method or None on failure.
    """
    tile_path = match_meta.get("tile_path")
    if not tile_path:
        return None
    tx = int(match_meta["tile_x"])
    ty = int(match_meta["tile_y"])
    z = int(match_meta["z"])
    ref, ox, oy, tile_size = _load_3x3_neighborhood(tile_path, tx, ty, z)
    if ref is None:
        return None

    px, py, pw, ph = (
        int(match_meta["px"]),
        int(match_meta["py"]),
        int(match_meta["pw"]),
        int(match_meta["ph"]),
    )
    margin = max(pw, ph, tile_size)
    x1 = max(0, ox + px - margin)
    y1 = max(0, oy + py - margin)
    x2 = min(ref.shape[1], ox + px + pw + margin)
    y2 = min(ref.shape[0], oy + py + ph + margin)
    ref_crop = ref[y1:y2, x1:x2]
    if ref_crop.size == 0:
        return None

    fh, fw = frame_bgr.shape[:2]
    scale = min(ref_crop.shape[1] / max(1, fw), ref_crop.shape[0] / max(1, fh))
    qw = max(32, int(round(fw * scale)))
    qh = max(32, int(round(fh * scale)))
    q = cv2.resize(frame_bgr, (qw, qh), interpolation=cv2.INTER_AREA)
    q_gray = cv2.cvtColor(q, cv2.COLOR_BGR2GRAY)
    r_gray = cv2.cvtColor(ref_crop, cv2.COLOR_BGR2GRAY)

    best = None
    for detector in ("sift", "orb"):
        good, k1, k2 = _match_features(q_gray, r_gray, detector)
        if len(good) < min_inliers:
            continue
        src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None or mask is None:
            continue
        inliers = int(mask.sum())
        if inliers < min_inliers:
            continue
        if not _is_valid_homography(H, qw, qh, ref_crop.shape[1], ref_crop.shape[0]):
            continue
        best = (H, inliers, len(good), detector)
        break

    if best is None:
        return None

    H, inliers, n_good, detector = best
    center = np.float32([[qw / 2.0, qh / 2.0]]).reshape(-1, 1, 2)
    mapped = cv2.perspectiveTransform(center, H)
    # Coordinates relative to tile (tx, ty)'s top-left corner (ox, oy)
    rel_px = x1 + float(mapped[0, 0, 0]) - ox
    rel_py = y1 + float(mapped[0, 0, 1]) - oy

    lat, lon = pixel_in_tile_to_latlon(
        tx,
        ty,
        rel_px,
        rel_py,
        z,
        tile_size=tile_size,
    )

    err_m = haversine_m(est_lat, est_lon, lat, lon)
    if err_m > 500:
        return None
    inlier_ratio = inliers / max(1, n_good)
    confidence_m = max(5.0, 40.0 * (1.0 - inlier_ratio) + 5.0)
    return {
        "lat": lat,
        "lon": lon,
        "confidence_m": confidence_m,
        "inliers": inliers,
        "inlier_ratio": inlier_ratio,
        "method": f"faiss+{detector}_ransac",
        "refine_shift_m": err_m,
    }
