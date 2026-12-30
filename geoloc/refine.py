from __future__ import annotations

import cv2
import numpy as np

from .geo import haversine_m, pixel_in_tile_to_latlon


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
    min_inliers: int = 8,
) -> dict | None:
    """Verify/refine a FAISS candidate using local features + RANSAC homography.
    Returns dict with lat,lon,confidence_m,inliers,method or None on failure.
    """
    tile_path = match_meta.get("tile_path")
    if not tile_path:
        return None
    ref = cv2.imread(tile_path, cv2.IMREAD_COLOR)
    if ref is None:
        return None

    px, py, pw, ph = (
        int(match_meta["px"]),
        int(match_meta["py"]),
        int(match_meta["pw"]),
        int(match_meta["ph"]),
    )
    margin = max(pw, ph) * 2
    x1 = max(0, px - margin)
    y1 = max(0, py - margin)
    x2 = min(ref.shape[1], px + pw + margin)
    y2 = min(ref.shape[0], py + ph + margin)
    ref_crop = ref[y1:y2, x1:x2]
    if ref_crop.size == 0:
        return None

    q = cv2.resize(frame_bgr, (ref_crop.shape[1], ref_crop.shape[0]), interpolation=cv2.INTER_AREA)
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
        best = (H, inliers, len(good), detector)
        break

    if best is None:
        return None

    H, inliers, n_good, detector = best
    hq, wq = q.shape[:2]
    center = np.float32([[wq / 2.0, hq / 2.0]]).reshape(-1, 1, 2)
    mapped = cv2.perspectiveTransform(center, H)
    tile_px = max(0, min(ref.shape[1] - 1, x1 + float(mapped[0, 0, 0])))
    tile_py = max(0, min(ref.shape[0] - 1, y1 + float(mapped[0, 0, 1])))

    lat, lon = pixel_in_tile_to_latlon(
        int(match_meta["tile_x"]),
        int(match_meta["tile_y"]),
        tile_px,
        tile_py,
        int(match_meta["z"]),
        tile_size=ref.shape[1],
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
