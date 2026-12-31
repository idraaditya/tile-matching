from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .embedder import Embedder, l2_normalize
from .geo import haversine_m


@dataclass
class MatchResult:
    lat: float
    lon: float
    confidence: float
    confidence_m: float
    method: str
    match_patch_id: int | None
    status: str
    candidates: list[dict]
    best_score: float = 0.0
    margin: float = 0.0
    crops_total: int = 0


_RESOLUTION_PROFILES = {
    720: (192, 256, 384, 512),
    1080: (256, 384, 512, 768),
    2160: (512, 768, 1024, 1536),
}


def crop_sizes_for_frame(h: int, w: int) -> tuple[int, ...]:
    ref = min(h, w)
    # shortcut: nearest standard profile by frame short side; non-standard inputs snap to 720p/1080p/4k.
    nearest = min(_RESOLUTION_PROFILES, key=lambda p: (abs(ref - p), -p))
    return _RESOLUTION_PROFILES[nearest]


def carve_query_crops(frame_bgr: np.ndarray, crop_sizes: tuple[int, ...] | None = None, stride_ratio: float = 0.5, max_crops: int = 48) -> list[dict]:
    h, w = frame_bgr.shape[:2]
    if crop_sizes is None:
        crop_sizes = crop_sizes_for_frame(h, w)
    crops = []
    # always include a downscaled full frame (the index is rotation-augmented,
    # so query-side rotation crops are not needed)
    full = cv2.resize(frame_bgr, (512, 512), interpolation=cv2.INTER_AREA)
    crops.append({"crop": full, "x": 0, "y": 0, "w": w, "h": h, "scale": "full"})

    for cs in crop_sizes:
        if cs > min(h, w):
            continue
        stride = max(32, int(cs * stride_ratio))
        ys = list(range(0, max(1, h - cs + 1), stride))
        xs = list(range(0, max(1, w - cs + 1), stride))
        # ensure coverage of bottom/right edges
        if ys[-1] != h - cs:
            ys.append(h - cs)
        if xs[-1] != w - cs:
            xs.append(w - cs)
        for y in ys:
            for x in xs:
                crops.append({"crop": frame_bgr[y : y + cs, x : x + cs], "x": x, "y": y, "w": cs, "h": cs, "scale": cs})

    # add center crops
    for cs in crop_sizes:
        if cs > min(h, w):
            continue
        x = (w - cs) // 2
        y = (h - cs) // 2
        crops.append({"crop": frame_bgr[y : y + cs, x : x + cs], "x": x, "y": y, "w": cs, "h": cs, "scale": f"center_{cs}"})

    # dedupe and limit
    seen = set()
    uniq = []
    for c in crops:
        k = (c["x"], c["y"], c["w"], c["h"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(c)
    # prioritize full + center + diverse sizes; keep max_crops
    if len(uniq) > max_crops:
        # keep full + centers then sample rest evenly
        priority = [
            c
            for c in uniq
            if c["scale"] == "full" or str(c["scale"]).startswith("center")
        ]
        prio_keys = {(c["x"], c["y"], c["w"], c["h"]) for c in priority}
        rest = [c for c in uniq if (c["x"], c["y"], c["w"], c["h"]) not in prio_keys]
        budget = max(0, max_crops - len(priority))
        step = max(1, len(rest) // max(1, budget))
        sampled = rest[::step][:budget]
        uniq = (priority + sampled)[:max_crops]
    return uniq


def _softmax_weights(scores: list[float], temperature: float = 0.04) -> list[float]:
    if not scores:
        return []
    mx = max(scores)
    return [float(np.exp((s - mx) / temperature)) for s in scores]


def _cluster_candidates(candidates: list[dict], radius_m: float, temperature: float = 0.04) -> list[dict]:
    scores = [c["score"] for c in candidates]
    weights = _softmax_weights(scores, temperature)
    for c, w in zip(candidates, weights):
        c["weight"] = w

    # greedy clustering by geo distance, ordered by raw similarity
    clusters = []
    for c in sorted(candidates, key=lambda x: x["score"], reverse=True):
        placed = False
        for cl in clusters:
            d = haversine_m(c["lat"], c["lon"], cl["lat"], cl["lon"])
            if d <= radius_m:
                cl["members"].append(c)
                wsum = sum(m["weight"] for m in cl["members"])
                cl["lat"] = sum(m["lat"] * m["weight"] for m in cl["members"]) / wsum
                cl["lon"] = sum(m["lon"] * m["weight"] for m in cl["members"]) / wsum
                cl["score"] = sum(m["weight"] for m in cl["members"]) / max(1.0, sum(weights))
                cl["best"] = max(cl["members"], key=lambda x: x["score"])
                placed = True
                break
        if not placed:
            clusters.append(
                {
                    "lat": c["lat"],
                    "lon": c["lon"],
                    "score": c["weight"] / max(1.0, sum(weights)),
                    "members": [c],
                    "best": c,
                }
            )
    clusters.sort(key=lambda x: x["score"], reverse=True)
    return clusters


def locate_frame(
    frame_bgr: np.ndarray,
    index,
    metadata: list[dict],
    embedder: Embedder,
    crop_sizes: tuple[int, ...] | None = None,
    crop_stride_ratio: float = 0.5,
    topk: int = 5,
    max_crops: int = 48,
    vote_radius_m: float = 60.0,
    min_confidence: float = 0.20,
    refine_topn: int = 3,
    index_rotations: int = 1,
    prior: tuple[float, float] | None = None,
    prior_radius_m: float | None = None,
) -> MatchResult:
    crops = carve_query_crops(frame_bgr, crop_sizes=crop_sizes, stride_ratio=crop_stride_ratio, max_crops=max_crops)
    imgs = [c["crop"] for c in crops]
    vecs = embedder.embed_bgr(imgs).astype(np.float32)
    import faiss

    faiss.normalize_L2(vecs)
    # a rotation-augmented index stores one vector per (patch, angle); search
    # deeper and keep the best-scoring angle per distinct patch
    search_k = min(index.ntotal, max(topk, topk * max(1, index_rotations)))
    scores, ids = index.search(vecs, search_k)

    candidates = []
    for i in range(len(crops)):
        best_by_patch: dict[int, dict] = {}
        for j in range(search_k):
            idx = int(ids[i, j])
            if idx < 0 or idx >= len(metadata):
                continue
            score = float(scores[i, j])
            m = metadata[idx]
            pid = int(m["patch_id"])
            prev = best_by_patch.get(pid)
            if prev is None or score > prev["score"]:
                best_by_patch[pid] = {
                    "score": score,
                    "lat": float(m["lat"]),
                    "lon": float(m["lon"]),
                    "patch_id": pid,
                    "tile_path": m.get("tile_path"),
                    "meta": m,
                    "crop_index": i,
                }
        ranked = sorted(best_by_patch.values(), key=lambda c: c["score"], reverse=True)[:topk]
        candidates.extend(ranked)

    if not candidates:
        return MatchResult(lat=0.0, lon=0.0, confidence=0.0, confidence_m=9999.0, method="none", match_patch_id=None, status="no_match", candidates=[], crops_total=len(crops))

    clusters = _cluster_candidates(candidates, radius_m=vote_radius_m)
    if prior is not None and prior_radius_m is not None and prior_radius_m > 0:
        local = [cl for cl in clusters if haversine_m(prior[0], prior[1], cl["lat"], cl["lon"]) <= prior_radius_m]
        if local:
            best = local[0]
            second = local[1] if len(local) > 1 else None
        else:
            best = clusters[0]
            second = clusters[1] if len(clusters) > 1 else None
    else:
        best = clusters[0]
        second = clusters[1] if len(clusters) > 1 else None

    # confidence from cluster evidence mass and similarity margin
    best_score = float(best["best"]["score"])
    second_score = float(second["best"]["score"]) if second else 0.0
    margin = max(0.0, best_score - second_score)
    mass = float(best["score"])
    confidence = float(max(0.0, min(1.0, 0.5 * best_score + 0.5 * mass + 0.8 * margin)))

    # rough error estimate (m): weighted spread of high-scoring members + confidence
    strong = [m for m in best["members"] if m["weight"] > 0.05 * max(c["weight"] for c in candidates)]
    member_dists = [haversine_m(best["lat"], best["lon"], m["lat"], m["lon"]) for m in strong]
    spread = float(np.median(member_dists)) if member_dists else 200.0
    confidence_m = float(max(10.0, spread + (1.0 - confidence) * 80.0))

    status = "ok" if confidence >= min_confidence and confidence_m <= 100.0 else "low_confidence"
    top_candidates = []
    seen_ids = set()
    for cl in [best, *clusters]:
        c = cl["best"]
        pid = int(c["patch_id"])
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        top_candidates.append(c)
        if len(top_candidates) >= max(1, refine_topn):
            break
    return MatchResult(
        lat=float(best["lat"]),
        lon=float(best["lon"]),
        confidence=confidence,
        confidence_m=confidence_m,
        method="faiss_vote",
        match_patch_id=int(best["best"]["patch_id"]),
        status=status,
        candidates=top_candidates,
        best_score=best_score,
        margin=margin,
        crops_total=len(crops),
    )
