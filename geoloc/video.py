from __future__ import annotations

import cv2
from dataclasses import dataclass
from typing import Iterator


@dataclass
class FrameSample:
    frame_idx: int
    timestamp_s: float
    image_bgr: "object"


def _timestamp_s(cap, frame_idx: int, fps: float) -> float:
    # prefer CAP_PROP_POS_MSEC when available
    msec = cap.get(cv2.CAP_PROP_POS_MSEC)
    return (msec / 1000.0) if msec and msec > 0 else (frame_idx / fps)


def iter_video_frames(
    source: str | int,
    interval_sec: float = 5.0,
    max_frames: int | None = None,
    start_sec: float = 0.0,
) -> Iterator[FrameSample]:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1e-3:
        fps = 30.0

    frame_idx = 0
    need_anchor = False
    if start_sec > 0:
        # Fast keyframe seek. After set(), get(POS_MSEC) can report the previous
        # frame's time, so we do not trust it for frame_idx; instead we anchor on
        # the first frame actually read. If the seek did not land near the target
        # (unsupported seek / VFR container), rewind and scan exactly from frame 0.
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
        pos_sec = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if 0 < pos_sec and abs(pos_sec - start_sec) <= max(0.5, 2.0 / fps):
            need_anchor = True
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    next_t = float(start_sec)
    yielded = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = _timestamp_s(cap, frame_idx, fps)
        if need_anchor:
            # Align the absolute frame index with this frame's true timestamp.
            frame_idx = int(round(t * fps))
            need_anchor = False
        first_frame = start_sec <= 0 and frame_idx == 0
        if t + 1e-6 >= next_t or first_frame:
            yield FrameSample(frame_idx=frame_idx, timestamp_s=float(t), image_bgr=frame)
            yielded += 1
            next_t = (t if first_frame else next_t) + interval_sec
            if max_frames is not None and yielded >= max_frames:
                break
        frame_idx += 1
    cap.release()