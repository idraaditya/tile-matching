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

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1e-3:
            fps = 30.0

        frame_idx = 0
        need_anchor = False
        prefetched_frame = None
        if start_sec > 0:
            # Fast keyframe seek. OpenCV's get(POS_MSEC) is often stale right after
            # set(), so grab() one frame to read the true landed timestamp. Only
            # rewind to frame 0 if the seek failed or overshot start_sec.
            cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
            if cap.grab():
                pos_sec = _timestamp_s(cap, 0, fps)
                if 0 < pos_sec <= start_sec + max(0.5, 2.0 / fps):
                    frame_idx = int(round(pos_sec * fps))
                    if pos_sec + 1e-6 >= start_sec:
                        ok, prefetched_frame = cap.retrieve()
                        if not ok:
                            prefetched_frame = None
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        next_t = float(start_sec)
        yielded = 0
        while True:
            if prefetched_frame is not None:
                frame = prefetched_frame
                prefetched_frame = None
                t = _timestamp_s(cap, frame_idx, fps)
                ok = True
            else:
                # grab() skips YUV->BGR conversion and 4K buffer allocation on skipped frames
                ok = cap.grab()
                if not ok:
                    break
                t = _timestamp_s(cap, frame_idx, fps)
                if need_anchor:
                    frame_idx = int(round(t * fps))
                    need_anchor = False
                first_frame = start_sec <= 0 and frame_idx == 0
                if not (t + 1e-6 >= next_t or first_frame):
                    frame_idx += 1
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    break

            first_frame = start_sec <= 0 and frame_idx == 0
            if t + 1e-6 >= next_t or first_frame:
                yield FrameSample(frame_idx=frame_idx, timestamp_s=float(t), image_bgr=frame)
                yielded += 1
                next_t = (t if first_frame else next_t) + interval_sec
                if max_frames is not None and yielded >= max_frames:
                    break
            frame_idx += 1
    finally:
        cap.release()