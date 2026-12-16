"""Video probing: per-frame timestamps and a cheap motion-energy signal used for auto-sync."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np


@dataclass
class VideoInfo:
    path: Path
    fps: float
    width: int
    height: int
    codec: str
    frame_times: np.ndarray  # seconds, from first frame (t0 = 0)
    motion: np.ndarray  # per-frame motion energy (mean abs diff of a downscaled gray frame)

    @property
    def n_frames(self) -> int:
        return int(len(self.frame_times))

    @property
    def duration(self) -> float:
        if self.n_frames == 0:
            return 0.0
        return float(self.frame_times[-1] + 1.0 / self.fps)


def probe_video(path: str | Path, motion_size: int = 64) -> VideoInfo:
    """Decode every frame once, recording its presentation time and a motion-energy value.

    Decoding a short clip at 64x64 grayscale is fast (thousands of frames per second),
    which keeps the "raw files -> synced viewer" loop well under two minutes.
    """
    path = Path(path)
    times: list[float] = []
    motion: list[float] = []
    prev = None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        rate = stream.average_rate or stream.guessed_rate or 30
        fps = float(rate)
        width, height = stream.codec_context.width, stream.codec_context.height
        codec = stream.codec_context.name
        for frame in container.decode(stream):
            t = frame.time if frame.time is not None else len(times) / fps
            small = frame.reformat(width=motion_size, height=motion_size, format="gray").to_ndarray()
            small = small.astype(np.float32)
            motion.append(0.0 if prev is None else float(np.mean(np.abs(small - prev))))
            prev = small
            times.append(float(t))
    ft = np.asarray(times, dtype=np.float64)
    if len(ft):
        order = np.argsort(ft, kind="stable")
        ft = ft[order]
        mo = np.asarray(motion, dtype=np.float64)[order]
        ft = ft - ft[0]
    else:
        mo = np.zeros(0)
    return VideoInfo(path=path, fps=fps, width=width, height=height, codec=codec, frame_times=ft, motion=mo)
