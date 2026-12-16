"""Synthetic sample: a fingertip pressing a 4x4 tactile pad, recorded by a camera and an unsynced cheap sensor.

The sensor clock starts at a different time, drifts, jitters and drops samples, so the demo exercises
the whole pipeline the way real hobby hardware does.
"""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pandas as pd

TRUE_OFFSET_S = -1.35  # video_time = (1 + drift) * sensor_time + offset  (sensor starts 1.35 s before the camera)
TRUE_DRIFT_PPM = 400.0


def _press_profile(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (force 0..1, contact x 0..1, contact y 0..1) as functions of true (video) time."""
    presses = [(1.5, 3.2, 0.3, 0.3), (4.5, 7.0, 0.7, 0.35), (8.2, 9.0, 0.5, 0.6), (10.5, 13.5, 0.35, 0.7),
               (15.0, 16.0, 0.8, 0.8), (17.2, 20.5, 0.5, 0.5), (22.0, 23.1, 0.2, 0.55), (24.5, 27.5, 0.65, 0.25)]
    f, x, y = np.zeros_like(t), np.full_like(t, 0.5), np.full_like(t, 0.5)
    for (a, b, cx, cy) in presses:
        ramp = 0.12
        m = np.clip((t - a) / ramp, 0, 1) * np.clip((b - t) / ramp, 0, 1)
        f = np.maximum(f, m * (0.8 + 0.2 * np.sin(2 * np.pi * 0.7 * (t - a))))
        sel = m > 0
        x[sel], y[sel] = cx, cy
    # a micro-slip: sudden partial release during the long grasp
    slip = (t > 19.0) & (t < 19.06)
    f[slip] *= 0.45
    return f, x, y


def make_demo(out_dir: str | Path, duration: float = 30.0, fps: int = 30, sensor_hz: float = 500.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vpath, cpath = out / "hand.mp4", out / "tactile.csv"

    # ---- video
    W, H = 320, 240
    yy, xx = np.mgrid[0:H, 0:W]
    with av.open(str(vpath), "w") as c:
        st = c.add_stream("libx264" if _has("libx264") else "mpeg4", rate=fps)
        st.codec_context.width, st.codec_context.height, st.codec_context.pix_fmt = W, H, "yuv420p"
        n = int(duration * fps)
        tv = np.arange(n) / fps
        f, px, py = _press_profile(tv)
        for i in range(n):
            img = np.full((H, W, 3), 40, np.uint8)
            img[60:180, 100:220] = (90, 90, 110)  # the pad
            # fingertip: hovers above, descends with force
            cx = 100 + px[i] * 120
            cy = 60 + py[i] * 120 - (1 - f[i]) * 50
            r = 18 + 4 * f[i]
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
            img[mask] = (220, 180, 150)
            img = np.clip(img.astype(np.int16) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
            fr = av.VideoFrame.from_ndarray(img, format="rgb24")
            for p in st.encode(fr):
                c.mux(p)
        for p in st.encode():
            c.mux(p)

    # ---- sensor (own clock in milliseconds, jitter, drift, dropouts, one stuck reading block)
    ts = np.arange(0, duration + 3.0, 1.0 / sensor_hz)
    ts = ts + rng.normal(0, 0.0003, len(ts))
    ts[0] = 0.0
    tvid = (1 + TRUE_DRIFT_PPM * 1e-6) * ts + TRUE_OFFSET_S
    f, px, py = _press_profile(tvid)
    gy, gx = np.mgrid[0:4, 0:4]
    gx, gy = (gx + 0.5) / 4, (gy + 0.5) / 4
    taxels = np.exp(-(((gx[None] - px[:, None, None]) ** 2 + (gy[None] - py[:, None, None]) ** 2) / 0.05)) * f[:, None, None]
    vals = 1023 * np.clip(taxels.reshape(len(ts), 16) + rng.normal(0, 0.01, (len(ts), 16)), 0, 1)
    keep = rng.random(len(ts)) > 0.01  # 1% random dropouts
    keep[int(12.0 * sensor_hz) : int(12.08 * sensor_hz)] = False  # an 80 ms gap
    millis = np.round(ts * 1000 + 987_654.0, 1)
    df = pd.DataFrame(np.round(vals[keep], 1), columns=[f"taxel_{i:02d}" for i in range(16)])
    df.insert(0, "millis", millis[keep])
    df.to_csv(cpath, index=False)
    return vpath, cpath


def _has(name: str) -> bool:
    try:
        av.codec.Codec(name, "w")
        return True
    except Exception:
        return False
