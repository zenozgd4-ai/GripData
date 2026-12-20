"""Multi-modal time alignment: offset + clock-drift estimation and per-frame interpolation.

Model: a sensor timestamp t_s maps onto the video timeline as  t_v = scale * t_s + offset.
`offset` absorbs the unknown start difference, `scale` absorbs clock drift (crystal error
of cheap microcontrollers is typically 20-500 ppm, i.e. 1-30 ms per minute).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .sensor import SensorLog
from .video import VideoInfo

GRID_HZ = 200.0


@dataclass
class SyncResult:
    offset_s: float
    scale: float
    method: str
    confidence: float  # 0..1
    window_lags_s: list[float] = field(default_factory=list)
    frame_valid: np.ndarray | None = None  # bool per video frame
    frame_values: np.ndarray | None = None  # (n_frames, n_channels) interpolated sensor values
    frame_gap_ms: np.ndarray | None = None  # distance to nearest real sensor sample, per frame
    frame_channel_valid_mask: np.ndarray | None = None  # (n_frames, n_channels) True where the value is backed by real samples within max_gap_ms
    gap_threshold_ms: float | None = None  # gap threshold used to judge supported measurements
    warnings: list[str] = field(default_factory=list)

    @property
    def drift_ppm(self) -> float:
        return (self.scale - 1.0) * 1e6

    def sensor_to_video(self, t_s: np.ndarray) -> np.ndarray:
        return self.scale * t_s + self.offset_s

    def video_to_sensor(self, t_v: np.ndarray) -> np.ndarray:
        return (t_v - self.offset_s) / self.scale


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    k = np.ones(n) / n
    return np.convolve(x, k, mode="same")


def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float64))
    s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else x * 0


def _video_activity(video: VideoInfo, grid: np.ndarray) -> np.ndarray:
    # motion[i] measures change between frames i-1 and i, so it belongs to the midpoint
    t_mid = video.frame_times - 0.5 / video.fps
    return np.interp(grid, t_mid, video.motion, left=0, right=0)


def _sensor_activity(sensor: SensorLog, grid: np.ndarray) -> np.ndarray:
    f = np.nan_to_num(sensor.total_force, nan=0.0, posinf=0.0, neginf=0.0)
    f = np.interp(grid, sensor.times, f)
    d = np.abs(np.gradient(f, 1.0 / GRID_HZ))
    return _smooth(d, int(GRID_HZ * 0.03))


def _refine(scores: list[float], k: int) -> float:
    """Sub-sample peak position by fitting a parabola through the peak and its neighbours."""
    if 0 < k < len(scores) - 1:
        y0, y1, y2 = scores[k - 1], scores[k], scores[k + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            return float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    return 0.0


def _xcorr_lag(a: np.ndarray, b: np.ndarray, max_lag: int, center: int = 0) -> tuple[int, float, float]:
    """Return (lag, peak_corr, prominence) such that a[n] ~ b[n - lag]. Lags searched in center±max_lag."""
    a, b = _zscore(a), _zscore(b)
    n = len(a)
    best, best_lag, scores = -np.inf, 0, []
    lags = range(center - max_lag, center + max_lag + 1)
    for lag in lags:
        if lag >= 0:
            x, y = a[lag:], b[: n - lag] if lag < n else b[:0]
        else:
            x, y = a[: n + lag], b[-lag:]
        m = min(len(x), len(y))
        if m < GRID_HZ * 0.5:
            scores.append(-1.0)
            continue
        c = float(np.dot(x[:m], y[:m]) / m)
        scores.append(c)
        if c > best:
            best, best_lag = c, lag
    s = np.asarray(scores)
    prominence = float((best - np.median(s)) / (s.std() + 1e-9)) if len(s) > 2 else 0.0
    frac = _refine(scores, best_lag - (center - max_lag))
    return best_lag + frac, float(best), prominence


def estimate_alignment(
    video: VideoInfo,
    sensor: SensorLog,
    max_offset_s: float = 10.0,
    n_windows: int = 6,
    max_drift_ppm: float = 2000.0,
) -> SyncResult:
    """Estimate offset by cross-correlating video motion energy with sensor force activity,
    then estimate drift by re-correlating in windows and fitting lag(t) linearly."""
    span = max(video.duration, sensor.times[-1]) + max_offset_s
    grid = np.arange(0.0, span, 1.0 / GRID_HZ)
    va = _video_activity(video, grid)
    sa = _sensor_activity(sensor, grid)
    max_lag = int(max_offset_s * GRID_HZ)
    lag, corr, prom = _xcorr_lag(va, sa, max_lag)
    offset = lag / GRID_HZ
    confidence = float(np.clip(corr, 0, 1) * np.clip(prom / 8.0, 0, 1))
    res = SyncResult(offset_s=offset, scale=1.0, method="xcorr", confidence=confidence)

    # Drift: local lag per window on the video timeline.
    if video.duration > 8 and n_windows >= 2:
        edges = np.linspace(0, video.duration, n_windows + 1)
        centers, lags = [], []
        fine = int(0.25 * GRID_HZ)
        lag = int(round(lag))
        for w0, w1 in zip(edges[:-1], edges[1:]):
            sel = (grid >= w0) & (grid < w1)
            idx = np.where(sel)[0]
            if len(idx) < GRID_HZ:
                continue
            seg_v = va[idx]
            # sensor activity shifted by the global lag, then local search
            l_local, c_local, p_local = _xcorr_lag_window(seg_v, sa, idx[0], lag, fine)
            if c_local > 0.3 and p_local > 1.5:
                centers.append((w0 + w1) / 2)
                lags.append(l_local / GRID_HZ)
        res.window_lags_s = [float(x) for x in lags]
        if len(lags) >= 3:
            # lag(t_v) = t_v - t_s = t_v - (t_v - b)/a  ~=  (1 - 1/a) t_v + b/a
            # Theil-Sen: median of pairwise slopes, robust to one bad window.
            c, l = np.asarray(centers), np.asarray(lags)
            slopes = [(l[j] - l[i]) / (c[j] - c[i]) for i in range(len(c)) for j in range(i + 1, len(c)) if c[j] != c[i]]
            k = float(np.median(slopes))
            b0 = float(np.median(l - k * c))
            scale = 1.0 / (1.0 - k) if abs(1.0 - k) > 1e-9 else float("inf")
            ppm = (scale - 1.0) * 1e6
            if abs(ppm) <= max_drift_ppm:
                res.scale = float(scale)
                res.offset_s = float(b0 * scale)
                res.method = "xcorr+drift"
            else:
                res.warnings.append(
                    f"Estimated clock drift {ppm:.0f} ppm is implausible (limit {max_drift_ppm:.0f}); not applied. "
                    "Pass --drift-ppm if your sensor clock really is that far off."
                )
    if res.confidence < 0.15:
        res.warnings.append(
            "Low sync confidence: little shared activity between video motion and sensor force. "
            "Tip: tap the sensor sharply in view of the camera at the start of each recording, or pass --offset."
        )
    if abs(res.drift_ppm) > 1000:
        res.warnings.append(f"Large clock drift applied ({res.drift_ppm:.0f} ppm). Check sensor timestamps.")
    return res


def _xcorr_lag_window(seg_v: np.ndarray, sa: np.ndarray, start: int, center_lag: int, max_lag: int):
    best, best_lag, scores = -np.inf, center_lag, []
    v = _zscore(seg_v)
    n = len(seg_v)
    for lag in range(center_lag - max_lag, center_lag + max_lag + 1):
        s0 = start - lag
        if s0 < 0 or s0 + n > len(sa):
            scores.append(-1.0)
            continue
        c = float(np.dot(v, _zscore(sa[s0 : s0 + n])) / n)
        scores.append(c)
        if c > best:
            best, best_lag = c, lag
    s = np.asarray(scores)
    prom = float((best - np.median(s)) / (s.std() + 1e-9))
    frac = _refine(scores, best_lag - (center_lag - max_lag))
    return best_lag + frac, float(best), prom


def resample_to_frames(video: VideoInfo, sensor: SensorLog, sync: SyncResult, max_gap_ms: float | None = None) -> SyncResult:
    """Interpolate every sensor channel onto each video frame time (in sensor clock).

    Interpolation is ordinary temporal resampling between real samples. A value is marked
    valid only where real samples sit within ``max_gap_ms`` of the frame time; otherwise it
    is left explicitly missing (NaN) instead of being gap-imputed across long unsupported
    intervals. Frames outside the sensor recording's time range remain out-of-range (not
    valid), which is a temporal-range property distinct from measurement support.
    """
    t_s = sync.video_to_sensor(video.frame_times)
    in_range = (t_s >= sensor.times[0]) & (t_s <= sensor.times[-1])
    n_ch = sensor.values.shape[1]
    vals = np.full((len(t_s), n_ch), np.nan, dtype=np.float64)
    ch_valid = np.zeros((len(t_s), n_ch), dtype=bool)
    gap = np.full(len(t_s), np.inf, dtype=np.float64)
    period_ms = 1000.0 / sensor.rate_hz if sensor.rate_hz else 0
    threshold = max_gap_ms if max_gap_ms is not None else max(2.5 * period_ms, 5.0)
    for j in range(n_ch):
        col = sensor.values[:, j]
        ok = np.isfinite(col)
        if ok.sum() < 2:
            # Not enough real samples to interpolate this channel at all.
            continue
        t_ok = sensor.times[ok]
        col_ok = col[ok]
        # Interpolate only inside this channel's own valid time range; never extrapolate.
        in_ch_range = (t_s >= t_ok[0]) & (t_s <= t_ok[-1])
        sel = np.where(in_ch_range)[0]
        if len(sel) == 0:
            continue
        idx = np.clip(np.searchsorted(t_ok, t_s[sel]), 1, len(t_ok) - 1)
        gj = np.minimum(
            np.abs(t_ok[idx] - t_s[sel]), np.abs(t_ok[idx - 1] - t_s[sel])
        ) * 1000.0
        supported = gj <= threshold
        vals[sel[supported], j] = np.interp(t_s[sel[supported]], t_ok, col_ok)
        gap[sel] = np.minimum(gap[sel], gj)
        ch_valid[sel[supported], j] = True
    sync.frame_values = vals
    sync.frame_valid = in_range
    sync.frame_channel_valid_mask = ch_valid
    sync.frame_gap_ms = gap
    sync.gap_threshold_ms = float(threshold)
    bad = in_range & (gap > threshold)
    if bad.any():
        sync.warnings.append(
            f"{int(bad.sum())} frames have no sensor sample within {threshold:.1f} ms "
            f"(worst {gap[in_range].max() if in_range.any() else float('nan'):.1f} ms): sensor dropouts."
        )
    if in_range.mean() < 0.9:
        sync.warnings.append(f"Sensor log covers only {in_range.mean()*100:.0f}% of the video; episode will be trimmed.")
    return sync
