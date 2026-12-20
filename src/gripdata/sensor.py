"""Load cheap tactile / pressure sensor logs (CSV) with automatic time-column and unit detection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TIME_HINTS = ("timestamp", "time", "t", "ts", "millis", "ms", "micros", "us", "time_ms", "time_us", "time_s", "timestamp_ns", "time_ns")


@dataclass
class SensorLog:
    times: np.ndarray  # seconds, sensor clock, starting at 0
    values: np.ndarray  # (n_samples, n_channels) float64, NaN where missing
    channel_valid_mask: np.ndarray  # (n_samples, n_channels) True where the original measurement is finite
    channels: list[str]
    time_column: str
    time_unit: str
    grid: tuple[int, int]  # rows, cols for the heatmap layout

    @property
    def rate_hz(self) -> float:
        if len(self.times) < 2:
            return 0.0
        dt = np.diff(self.times)
        dt = dt[dt > 0]
        return float(1.0 / np.median(dt)) if len(dt) else 0.0

    @property
    def total_force(self) -> np.ndarray:
        summed = np.nansum(np.clip(self.values, 0, None), axis=1)
        return np.where(np.all(np.isnan(self.values), axis=1), np.nan, summed)


def _pick_time_column(df: pd.DataFrame) -> str:
    lower = {c.lower().strip(): c for c in df.columns}
    for hint in TIME_HINTS:
        if hint in lower:
            return lower[hint]
    for c in df.columns:
        if re.search(r"time|stamp|millis|micros", c, re.I):
            return c
    # fall back to the first strictly increasing numeric column
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().all() and s.is_monotonic_increasing:
            return c
    raise ValueError("Could not find a time column. Name it 'timestamp' or pass --time-col.")


SCALES = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}


def unit_from_name(name: str) -> str | None:
    """Unit from the column name, e.g. time_us, micros, millis, t_ms, timestamp_ns, time_s."""
    n = name.lower().strip()
    if re.search(r"(^|[_\W])(ns|nanos?)([_\W]|$)|nanosec", n):
        return "ns"
    if re.search(r"(^|[_\W])(us|µs|micros?)([_\W]|$)|microsec", n):
        return "us"
    if re.search(r"(^|[_\W])(ms|millis?)([_\W]|$)|millisec", n):
        return "ms"
    if re.search(r"(^|[_\W])(s|sec|secs|seconds?)([_\W]|$)", n):
        return "s"
    return None


def unit_from_values(t: np.ndarray) -> str:
    """Pick the unit whose implied sample rate is plausible for a tactile/pressure sensor.

    Preferred range 10 Hz..5 kHz, then 1 Hz..20 kHz; candidates tried in the order s, ms, us, ns.
    Ambiguous logs (e.g. a 1 Hz logger in seconds) should name the column or pass --time-unit.
    """
    dt = np.diff(t[np.isfinite(t)])
    dt = dt[dt > 0]
    if not len(dt):
        return "s"
    med = float(np.median(dt))
    for lo, hi in ((10.0, 5000.0), (1.0, 20000.0)):
        for u in ("s", "ms", "us", "ns"):
            rate = 1.0 / (med * SCALES[u])
            if lo <= rate <= hi:
                return u
    return "s"


def _to_seconds(raw: pd.Series, unit: str | None) -> tuple[np.ndarray, str]:
    if not pd.api.types.is_numeric_dtype(raw):
        parsed = pd.to_datetime(raw, errors="coerce")
        if parsed.notna().mean() > 0.9:
            t = (parsed - parsed.iloc[0]).dt.total_seconds().to_numpy()
            return t, "datetime"
        raw = pd.to_numeric(raw, errors="coerce")
    t = raw.to_numpy(dtype=np.float64)
    if unit is None:
        unit = unit_from_name(str(raw.name)) or unit_from_values(t)
    scale = SCALES[unit]
    t = t * scale
    return t - np.nanmin(t), unit


def _infer_grid(n: int) -> tuple[int, int]:
    r = int(round(np.sqrt(n)))
    if r * r == n:
        return r, r
    for rows in range(int(np.sqrt(n)), 0, -1):
        if n % rows == 0:
            return rows, n // rows
    return 1, n


def load_sensor_csv(
    path: str | Path,
    time_col: str | None = None,
    time_unit: str | None = None,
    channels: list[str] | None = None,
    grid: tuple[int, int] | None = None,
) -> SensorLog:
    df = pd.read_csv(path, comment="#")
    df.columns = [str(c).strip() for c in df.columns]
    tcol = time_col or _pick_time_column(df)
    t, unit = _to_seconds(df[tcol], time_unit)
    if channels is None:
        channels = [c for c in df.columns if c != tcol and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.5]
    if not channels:
        raise ValueError("No numeric sensor channels found in CSV.")
    vals = df[channels].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    ok = np.isfinite(t)
    t, vals = t[ok], vals[ok]
    order = np.argsort(t, kind="stable")
    t, vals = t[order], vals[order]
    # drop exact duplicate timestamps (common with serial loggers), keep the last reading
    keep = np.r_[np.diff(t) > 0, True]
    t, vals = t[keep], vals[keep]
    valid = np.isfinite(vals)
    g = grid or _infer_grid(len(channels))
    if g[0] * g[1] != len(channels):
        raise ValueError(f"Grid {g[0]}x{g[1]} does not match {len(channels)} channels.")
    return SensorLog(
        times=t - t[0],
        values=vals,
        channel_valid_mask=valid,
        channels=list(channels),
        time_column=tcol,
        time_unit=unit,
        grid=g,
    )
