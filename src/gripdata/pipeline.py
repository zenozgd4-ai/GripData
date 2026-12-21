"""End-to-end refinery: raw video + sensor CSV -> synced LeRobot v3.0 episode + OQS report + local viewer."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .events import detect_events
from .export.lerobot import write_lerobot_v3
from .quality import compute_oqs, write_report
from .sensor import load_sensor_csv
from .sync import SyncResult, estimate_alignment, resample_to_frames
from .video import probe_video
from .viewer.build import build_viewer, make_payload


def run_pipeline(
    video: str | Path,
    sensor_csv: str | Path,
    out: str | Path,
    task: str = "manipulation",
    offset: float | None = None,
    drift_ppm: float | None = None,
    grid: tuple[int, int] | None = None,
    time_col: str | None = None,
    time_unit: str | None = None,
    max_offset_s: float = 10.0,
    max_gap_ms: float | None = None,
    log=print,
) -> dict:
    t0 = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    vinfo = probe_video(video)
    log(f"[1/5] video: {vinfo.n_frames} frames @ {vinfo.fps:.2f} fps, {vinfo.duration:.1f}s ({vinfo.width}x{vinfo.height})")
    slog = load_sensor_csv(sensor_csv, time_col=time_col, time_unit=time_unit, grid=grid)
    log(f"[2/5] sensor: {len(slog.times)} samples @ ~{slog.rate_hz:.0f} Hz, {len(slog.channels)} channels "
        f"(grid {slog.grid[0]}x{slog.grid[1]}, time col '{slog.time_column}' in {slog.time_unit})")

    if offset is not None:
        sync = SyncResult(offset_s=offset, scale=1.0 + (drift_ppm or 0) * 1e-6, method="manual", confidence=1.0)
    else:
        sync = estimate_alignment(vinfo, slog, max_offset_s=max_offset_s)
        if drift_ppm is not None:
            sync.scale, sync.method = 1.0 + drift_ppm * 1e-6, sync.method + "+manual-drift"
    sync = resample_to_frames(vinfo, slog, sync, max_gap_ms=max_gap_ms)
    log(f"[3/5] sync: offset {sync.offset_s*1000:.1f} ms, drift {sync.drift_ppm:.0f} ppm, "
        f"confidence {sync.confidence:.2f} ({sync.method})")
    for w in sync.warnings:
        log(f"      ! {w}")

    events = detect_events(slog, sync)
    report = compute_oqs(vinfo, slog, sync, events)

    valid = np.where(sync.frame_valid)[0]
    if len(valid) < 2:
        raise RuntimeError("Sensor data does not overlap the video. Check --offset or the CSV time column.")
    first, last = int(valid[0]), int(valid[-1])
    t_first = float(vinfo.frame_times[first])

    ds = write_lerobot_v3(
        out / "dataset", vinfo.path, sync.frame_values, first, last, vinfo.fps, slog.channels, task,
    )
    n = ds["frames"]
    log(f"[4/5] LeRobot v3.0 dataset: {ds['root']} ({n} frames)")

    jp, hp = write_report(report, out)
    tactile = sync.frame_values[first : first + n]
    force = np.nansum(np.clip(tactile, 0, None), axis=1)
    force = np.where(np.all(np.isnan(tactile), axis=1), np.nan, force)
    raw_t = sync.sensor_to_video(slog.times) - t_first
    T = n / ds["fps"]
    keep = (raw_t >= 0) & (raw_t <= T)
    ev = [dict(e.to_dict(), t=e.t - t_first) for e in events if 0 <= e.t - t_first <= T]
    sync_info = {
        "offset_s": sync.offset_s,
        "drift_ppm": sync.drift_ppm,
        "confidence": sync.confidence,
        "method": sync.method,
        "window_lags_s": sync.window_lags_s,
        "trimmed_frames": [first, first + n - 1],
    }
    (out / "sync.json").write_text(json.dumps(sync_info, indent=2), encoding="utf-8")
    (out / "events.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
    payload = make_payload(ds["fps"], tactile, force, raw_t[keep], slog.total_force[keep], ev, slog.grid, slog.channels, report, sync_info)
    rel = Path(ds["video_file"]).relative_to(out).as_posix()
    vp = build_viewer(out, rel, payload)
    dt = time.perf_counter() - t0
    log(f"[5/5] OQS {report['score']} ({report['grade']}), {len(ev)} events -> {hp.name}, {vp.name}  [{dt:.1f}s]")
    return {"out": str(out), "viewer": str(vp), "report": report, "sync": sync_info, "events": ev, "seconds": dt, "dataset": ds}
