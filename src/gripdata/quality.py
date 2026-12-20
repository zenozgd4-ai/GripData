"""Open Quality Score (OQS): a transparent, reproducible 0-100 score for one episode.

Every sub-score is in [0, 1] and documented, so buyers and contributors can audit it.
OQS spec version is written into the report so scores stay comparable across releases.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np

from .events import Event
from .sensor import SensorLog
from .sync import SyncResult
from .video import VideoInfo

OQS_VERSION = "0.1"

WEIGHTS = {
    "frame_completeness": 0.20,
    "sync_accuracy": 0.25,
    "sensor_coverage": 0.15,
    "tactile_cleanliness": 0.25,
    "contact_richness": 0.15,
}


def _grade(score: float) -> str:
    for g, lo in (("A+", 95), ("A", 85), ("B", 75), ("C", 60), ("D", 45)):
        if score >= lo:
            return g
    return "F"


def frame_completeness(video: VideoInfo) -> tuple[float, dict]:
    if video.n_frames < 2:
        return 0.0, {"decoded_frames": video.n_frames}
    dt = np.diff(video.frame_times)
    nominal = 1.0 / video.fps
    dropped = int(np.sum(np.round(dt / nominal).clip(1) - 1))
    expected = video.n_frames + dropped
    ratio = video.n_frames / expected
    return float(ratio), {"decoded_frames": video.n_frames, "dropped_frames": dropped, "fps": round(video.fps, 3)}


def sync_accuracy(sensor: SensorLog, sync: SyncResult) -> tuple[float, dict]:
    gap = sync.frame_gap_ms[sync.frame_valid] if sync.frame_gap_ms is not None else np.array([np.inf])
    p95 = float(np.percentile(gap, 95)) if len(gap) else float("inf")
    # Score: confidence of the alignment x how close real samples are to each frame.
    gap_score = float(np.clip(1.0 - (p95 - 2.0) / 30.0, 0, 1))
    score = 0.6 * sync.confidence + 0.4 * gap_score
    return score, {
        "method": sync.method,
        "offset_s": round(sync.offset_s, 4),
        "drift_ppm": round(sync.drift_ppm, 1),
        "alignment_confidence": round(sync.confidence, 3),
        "nearest_sample_p95_ms": round(p95, 2),
        "sensor_rate_hz": round(sensor.rate_hz, 1),
    }


def sensor_coverage(sensor: SensorLog, sync: SyncResult | None = None) -> tuple[float, dict]:
    """Raw measurement coverage: fraction of (sample, channel) cells with a real measurement.

    This counts original sensor measurements only — never interpolated values. Temporal
    coverage (video frames within the sensor's time range) is reported separately because
    ordinary resampling / trimming is not data loss.
    """
    mask = sensor.channel_valid_mask
    raw_cov = float(mask.mean()) if mask.size else 0.0
    per_channel = [round(float(mask[:, j].mean()), 4) for j in range(mask.shape[1])] if mask.size else []
    details = {
        "raw_measurement_coverage": round(raw_cov, 4),
        "per_channel_coverage": per_channel,
    }
    if sync is not None and sync.frame_valid is not None:
        details["video_frames_with_sensor_data"] = round(float(sync.frame_valid.mean()), 4)
    return raw_cov, details


def tactile_cleanliness(sensor: SensorLog) -> tuple[float, dict]:
    v = sensor.values
    n, c = v.shape
    nan_ratio = float(np.isnan(v).mean())
    vmax = np.nanmax(v)
    sat_ratio = float(np.mean(v >= vmax - 1e-9)) if np.isfinite(vmax) and vmax > 0 else 0.0
    # stuck channels: near-zero variance over the whole episode
    std = np.nanstd(v, axis=0)
    rng = np.nanmax(v) - np.nanmin(v) if np.isfinite(vmax) else 0
    stuck = int(np.sum(std < 1e-3 * (rng + 1e-9)))
    # frozen runs: identical consecutive samples across all channels (sensor freeze)
    same = np.all(np.diff(v, axis=0) == 0, axis=1) if n > 1 else np.zeros(0, bool)
    freeze_ratio = float(same.mean()) if len(same) else 0.0
    # spikes: robust z-score of first difference
    # NaNs stay NaN here (zero-filling would create artificial jumps); they are scored by nan_ratio.
    d = np.diff(v, axis=0)
    spike_ratio = 0.0
    if len(d) and np.isfinite(d).any():
        med = np.nanmedian(d, axis=0)
        mad = np.nanmedian(np.abs(d - med), axis=0) * 1.4826 + 1e-9
        z = np.abs(d - med) / mad
        spike_ratio = float(np.mean(z[np.isfinite(z)] > 12))
    penalty = (
        2.0 * nan_ratio
        + 1.5 * max(0.0, sat_ratio - 0.01)
        + 0.5 * stuck / max(c, 1)
        + 1.0 * max(0.0, freeze_ratio - 0.3)
        + 3.0 * spike_ratio
    )
    return float(np.clip(1.0 - penalty, 0, 1)), {
        "nan_ratio": round(nan_ratio, 4),
        "saturation_ratio": round(sat_ratio, 4),
        "stuck_channels": stuck,
        "freeze_ratio": round(freeze_ratio, 4),
        "spike_ratio": round(spike_ratio, 5),
    }


def contact_richness(events: list[Event], duration: float) -> tuple[float, dict]:
    onsets = sum(e.kind == "contact_onset" for e in events)
    slips = sum(e.kind == "micro_slip" for e in events)
    per_min = onsets / max(duration / 60.0, 1e-6)
    score = float(np.clip(per_min / 6.0, 0, 1)) if onsets else 0.0
    return score, {"contact_onsets": onsets, "micro_slips": slips, "contacts_per_minute": round(per_min, 2)}


def compute_oqs(video: VideoInfo, sensor: SensorLog, sync: SyncResult, events: list[Event]) -> dict:
    parts = {
        "frame_completeness": frame_completeness(video),
        "sync_accuracy": sync_accuracy(sensor, sync),
        "sensor_coverage": sensor_coverage(sensor, sync),
        "tactile_cleanliness": tactile_cleanliness(sensor),
        "contact_richness": contact_richness(events, video.duration),
    }
    total = 100.0 * sum(WEIGHTS[k] * parts[k][0] for k in WEIGHTS)

    warnings = list(sync.warnings or [])
    # Long-gap and repeated-dropout visibility, separate from ordinary resampling.
    if sync.frame_gap_ms is not None and sync.gap_threshold_ms is not None and sync.frame_valid is not None:
        valid_gaps = sync.frame_gap_ms[sync.frame_valid & np.isfinite(sync.frame_gap_ms)]
        if len(valid_gaps):
            longest_gap = float(np.max(valid_gaps))
            parts["sensor_coverage"][1]["longest_gap_ms"] = round(longest_gap, 2)
            parts["sensor_coverage"][1]["gap_threshold_ms"] = round(float(sync.gap_threshold_ms), 2)
            long_gap_frames = int(np.sum(sync.frame_valid & (sync.frame_gap_ms > sync.gap_threshold_ms)))
            parts["sensor_coverage"][1]["long_gap_frames"] = long_gap_frames
            if longest_gap > sync.gap_threshold_ms:
                warnings.append(
                    f"Longest unsupported gap {longest_gap:.1f} ms exceeds threshold "
                    f"{sync.gap_threshold_ms:.1f} ms ({long_gap_frames} frames): "
                    "interpolation was not performed across these intervals."
                )
            # Repeated dropouts: clusters of consecutive unsupported frames.
            unsupported = sync.frame_valid & (sync.frame_gap_ms > sync.gap_threshold_ms)
            if len(unsupported) and unsupported.any():
                edges = np.diff(np.concatenate(([0], unsupported.astype(np.int8), [0])))
                starts = np.where(edges == 1)[0]
                ends = np.where(edges == -1)[0]
                dropout_lengths = ends - starts
                repeated = int(np.sum(dropout_lengths > 1))
                parts["sensor_coverage"][1]["repeated_dropout_clusters"] = repeated
                if repeated:
                    warnings.append(
                        f"{repeated} repeated dropout cluster(s) detected: coverage may be "
                        "unreliable in those intervals."
                    )
    return {
        "oqs_version": OQS_VERSION,
        "score": round(total, 1),
        "grade": _grade(total),
        "marketplace_eligible": bool(total >= 80 and parts["sync_accuracy"][0] >= 0.7),
        "components": {
            k: {"score": round(parts[k][0], 4), "weight": WEIGHTS[k], "details": parts[k][1]} for k in WEIGHTS
        },
        "warnings": warnings,
    }


def write_report(report: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "oqs_report.json"
    jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v['score']*100:.0f}</td><td>{v['weight']*100:.0f}%</td>"
        f"<td><code>{html.escape(json.dumps(v['details']))}</code></td></tr>"
        for k, v in report["components"].items()
    )
    warns = "".join(f"<li>{html.escape(w)}</li>" for w in report["warnings"]) or "<li>None</li>"
    hp = out_dir / "oqs_report.html"
    hp.write_text(
        f"""<!doctype html><meta charset="utf-8"><title>OQS report</title>
<style>body{{font:14px system-ui;margin:2rem;max-width:900px}}td,th{{padding:.4rem .6rem;border-bottom:1px solid #ddd;text-align:left}}
.big{{font-size:3rem;font-weight:700}}code{{font-size:12px}}</style>
<h1>Open Quality Score <small>v{report['oqs_version']}</small></h1>
<div class="big">{report['score']} / 100 &middot; {report['grade']}</div>
<p>Marketplace eligible: <b>{'yes' if report['marketplace_eligible'] else 'no'}</b></p>
<table><tr><th>Component</th><th>Score</th><th>Weight</th><th>Details</th></tr>{rows}</table>
<h3>Warnings</h3><ul>{warns}</ul>""",
        encoding="utf-8",
    )
    return jp, hp
