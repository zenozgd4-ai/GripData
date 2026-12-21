"""Lightweight physical-event tagging: contact onset / release and micro-slip candidates."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .sensor import SensorLog
from .sync import SyncResult


@dataclass
class Event:
    kind: str  # contact_onset | contact_release | micro_slip
    t: float  # seconds on the video timeline
    strength: float

    def to_dict(self) -> dict:
        return asdict(self)


def detect_events(sensor: SensorLog, sync: SyncResult, min_contact_s: float = 0.05) -> list[Event]:
    f = sensor.total_force
    t = sync.sensor_to_video(sensor.times)
    if len(f) < 10:
        return []
    valid = np.isfinite(f)
    base = float(np.percentile(f[valid], 5)) if valid.any() else 0.0
    top = float(np.percentile(f[valid], 99)) if valid.any() else 0.0
    if top - base <= 1e-9:
        return []
    on = base + 0.15 * (top - base)
    off = base + 0.08 * (top - base)

    events: list[Event] = []
    in_contact, start = False, 0
    contact_mask = np.zeros(len(f), dtype=bool)
    for i, v in enumerate(f):
        if not valid[i]:
            # Missing data is unsupported: end the current contact without claiming a release.
            # A real onset that began before the gap is still recorded; we never invent a release
            # from missing data, and we never treat missing data as confirmed no-contact.
            if in_contact and t[i - 1] - t[start] >= min_contact_s:
                events.append(Event("contact_onset", float(t[start]), float(f[start:i].max())))
                contact_mask[start:i] = True
            in_contact = False
            continue
        if not in_contact and v > on:
            in_contact, start = True, i
        elif in_contact and v < off:
            if t[i] - t[start] >= min_contact_s:
                events.append(Event("contact_onset", float(t[start]), float(f[start:i].max())))
                events.append(Event("contact_release", float(t[i]), float(f[start:i].max())))
                contact_mask[start:i] = True
            in_contact = False
    if in_contact and t[-1] - t[start] >= min_contact_s:
        events.append(Event("contact_onset", float(t[start]), float(f[start:].max())))
        contact_mask[start:] = True

    # Micro-slip: sudden drops of force while in contact (high-pass residual, robust z-score).
    # Only evaluated on valid measurements; missing data never manufactures a slip.
    rate = sensor.rate_hz or 100.0
    win = max(3, int(rate * 0.05))
    smooth = np.convolve(np.where(valid, f, 0.0), np.ones(win) / win, mode="same")
    resid = np.where(valid, f - smooth, 0.0)
    d = np.gradient(resid)
    d = np.where(valid, d, 0.0)
    mad = np.median(np.abs(d[valid] - np.median(d[valid]))) + 1e-9 if valid.any() else 1e-9
    z = (d - np.median(d)) / (1.4826 * mad)
    cand = np.where(contact_mask & valid & (z < -6))[0]
    last_t = -1e9
    for i in cand:
        if t[i] - last_t > 0.15:
            events.append(Event("micro_slip", float(t[i]), float(-z[i])))
            last_t = t[i]
    events.sort(key=lambda e: e.t)
    return events
