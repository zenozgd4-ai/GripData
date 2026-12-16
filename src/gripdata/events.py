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
    base = float(np.percentile(f, 5))
    top = float(np.percentile(f, 99))
    if top - base <= 1e-9:
        return []
    on = base + 0.15 * (top - base)
    off = base + 0.08 * (top - base)

    events: list[Event] = []
    in_contact, start = False, 0
    contact_mask = np.zeros(len(f), dtype=bool)
    for i, v in enumerate(f):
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
    rate = sensor.rate_hz or 100.0
    win = max(3, int(rate * 0.05))
    smooth = np.convolve(f, np.ones(win) / win, mode="same")
    resid = f - smooth
    d = np.gradient(resid)
    mad = np.median(np.abs(d - np.median(d))) + 1e-9
    z = (d - np.median(d)) / (1.4826 * mad)
    cand = np.where(contact_mask & (z < -6))[0]
    last_t = -1e9
    for i in cand:
        if t[i] - last_t > 0.15:
            events.append(Event("micro_slip", float(t[i]), float(-z[i])))
            last_t = t[i]
    events.sort(key=lambda e: e.t)
    return events
