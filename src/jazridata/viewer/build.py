"""Build the self-contained, offline viewer page (video + tactile heatmap + force curves + events)."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

import numpy as np


def build_viewer(out_dir: Path, video_rel: str, payload: dict) -> Path:
    template = files("jazridata.viewer").joinpath("viewer.html").read_text(encoding="utf-8")
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    page = template.replace("__VIDEO_SRC__", video_rel).replace("/*__DATA__*/null", data)
    p = Path(out_dir) / "viewer.html"
    p.write_text(page, encoding="utf-8")
    return p


def make_payload(fps, tactile, force, raw_t, raw_force, events, grid, channels, oqs, sync) -> dict:
    def r(a, d=3):
        return np.round(np.nan_to_num(np.asarray(a, dtype=np.float64)), d).tolist()

    step = max(1, len(raw_t) // 20000)
    return {
        "fps": fps,
        "grid": list(grid),
        "channels": channels,
        "tactile": r(tactile),
        "force": r(force),
        "raw_t": r(raw_t[::step], 4),
        "raw_force": r(raw_force[::step]),
        "events": events,
        "oqs": {"score": oqs["score"], "grade": oqs["grade"], "eligible": oqs["marketplace_eligible"]},
        "sync": sync,
        "warnings": oqs["warnings"],
    }
