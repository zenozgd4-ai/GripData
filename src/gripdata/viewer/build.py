"""Build the self-contained, offline viewer page (video + tactile heatmap + force curves + events)."""

from __future__ import annotations

import html
import json
from importlib.resources import files
from pathlib import Path

import numpy as np


def build_viewer(out_dir: Path, video_rel: str, payload: dict) -> Path:
    template = files("gripdata.viewer").joinpath("viewer.html").read_text(encoding="utf-8")
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    # Safe inside <script>: no "</script>", "<!--" or HTML-significant characters can survive.
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    data = data.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    # Substitute data first so a placeholder-looking video path can never be re-expanded.
    page = template.replace("/*__DATA__*/null", data, 1).replace("__VIDEO_SRC__", html.escape(video_rel, quote=True), 1)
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
