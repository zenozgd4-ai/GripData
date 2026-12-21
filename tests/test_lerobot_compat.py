"""Compatibility with the official LeRobot reader, not just file layout.

The other tests check that GripData's export *looks* like a LeRobot v3.0
dataset (files exist, parquet columns/types match). This module checks the
stronger claim made in the README: the official ``lerobot`` library can load
the export with ``LeRobotDataset`` and read samples back, including decoding
the video, the way real training code would.

It also covers missing data honestly: GripData's exporter preserves missing
sensor values as NaN (it does not refuse or zero-fill them), so a dataset
with a deliberately blanked channel must still load in the official reader
and the NaN must still be NaN in the sample it returns.

``lerobot`` is heavy (torch etc.) and is not a GripData dependency, so this
module skips when it is not installed. CI runs it in a dedicated
``lerobot-compat`` job with lerobot pinned (see .github/workflows/ci.yml),
so the skip cannot silently hide a regression there.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip(
    "lerobot",
    reason="official lerobot reader not installed; CI lerobot-compat job installs it pinned",
)

from lerobot.datasets import LeRobotDataset  # noqa: E402

from gripdata.demo import make_demo  # noqa: E402
from gripdata.pipeline import run_pipeline  # noqa: E402

VIDEO_KEY = "observation.images.cam0"
TACTILE_KEY = "observation.tactile"


def _export(tmp_path: Path, *, blank_first_channel: bool = False) -> tuple[Path, dict]:
    video, sensor_csv = make_demo(tmp_path / "raw", duration=8.0)
    if blank_first_channel:
        df = pd.read_csv(sensor_csv)
        df.loc[df.index < int(0.4 * len(df)), "taxel_00"] = np.nan
        df.to_csv(sensor_csv, index=False)
    res = run_pipeline(video, sensor_csv, tmp_path / "out", task="press the pad", log=lambda *_: None)
    return Path(res["dataset"]["root"]), res


def _load(root: Path) -> LeRobotDataset:
    # repo_id is only a label here: root points at the local export, and the
    # CI job sets HF_HUB_OFFLINE=1 so nothing is fetched from the Hub.
    # pyav avoids depending on a torchcodec build for video decoding.
    return LeRobotDataset(repo_id="local/gripdata-compat", root=root, video_backend="pyav")


def _as_array(value, dtype=None) -> np.ndarray:
    return np.asarray(value, dtype=dtype)


def test_official_reader_loads_demo_export(tmp_path):
    root, res = _export(tmp_path)
    ds = _load(root)

    assert len(ds) == res["dataset"]["frames"]
    assert ds.num_episodes == 1

    sample = ds[0]
    assert sample["task"] == "press the pad"
    # Video actually decoded by the official reader: (channels, height, width).
    assert _as_array(sample[VIDEO_KEY]).shape == (3, 240, 320)
    assert _as_array(sample[TACTILE_KEY]).shape == (16,)
    assert _as_array(sample["observation.tactile_force"]).size == 1
    assert int(sample["frame_index"]) == 0
    assert int(sample["episode_index"]) == 0

    # Last frame too: video length and sensor rows must agree to the end.
    last = ds[len(ds) - 1]
    assert _as_array(last[VIDEO_KEY]).shape == (3, 240, 320)
    assert int(last["frame_index"]) == len(ds) - 1
    assert float(last["timestamp"]) == pytest.approx((len(ds) - 1) / res["dataset"]["fps"], abs=1e-4)


def test_official_reader_loads_export_with_missing_values(tmp_path):
    root, res = _export(tmp_path, blank_first_channel=True)
    ds = _load(root)

    assert len(ds) == res["dataset"]["frames"]

    # The blanked channel is missing at the start and the official reader
    # returns it as NaN, not zero-filled and not a load failure.
    first = _as_array(ds[0][TACTILE_KEY], dtype=np.float64)
    assert math.isnan(first[0])
    assert np.isfinite(first[1:]).all()

    # ...and it is a real measurement again by the end of the episode.
    last = _as_array(ds[len(ds) - 1][TACTILE_KEY], dtype=np.float64)
    assert math.isfinite(last[0])

    # Video still decodes alongside the missing sensor values.
    assert _as_array(ds[0][VIDEO_KEY]).shape == (3, 240, 320)
