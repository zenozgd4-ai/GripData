import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from jazridata.demo import TRUE_DRIFT_PPM, TRUE_OFFSET_S, make_demo
from jazridata.pipeline import run_pipeline
from jazridata.sensor import load_sensor_csv


@pytest.fixture(scope="module")
def demo_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    v, c = make_demo(d / "raw", duration=20.0)
    res = run_pipeline(v, c, d / "out", task="press the pad", log=lambda *_: None)
    return d / "out", res


def test_auto_sync_recovers_offset_within_10ms(demo_run):
    _, res = demo_run
    # Compare the estimated and true mapping across the clip, not just the intercept.
    est = res["sync"]
    for t_s in (0.0, 10.0, 20.0):
        true_v = (1 + TRUE_DRIFT_PPM * 1e-6) * t_s + TRUE_OFFSET_S
        est_v = (1 + est["drift_ppm"] * 1e-6) * t_s + est["offset_s"]
        assert abs(true_v - est_v) < 0.010


def test_lerobot_v3_layout(demo_run):
    out, res = demo_run
    root = out / "dataset"
    info = json.loads((root / "meta/info.json").read_text())
    assert info["codebase_version"] == "v3.0"
    assert info["total_frames"] == res["dataset"]["frames"]
    for k in ("timestamp", "frame_index", "episode_index", "index", "task_index", "observation.tactile"):
        assert k in info["features"]
    data = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pandas()
    assert len(data) == info["total_frames"]
    assert np.allclose(np.diff(data["timestamp"]), 1 / info["fps"], atol=1e-5)
    assert len(data["observation.tactile"].iloc[0]) == 16
    eps = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pandas()
    assert eps["length"].iloc[0] == info["total_frames"]
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    assert tasks.loc["press the pad", "task_index"] == 0
    assert (root / "videos/observation.images.cam0/chunk-000/file-000.mp4").stat().st_size > 0


def test_oqs_and_events(demo_run):
    out, res = demo_run
    rep = json.loads((out / "oqs_report.json").read_text())
    assert 0 <= rep["score"] <= 100
    kinds = [e["kind"] for e in res["events"]]
    assert kinds.count("contact_onset") >= 5
    assert "micro_slip" in kinds
    assert (out / "viewer.html").read_text().count("__VIDEO_SRC__") == 0


def test_sensor_units_autodetect(tmp_path):
    t_us = np.arange(0, 2_000_000, 1000) + 5_000_000  # 1 kHz in microseconds
    df = pd.DataFrame({"time_us": t_us, "a": np.sin(t_us / 1e5), "b": 1.0})
    p = tmp_path / "s.csv"
    df.to_csv(p, index=False)
    s = load_sensor_csv(p)
    assert s.time_unit == "us"
    assert abs(s.rate_hz - 1000) < 1
    assert s.grid == (1, 2)
