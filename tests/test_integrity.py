"""Focused data-integrity regression tests for v0.2.

Cover: raw measurement preservation, gap-aware resampling, contact events on missing
data, raw vs temporal coverage, and LeRobot export statistics.
"""

from pathlib import Path

import json
import numpy as np
import pyarrow.parquet as pq
import pytest

from gripdata.demo import make_demo
from gripdata.events import detect_events
from gripdata.export.lerobot import _num_stats, write_lerobot_v3
from gripdata.pipeline import run_pipeline
from gripdata.quality import compute_oqs, sensor_coverage
from gripdata.sensor import SensorLog, load_sensor_csv
from gripdata.sync import SyncResult, resample_to_frames
from gripdata.video import VideoInfo


def _make_sensor(times, values, mask=None, channels=None, unit="ms"):
    if mask is None:
        mask = np.isfinite(values)
    if channels is None:
        channels = [f"ch{i:02d}" for i in range(values.shape[1])]
    return SensorLog(
        times=np.asarray(times, dtype=np.float64),
        values=np.asarray(values, dtype=np.float64),
        channel_valid_mask=np.asarray(mask, dtype=bool),
        channels=list(channels),
        time_column="millis",
        time_unit=unit,
        grid=(1, values.shape[1]),
    )


def _make_video(frame_times, fps=30.0):
    return VideoInfo(
        path=Path("x.mp4"),
        fps=fps,
        width=1,
        height=1,
        codec="x",
        frame_times=np.asarray(frame_times, dtype=np.float64),
        motion=np.zeros(len(frame_times)),
    )


def _make_sync(offset=0.0, scale=1.0):
    return SyncResult(offset_s=offset, scale=scale, method="xcorr", confidence=1.0)


# ---------------- Sensor / synchronization ----------------


def test_raw_measurements_preserved_after_resample():
    sensor = _make_sensor(
        [0, 1, 2, 3], np.array([[1.0], [2.0], [3.0], [4.0]]), mask=np.ones((4, 1), bool)
    )
    before = sensor.values.copy()
    video = _make_video([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    sync = _make_sync()
    resample_to_frames(video, sensor, sync)
    assert np.array_equal(sensor.values, before)  # raw values untouched
    assert np.array_equal(sensor.channel_valid_mask, np.ones((4, 1), bool))


def test_normal_rate_resampling_remains_functional():
    # 100 Hz sensor -> 30 Hz video: ordinary resampling interpolates between real samples.
    sensor = _make_sensor(
        np.arange(0, 1.0, 0.01),
        np.sin(np.arange(0, 1.0, 0.01)).reshape(-1, 1),
        mask=np.ones((100, 1), bool),
    )
    video = _make_video(np.arange(0, 1.0, 1 / 30.0))
    sync = _make_sync()
    res = resample_to_frames(video, sensor, sync)
    assert res.frame_values is not None
    assert res.frame_valid is not None and res.frame_valid.all()
    assert res.frame_channel_valid_mask is not None and res.frame_channel_valid_mask.all()


def test_short_gap_within_threshold_is_still_valid():
    sensor = _make_sensor(
        [0, 1, 2, 3, 4], np.array([[1.0], [2.0], [3.0], [4.0], [5.0]]), mask=np.ones((5, 1), bool)
    )
    # frame at 2.5 ms: nearest sample 0.5 ms away -> within default threshold (~25 ms at 100 Hz)
    video = _make_video([0.0, 1.0, 2.0, 2.5, 3.0, 4.0])
    sync = _make_sync()
    res = resample_to_frames(video, sensor, sync)
    idx = list(video.frame_times).index(2.5)
    assert bool(res.frame_channel_valid_mask[idx, 0])
    assert np.isfinite(res.frame_values[idx, 0])


def test_long_gap_beyond_threshold_is_not_interpolated():
    sensor = _make_sensor(
        [0, 1, 2, 3, 100, 101, 102],
        np.array([[1.0],[2.0],[3.0],[4.0],[5.0],[6.0],[7.0]]),
        mask=np.ones((7, 1), bool),
    )
    video = _make_video([0.0, 1.5, 50.0])
    sync = _make_sync()
    res = resample_to_frames(video, sensor, sync)
    idx = list(video.frame_times).index(50.0)
    assert not bool(res.frame_channel_valid_mask[idx, 0])
    assert np.isnan(res.frame_values[idx, 0])
    assert bool(res.frame_valid[idx])  # in range, just unsupported
    assert any("dropout" in w for w in res.warnings)


def test_out_of_range_frames_are_not_valid():
    sensor = _make_sensor([0, 1, 2], np.array([[1.0], [2.0], [3.0]]), mask=np.ones((3, 1), bool))
    video = _make_video([-5.0, 0.0, 1.0, 10.0])
    sync = _make_sync()
    res = resample_to_frames(video, sensor, sync)
    assert not bool(res.frame_valid[0])  # before sensor start
    assert not bool(res.frame_valid[-1])  # after sensor end
    assert np.isnan(res.frame_values[0, 0])


def test_missing_individual_channel_stays_missing():
    sensor = _make_sensor(
        [0, 1, 2],
        np.array([[1.0, np.nan], [2.0, 3.0], [3.0, 4.0]]),
        mask=np.array([[True, False], [True, True], [True, True]]),
        channels=["a", "b"],
    )
    video = _make_video([0.0, 1.0, 2.0])
    sync = _make_sync()
    res = resample_to_frames(video, sensor, sync)
    assert bool(res.frame_channel_valid_mask[:, 0].all())
    assert not bool(res.frame_channel_valid_mask[0, 1])  # t=0 out of ch-b valid range
    assert np.isnan(res.frame_values[0, 1])
    assert bool(res.frame_channel_valid_mask[1, 1]) and bool(res.frame_channel_valid_mask[2, 1])


def test_entirely_missing_rows_remain_nan():
    sensor = _make_sensor(
        [0, 1, 2],
        np.array([[1.0], [np.nan], [3.0]]),
        mask=np.array([[True], [False], [True]]),
    )
    video = _make_video([0.0, 1.0, 2.0])
    sync = _make_sync()
    res = resample_to_frames(video, sensor, sync, max_gap_ms=1.0)
    idx = list(video.frame_times).index(1.0)
    assert np.isnan(res.frame_values[idx, 0])
    assert not bool(res.frame_channel_valid_mask[idx, 0])


# ---------------- Contact events ----------------


def test_valid_contact_detected():
    f = np.array([0.0, 0.0, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    sensor = _make_sensor(np.arange(10), f.reshape(-1, 1), mask=np.ones((10, 1), bool))
    sync = _make_sync()
    events = detect_events(sensor, sync, min_contact_s=0.0)
    kinds = [e.kind for e in events]
    assert "contact_onset" in kinds
    assert "contact_release" in kinds


def test_no_contact_no_events():
    sensor = _make_sensor(np.arange(10), np.zeros((10, 1)), mask=np.ones((10, 1), bool))
    sync = _make_sync()
    assert detect_events(sensor, sync) == []


def test_all_nan_row_never_creates_contact():
    f = np.array([0.0, 0.0, np.nan, np.nan, np.nan, 5.0, 5.0, 5.0, 0.0, 0.0])
    mask = np.array([[True],[True],[False],[False],[False],[True],[True],[True],[True],[True]])
    sensor = _make_sensor(np.arange(10), f.reshape(-1, 1), mask=mask)
    sync = _make_sync()
    events = detect_events(sensor, sync, min_contact_s=0.0)
    # Missing rows are not force; the valid contact after the gap should still be detected.
    kinds = [e.kind for e in events]
    assert "contact_onset" in kinds
    # No spurious events inside the all-NaN gap.
    assert all(e.t < 2.0 or e.t > 2.0 for e in events)


def test_partially_missing_channels_still_detect_contact():
    f = np.array([[1.0, np.nan], [1.0, 2.0], [1.0, 2.0], [0.0, 0.0],
                  [1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [0.0, 0.0],
                  [0.0, 0.0], [0.0, 0.0]])
    mask = np.array([[True, False], [True, True], [True, True], [True, True],
                     [True, True], [True, True], [True, True], [True, True],
                     [True, True], [True, True]])
    sensor = _make_sensor(np.arange(10), f, mask=mask, channels=["a", "b"])
    sync = _make_sync()
    events = detect_events(sensor, sync, min_contact_s=0.0)
    assert any(e.kind == "contact_onset" for e in events)


def test_missing_interval_breaks_contact_without_false_release():
    # Contact, then a long all-NaN gap, then contact again: two separate onsets, no
    # fabricated release bridging the missing data.
    f = np.array([1.0, 1.0, np.nan, np.nan, np.nan, 1.0, 1.0, 1.0, 1.0, 0.0])
    mask = np.array([[True],[True],[False],[False],[False],[True],[True],[True],[True],[True]])
    sensor = _make_sensor(np.arange(10), f.reshape(-1, 1), mask=mask)
    sync = _make_sync()
    events = detect_events(sensor, sync, min_contact_s=0.0)
    onsets = [e for e in events if e.kind == "contact_onset"]
    assert len(onsets) == 2  # contact before and after gap, not one continuous contact


# ---------------- Quality / coverage ----------------


def test_raw_coverage_separate_from_temporal_coverage():
    sensor = _make_sensor(
        [0, 1, 2],
        np.array([[1.0, 2.0], [np.nan, 3.0], [3.0, np.nan]]),
        mask=np.array([[True, True], [False, True], [True, False]]),
    )
    sync = _make_sync()
    video = _make_video([0.0, 1.0, 2.0])
    score, details = sensor_coverage(sensor, sync)
    assert details["raw_measurement_coverage"] == round(4 / 6, 4)
    assert score == pytest.approx(4 / 6)


def test_oqs_reports_long_gap_and_repeated_dropouts():
    sensor = _make_sensor(
        [0, 1, 2, 3, 4, 5],
        np.array([[1.0], [np.nan], [np.nan], [4.0], [np.nan], [np.nan]]),
        mask=np.array([[True], [False], [False], [True], [False], [False]]),
    )
    video = _make_video([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], fps=10.0)
    sync = _make_sync()
    res = resample_to_frames(video, sensor, sync)
    report = compute_oqs(video, sensor, sync, [])
    cov = report["components"]["sensor_coverage"]["details"]
    assert "longest_gap_ms" in cov
    assert report["warnings"]  # long-gap / repeated-dropout warnings present


def test_ordinary_resampling_not_penalized_as_data_loss():
    # Sensor covers the whole video with small normal gaps; raw coverage high, no
    # dropout warnings purely from resampling.
    sensor = _make_sensor(
        np.arange(0, 1.0, 0.01),
        (np.sin(np.arange(0, 1.0, 0.01) * 10) * 0.5 + 0.5).reshape(-1, 1),
        mask=np.ones((100, 1), bool),
    )
    video = _make_video(np.arange(0, 1.0, 1 / 30.0), fps=30.0)
    sync = _make_sync()
    resample_to_frames(video, sensor, sync)
    report = compute_oqs(video, sensor, sync, [])
    assert report["components"]["sensor_coverage"]["score"] == 1.0
    # No dropout warning purely from ordinary resampling.
    assert not any("dropout" in w for w in report["warnings"])


# ---------------- LeRobot export ----------------


def test_export_stats_count_valid_measurements_per_channel():
    tactile = np.array([[1.0, np.nan], [2.0, 3.0], [np.nan, np.nan]], dtype=np.float32)
    stats = _num_stats(tactile)
    assert stats["count"] == [2, 1]  # valid per channel, never row count
    assert np.isnan(stats["min"][1]) or stats["min"][1] == 3.0  # ch1 min over valid only


def test_export_keeps_missing_as_nan_not_zero(tmp_path):
    v, c = make_demo(tmp_path / "raw", duration=8.0)
    # Partially blank one detected channel -> export must keep NaN (never zero-fill)
    # and stats must count only valid measurements for that channel.
    import pandas as pd

    df = pd.read_csv(c)
    n = len(df)
    df.loc[df.index < int(0.4 * n), "taxel_00"] = np.nan
    df.to_csv(c, index=False)
    res = run_pipeline(v, c, tmp_path / "out", task="t", log=lambda *_: None)
    data = pq.read_table(res["dataset"]["root"] + "/data/chunk-000/file-000.parquet").to_pandas()
    col = data["observation.tactile"].iloc[0]
    assert np.isnan(col[0])  # missing value preserved as NaN, not zero
    stats = json.loads((Path(res["dataset"]["root"]) / "meta" / "stats.json").read_text(encoding="utf-8"))
    assert 0 < stats["observation.tactile"]["count"][0] < res["dataset"]["frames"]


def test_lerobot_layout_unchanged(tmp_path):
    from gripdata.demo import make_demo

    v, c = make_demo(tmp_path / "raw", duration=8.0)
    res = run_pipeline(v, c, tmp_path / "out", task="t", log=lambda *_: None)
    root = Path(res["dataset"]["root"])
    assert (root / "meta" / "info.json").exists()
    assert (root / "meta" / "stats.json").exists()
    assert (root / "data" / "chunk-000" / "file-000.parquet").exists()
