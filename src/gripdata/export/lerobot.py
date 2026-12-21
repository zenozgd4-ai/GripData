"""Writer for the Hugging Face LeRobot dataset format, codebase v3.0.

Layout (one episode per run in v0.1):
    meta/info.json
    meta/stats.json
    meta/tasks.parquet
    meta/episodes/chunk-000/file-000.parquet
    data/chunk-000/file-000.parquet
    videos/<video_key>/chunk-000/file-000.mp4
Field names follow lerobot.datasets (DEFAULT_FEATURES, DatasetInfo, episode metadata keys).
"""

from __future__ import annotations

import json
import warnings
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CODEBASE_VERSION = "v3.0"
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
EPISODES_PATH = "meta/episodes/chunk-000/file-000.parquet"


def _pick_encoder() -> str:
    for name in ("libx264", "libsvtav1", "h264", "mpeg4"):
        try:
            av.codec.Codec(name, "w")
            if name == "mpeg4":
                warnings.warn(
                    "No H.264/AV1 encoder in this PyAV build; falling back to MPEG-4 Part 2. "
                    "The dataset is valid, but most browsers will not play this video in the viewer.",
                    stacklevel=2,
                )
            return name
        except Exception:
            continue
    raise RuntimeError("No usable video encoder found in PyAV.")


def transcode_segment(src: Path, dst: Path, first: int, last: int, fps: int) -> dict:
    """Re-encode frames [first, last] of src as a constant-frame-rate MP4. Returns video info + image stats."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    codec = _pick_encoder()
    samples = []
    with av.open(str(src)) as inp, av.open(str(dst), "w") as out:
        ist = inp.streams.video[0]
        ist.thread_type = "AUTO"
        w, h = ist.codec_context.width, ist.codec_context.height
        w2, h2 = w - (w % 2), h - (h % 2)
        ost = out.add_stream(codec, rate=fps)
        cc = ost.codec_context
        cc.width, cc.height, cc.pix_fmt = w2, h2, "yuv420p"
        if codec == "libx264":
            ost.codec_context.options = {"crf": "23", "preset": "veryfast", "g": str(2 * fps)}
        n_out = 0
        step = max(1, (last - first + 1) // 40)
        for i, frame in enumerate(inp.decode(ist)):
            if i < first:
                continue
            if i > last:
                break
            if (i - first) % step == 0:
                samples.append(frame.reformat(width=64, height=64, format="rgb24").to_ndarray())
            nf = frame.reformat(width=w2, height=h2, format="yuv420p")
            nf.pts = n_out
            nf.time_base = Fraction(1, fps)
            for pkt in ost.encode(nf):
                out.mux(pkt)
            n_out += 1
        for pkt in ost.encode():
            out.mux(pkt)
    if not samples or n_out == 0:
        raise RuntimeError(f"No frames could be decoded from {src} in range [{first}, {last}].")
    img = np.stack(samples).astype(np.float64) / 255.0  # (n, 64, 64, 3)
    per_ch = img.reshape(-1, 3)
    stats = {
        "min": per_ch.min(0).reshape(3, 1, 1).tolist(),
        "max": per_ch.max(0).reshape(3, 1, 1).tolist(),
        "mean": per_ch.mean(0).reshape(3, 1, 1).tolist(),
        "std": per_ch.std(0).reshape(3, 1, 1).tolist(),
        "count": [len(samples)],
    }
    info = {
        "video.height": h2,
        "video.width": w2,
        "video.codec": {"libx264": "h264", "h264": "h264", "libsvtav1": "av1"}.get(codec, codec),
        "video.pix_fmt": "yuv420p",
        "video.is_depth_map": False,
        "video.fps": fps,
        "video.channels": 3,
        "has_audio": False,
    }
    return {"frames": n_out, "info": info, "stats": stats, "shape": [h2, w2, 3]}


def _num_stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    finite = np.isfinite(x)
    return {
        "min": np.nanmin(x, 0).tolist(),
        "max": np.nanmax(x, 0).tolist(),
        "mean": np.nanmean(x, 0).tolist(),
        "std": np.nanstd(x, 0).tolist(),
        # Count valid (non-missing) measurements per channel; missing values stay NaN,
        # never silently replaced with zero.
        "count": np.sum(finite, axis=0).tolist(),
    }


def write_lerobot_v3(
    out_root: Path,
    video_path: Path,
    frame_values: np.ndarray,
    first: int,
    last: int,
    fps: float,
    channels: list[str],
    task: str,
    robot_type: str = "human_hand_tactile",
    video_key: str = "observation.images.cam0",
    extra_frame_columns: dict[str, np.ndarray] | None = None,
) -> dict:
    """Write a one-episode LeRobot v3.0 dataset. frame_values are already aligned to video frames."""
    out_root = Path(out_root)
    # LeRobot stores an integer fps. Sensor values are already sampled at each frame's real time,
    # so per-frame alignment stays exact; only the episode's time axis is rescaled (e.g. 29.97 -> 30
    # stretches time by 0.1%). We record that so downstream users can undo it.
    ifps = int(round(fps))
    if abs(fps - ifps) > 1e-3:
        warnings.warn(
            f"Video is {fps:.3f} fps; LeRobot needs an integer fps, exported as {ifps} fps "
            f"(time axis scaled by {(ifps / fps - 1) * 1e6:+.0f} ppm; per-frame sensor alignment unaffected).",
            stacklevel=2,
        )
    vid = transcode_segment(video_path, out_root / VIDEO_PATH.format(video_key=video_key, chunk_index=0, file_index=0), first, last, ifps)
    n = vid["frames"]
    tactile = frame_values[first : first + n].astype(np.float32)
    force = np.nansum(np.clip(tactile, 0, None), axis=1).astype(np.float32)

    cols: dict[str, pa.Array] = {
        "observation.tactile": pa.array(list(tactile), type=pa.list_(pa.float32())),
        "observation.tactile_force": pa.array(force, type=pa.float32()),
    }
    feats: dict[str, dict] = {
        video_key: {"dtype": "video", "shape": vid["shape"], "names": ["height", "width", "channels"], "info": vid["info"]},
        "observation.tactile": {"dtype": "float32", "shape": [len(channels)], "names": list(channels)},
        "observation.tactile_force": {"dtype": "float32", "shape": [1], "names": None},
    }
    stats: dict[str, dict] = {
        video_key: vid["stats"],
        "observation.tactile": _num_stats(tactile),
        "observation.tactile_force": _num_stats(force),
    }
    for name, arr in (extra_frame_columns or {}).items():
        a = np.asarray(arr[first : first + n], dtype=np.float32)
        cols[name] = pa.array(a, type=pa.float32())
        feats[name] = {"dtype": "float32", "shape": [1], "names": None}
        stats[name] = _num_stats(a)

    idx = np.arange(n, dtype=np.int64)
    ts = (idx / ifps).astype(np.float32)
    cols.update(
        {
            "timestamp": pa.array(ts, type=pa.float32()),
            "frame_index": pa.array(idx),
            "episode_index": pa.array(np.zeros(n, dtype=np.int64)),
            "index": pa.array(idx),
            "task_index": pa.array(np.zeros(n, dtype=np.int64)),
        }
    )
    for k in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
        dt = "float32" if k == "timestamp" else "int64"
        feats[k] = {"dtype": dt, "shape": [1], "names": None}
        stats[k] = _num_stats(np.asarray(cols[k]))

    data_file = out_root / DATA_PATH.format(chunk_index=0, file_index=0)
    data_file.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), data_file, compression="snappy")

    meta = out_root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"task_index": [0]}, index=pd.Index([task], name="task")).to_parquet(meta / "tasks.parquet")

    ep = {
        "episode_index": [0],
        "tasks": [[task]],
        "length": [n],
        "data/chunk_index": [0],
        "data/file_index": [0],
        "dataset_from_index": [0],
        "dataset_to_index": [n],
        f"videos/{video_key}/chunk_index": [0],
        f"videos/{video_key}/file_index": [0],
        f"videos/{video_key}/from_timestamp": [0.0],
        f"videos/{video_key}/to_timestamp": [n / ifps],
        "meta/episodes/chunk_index": [0],
        "meta/episodes/file_index": [0],
    }
    for feat, st in stats.items():
        for sk, sv in st.items():
            ep[f"stats/{feat}/{sk}"] = [np.asarray(sv, dtype=np.float64).ravel().tolist() if sk != "count" else sv]
    ep_file = out_root / EPISODES_PATH
    ep_file.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(ep), ep_file)

    info = {
        "codebase_version": CODEBASE_VERSION,
        "robot_type": robot_type,
        "total_episodes": 1,
        "total_frames": n,
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "fps": ifps,
        "splits": {"train": "0:1"},
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH,
        "features": feats,
    }
    if abs(fps - ifps) > 1e-3:
        info["source_video_fps"] = float(fps)
    (meta / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (meta / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return {"root": str(out_root), "frames": n, "fps": ifps, "video_key": video_key, "video_file": str(out_root / VIDEO_PATH.format(video_key=video_key, chunk_index=0, file_index=0))}
