# GripData

**Open-core data refinery for robot manipulation and tactile data.**

Turn a raw hand video and a cheap pressure-sensor log into a clean, synchronized
[LeRobot v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) episode, with a quality score
and a local viewer, in one command. Everything runs on your machine. Nothing is uploaded.

**[Website and live demo](https://zenozgd4-ai.github.io/GripData/)** · [PyPI](https://pypi.org/project/gripdata-toolkit/)

![gripdata demo: video synced with a live tactile heatmap, force curve and detected contact / micro-slip events](https://raw.githubusercontent.com/zenozgd4-ai/GripData/main/docs/demo.gif)

*`gripdata demo` output: a synthetic 30 s recording with an unsynced 500 Hz 4x4 tactile pad. A real phone + FSR sample clip is coming.*

```bash
pip install gripdata-toolkit   # imports as `gripdata`; from source: pip install -e .
gripdata demo               # synthetic sample -> synced heatmap in your browser
```

### Android (Termux)

There are no prebuilt Android wheels for `av` (PyAV) or `pyarrow`, so a plain `pip install` tries to compile them and fails
with `No package 'libavformat' found`. Install the native pieces from Termux first, then GripData:

```bash
pkg install python python-numpy python-pandas python-pyarrow ffmpeg pkg-config clang
pip install gripdata-toolkit   # builds PyAV against Termux's FFmpeg (takes a few minutes)
gripdata demo --no-browser     # then open the printed http://127.0.0.1:... link in your phone browser
```

Android support is best-effort and not covered by CI. A laptop (Linux, macOS, Windows) is the supported setup.

## The two-minute loop

```bash
gripdata run hand.mp4 tactile.csv -o out --task "fold the towel"
```

1. **Probe** the video (per-frame timestamps, motion energy).
2. **Load** the sensor CSV. The time column (`timestamp`, `millis`, `time_us`, ...) and unit (s / ms / µs) are auto-detected. Every other numeric column is a taxel/channel. The heatmap grid is inferred (16 channels → 4×4) or set with `--grid 4x4`.
3. **Sync**: estimate the clock offset by cross-correlating video motion with force activity, then estimate **clock drift** (ppm) from windowed re-correlation. Each channel is interpolated onto each video frame. Frames with no nearby sensor sample are flagged.
4. **Tag events**: contact onset / release (hysteresis on total force) and micro-slip candidates (sharp force drops while in contact).
5. **Export** a LeRobot v3.0 dataset (`meta/info.json`, `meta/stats.json`, `meta/tasks.parquet`, `meta/episodes/…`, `data/chunk-000/file-000.parquet`, `videos/observation.images.cam0/chunk-000/file-000.mp4`).
6. **Score** the episode with the **Open Quality Score (OQS)** → `oqs_report.json` + `oqs_report.html`.
7. **View**: a localhost page with the video, a live tactile heatmap, the force curve and clickable events.

Output folder:

```
out/
  dataset/            # LeRobot v3.0
  oqs_report.json
  oqs_report.html
  sync.json           # offset, drift, confidence, per-window lags
  events.json
  viewer.html
```

Other commands: `gripdata view out/`, `gripdata score out/`. Open the viewer at a given time with `viewer.html#t=12.5`.
If you already know the offset (for example from a hardware trigger), pass `--offset 0.125` and, if needed, `--drift-ppm 300`.

## Compatibility

CI loads GripData exports with the official `lerobot` library (pinned v0.7.1, `LeRobotDataset(..., root=...)`) in a dedicated `lerobot-compat` job, reads samples back including video decoding, and covers a dataset with deliberately missing (NaN) sensor values. See `tests/test_lerobot_compat.py`; it skips locally when `lerobot` is not installed.

## Sync accuracy, honestly

Auto-sync is limited by the camera frame rate and by how much shared motion there is. On the bundled
synthetic sample (30 fps camera, 500 Hz sensor, 400 ppm drift) the recovered mapping is within about 5 ms
across a 30 s clip. The drift figure itself is noisy on short clips (roughly ±200 ppm on 30 s, because a 5 ms timing
error over 30 s is ~170 ppm); what matters is the alignment error, which stays at a few ms. Longer recordings pin drift down
proportionally better. For sub-millisecond alignment, record a sharp sync event (a tap on the sensor in view
of the camera, or an LED driven by the sensor MCU). A dedicated marker mode is on the roadmap.

## Open Quality Score (OQS) v0.1

| Component | Weight | What it measures |
|---|---|---|
| frame_completeness | 20% | decoded vs. expected frames (dropped-frame detection from timestamps) |
| sync_accuracy | 25% | alignment confidence and distance from each frame to the nearest real sensor sample |
| sensor_coverage | 15% | share of video frames covered by sensor data |
| tactile_cleanliness | 25% | NaNs, saturation, stuck channels, frozen runs, non-physical spikes |
| contact_richness | 15% | contact events per minute |

Grades: A+ ≥ 95, A ≥ 85, B ≥ 75, C ≥ 60, D ≥ 45, otherwise F. `marketplace_eligible` is true when
OQS ≥ 80 and sync_accuracy ≥ 0.7. The formula is open so contributors and buyers can audit it.

## Python API

```python
from gripdata import run_pipeline
res = run_pipeline("hand.mp4", "tactile.csv", "out", task="fold the towel")
print(res["report"]["score"], res["sync"]["drift_ppm"])
```

## Status

v0.2.0 is a data-integrity release: missing sensor data is preserved as
explicitly missing (NaN) across synchronization, event detection, OQS scoring
and LeRobot export, with gap-aware resampling (`--max-gap-ms`) instead of
silent interpolation across long gaps. Still one episode per run, one camera,
CSV sensors. See the roadmap for ROS2 mcap / HDF5 input, multi-camera, RLDS
export, privacy blur, hand-pose extraction and batch mode.

## License

Apache-2.0
