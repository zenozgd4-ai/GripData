# Changelog

## v0.2.0 (2026-12-21)

Data-integrity release: missing sensor data is now preserved as explicitly
missing (NaN) across synchronization, event detection, OQS scoring, and
LeRobot v3.0 export, instead of being silently interpolated across long gaps
or converted to zero.

### Fixed
- Sensor loading: per-channel validity mask; total force is NaN for
  all-missing rows instead of zero.
- Synchronization: gap-aware resampling with a maximum gap; no interpolation
  across long gaps and no extrapolation beyond a channel's valid range.
- Event detection: missing data never reads as zero force, so all-NaN rows
  cannot trigger false contact or release events.
- Quality scoring: raw measurement coverage is reported separately from
  temporal coverage, with long-gap and repeated-dropout diagnostics and
  warnings in OQS.
- LeRobot export: statistics count valid measurements per channel and missing
  values stay NaN in the exported dataset.

### Added
- `--max-gap-ms` CLI flag to control the maximum sensor gap that may be
  interpolated across during synchronization.

### Verified
- 32 regression tests passing.
- LeRobot 0.7.1 official reader loads the exported dataset with NaN values
  preserved round-trip and per-channel valid counts correct.

## v0.1.1 (2026-12-17)

### Changed
- Viewer is responsive on phones: single column under 700 px, larger tap targets for events, wrapping header.
- README: Termux/Android install notes; note on drift-estimate noise for short clips.

## v0.1.0 (2026-12-17)

First public MVP of the GripData open core.

### Added
- `gripdata run VIDEO SENSOR.csv`: one-command refinery from a raw hand video and a cheap pressure-sensor CSV.
- Sensor CSV loader with automatic time-column and unit detection (s / ms / µs / datetime) and taxel-grid inference.
- Auto-sync: clock offset from cross-correlating video motion with force activity, plus clock-drift (ppm) estimation from windowed re-correlation; per-frame interpolation with dropout warnings.
- Event tagging: contact onset / release and micro-slip candidates.
- LeRobot v3.0 export (`meta/info.json`, `stats.json`, `tasks.parquet`, `episodes/`, `data/`, `videos/`), verified by loading with `lerobot` 0.7.1 including video decoding.
- Open Quality Score (OQS) v0.1: five documented, weighted components, JSON + HTML report, `marketplace_eligible` flag.
- Local offline viewer: video, live tactile heatmap, force curve, clickable events, `#t=` deep links.
- `gripdata demo`: synthetic recording with offset, 400 ppm drift, jitter and dropouts, end to end in under 2 s.

### Known limitations
- One episode and one camera per run; CSV sensor input only.
- Auto-sync accuracy is a few milliseconds at 30 fps. Sub-millisecond alignment needs a sync marker (tap / LED), planned for v0.2.
