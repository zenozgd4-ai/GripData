# Changelog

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
