"""gripdata command line.

  gripdata demo                       # synthetic sample -> synced viewer in the browser
  gripdata run VIDEO SENSOR.csv -o out --task "fold the towel"
  gripdata view out/                  # re-open the local viewer
  gripdata score out/                 # print the OQS report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _grid(s: str | None):
    if not s:
        return None
    r, c = s.lower().split("x")
    return int(r), int(c)


def _run(args) -> int:
    from .pipeline import run_pipeline
    from .viewer.server import serve

    res = run_pipeline(
        args.video, args.sensor, args.out, task=args.task, offset=args.offset, drift_ppm=args.drift_ppm,
        grid=_grid(args.grid), time_col=args.time_col, time_unit=args.time_unit, max_offset_s=args.max_offset,
        max_gap_ms=args.max_gap_ms,
    )
    if not args.no_view:
        serve(Path(res["out"]), open_browser=not args.no_browser)
    return 0


def _demo(args) -> int:
    from .demo import TRUE_DRIFT_PPM, TRUE_OFFSET_S, make_demo
    from .pipeline import run_pipeline
    from .viewer.server import serve

    out = Path(args.out)
    print("Generating a synthetic recording (camera + unsynced 500 Hz 4x4 tactile pad)...")
    vpath, cpath = make_demo(out / "raw")
    print(f"  raw files: {vpath}, {cpath}")
    print(f"  ground truth: offset {TRUE_OFFSET_S*1000:.0f} ms, drift {TRUE_DRIFT_PPM:.0f} ppm")
    res = run_pipeline(vpath, cpath, out / "refined", task="press the tactile pad")
    if not args.no_view:
        serve(Path(res["out"]), open_browser=not args.no_browser)
    return 0


def _view(args) -> int:
    from .viewer.server import serve

    d = Path(args.out)
    if not (d / "viewer.html").exists():
        print(f"No viewer.html in {d}. Run `gripdata run` first.", file=sys.stderr)
        return 1
    serve(d, open_browser=not args.no_browser, port=args.port)
    return 0


def _score(args) -> int:
    p = Path(args.out) / "oqs_report.json"
    if not p.exists():
        print(f"No oqs_report.json in {args.out}.", file=sys.stderr)
        return 1
    print(json.dumps(json.loads(p.read_text(encoding="utf-8")), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gripdata", description="Open-core refinery for robot manipulation & tactile data.")
    ap.add_argument("--version", action="version", version=f"gripdata {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="sync a video with a sensor CSV, export LeRobot v3.0, score, and view")
    r.add_argument("video")
    r.add_argument("sensor", help="CSV with a time column (s/ms/us auto-detected) and one column per taxel/channel")
    r.add_argument("-o", "--out", default="grip_out")
    r.add_argument("--task", default="manipulation", help="natural-language task description for LeRobot")
    r.add_argument("--offset", type=float, help="known offset in seconds (video_time = sensor_time + offset); skips auto-sync")
    r.add_argument("--drift-ppm", type=float, help="known sensor clock drift in ppm")
    r.add_argument("--max-offset", type=float, default=10.0, help="search window for auto-sync, seconds (default 10)")
    r.add_argument("--max-gap-ms", type=float, default=None, help="maximum gap ms between real samples for interpolation; larger gaps stay missing")
    r.add_argument("--grid", help="taxel layout ROWSxCOLS, e.g. 4x4 (default: inferred)")
    r.add_argument("--time-col", help="name of the time column")
    r.add_argument("--time-unit", choices=["s", "ms", "us", "ns"])
    r.add_argument("--no-view", action="store_true", help="do not start the local viewer")
    r.add_argument("--no-browser", action="store_true", help="start the viewer server but do not open a browser")
    r.set_defaults(func=_run)

    d = sub.add_parser("demo", help="generate a synthetic recording and run the full pipeline")
    d.add_argument("-o", "--out", default="grip_demo")
    d.add_argument("--no-view", action="store_true")
    d.add_argument("--no-browser", action="store_true")
    d.set_defaults(func=_demo)

    v = sub.add_parser("view", help="open the local viewer for an output folder")
    v.add_argument("out")
    v.add_argument("--port", type=int)
    v.add_argument("--no-browser", action="store_true")
    v.set_defaults(func=_view)

    s = sub.add_parser("score", help="print the OQS report of an output folder")
    s.add_argument("out")
    s.set_defaults(func=_score)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
