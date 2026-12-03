#!/usr/bin/env python3
"""Replay a JSONL flight log (see ``uavpp.flightlog``): print a summary and event timeline, plot the flight.

    python scripts/run_sim.py --log /tmp/flight.jsonl
    python scripts/replay_log.py /tmp/flight.jsonl                 # summary + timeline
    python scripts/replay_log.py /tmp/flight.jsonl --plot out.png  # + top view, altitude and speed
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from uavpp.flightlog import FlightLog, read_log  # noqa: E402

STATE_COLORS = {"LAP": "tab:gray", "SEARCH": "tab:green", "APPROACH": "tab:orange", "RELEASE": "tab:red",
                "DONE": "tab:blue"}


def format_timeline(log: FlightLog) -> str:
    t0 = log.telemetry[0]["t"] if log.telemetry else (log.events[0]["t"] if log.events else 0.0)
    return "\n".join(f"[{e['t'] - t0:7.1f}s] {e['state']:<8} {e['msg']}" for e in log.events)


def plot_flight(log: FlightLog, path: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    track = log.track_ne()
    if not track:
        raise SystemExit("log has no telemetry to plot")
    t0 = track[0][0]
    fig = plt.figure(figsize=(10, 6), dpi=110)
    ax = fig.add_subplot(1, 2, 1)
    ax.plot([p[2] for p in track], [p[1] for p in track], lw=0.9, color="0.5", label="flown path")
    for cls in sorted({f["cls"] for f in log.fixes}):
        pts = log.fixes_ne(cls)
        ax.scatter([p[2] for p in pts], [p[1] for p in pts], s=6, alpha=0.5, label=f"{cls} fixes")
    ts = [p[0] for p in track]
    for e in log.events:
        if e["state"] in ("RELEASE", "DONE") or e["msg"].startswith("released"):
            i = min(range(len(ts)), key=lambda k: abs(ts[k] - e["t"]))
            ax.plot(track[i][2], track[i][1], "v" if e["state"] == "RELEASE" else "s", color=STATE_COLORS[e["state"]],
                    ms=9, label=e["state"].lower())
    ax.set_xlabel("east [m]"); ax.set_ylabel("north [m]"); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    h, l = ax.get_legend_handles_labels()
    ax.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), fontsize=7, loc="best")
    ax.set_title("top view")

    rel = [r["t"] - t0 for r in log.telemetry]
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(rel, [r["alt"] for r in log.telemetry], color="tab:blue")
    ax2.set_ylabel("alt AGL [m]"); ax2.grid(alpha=0.3)
    ax3 = fig.add_subplot(2, 2, 4, sharex=ax2)
    ax3.plot(rel, [(r["vn"] ** 2 + r["ve"] ** 2) ** 0.5 for r in log.telemetry], color="tab:purple")
    ax3.set_ylabel("groundspeed [m/s]"); ax3.set_xlabel("time [s]"); ax3.grid(alpha=0.3)
    for e in log.events:  # state changes as vertical lines on both time plots
        for a in (ax2, ax3):
            a.axvline(e["t"] - t0, color=STATE_COLORS.get(e["state"], "k"), lw=0.8, alpha=0.6)
    fig.tight_layout()
    fig.savefig(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="JSONL flight log")
    ap.add_argument("--plot", help="write a PNG with top view, altitude and groundspeed")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON only")
    args = ap.parse_args()
    log = read_log(args.log)
    if args.json:
        print(json.dumps(log.summary()))
    else:
        for k, v in log.summary().items():
            print(f"{k:>20}: {v}")
        print("\n" + format_timeline(log))
    if args.plot:
        plot_flight(log, pathlib.Path(args.plot))
        if not args.json:
            print(f"\nplot written to {args.plot}")


if __name__ == "__main__":
    main()
