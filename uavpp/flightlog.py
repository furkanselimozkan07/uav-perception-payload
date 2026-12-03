"""JSON-lines flight log: telemetry samples and mission events, plus a reader for replay.

One JSON object per line, each with a ``kind`` field:

* ``meta``  - first line: log format version, local-frame origin, free-form extras;
* ``tel``   - telemetry sample (``t``, ``lat``, ``lon``, ``alt``, ``roll``/``pitch``/``yaw`` in rad, ``vn``/``ve``/``vd``);
* ``event`` - mission event (``t``, ``state``, ``msg``);
* ``fix``   - optional geolocated detection (``t``, ``cls``, ``conf``, ``lat``, ``lon``).

JSONL is append-only and crash-safe: a flight that ends abruptly still leaves a readable log, and
:func:`read_log` skips a truncated last line instead of failing.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Iterable, Optional, Union

from .geo import ne_offset
from .types import GeoFix, GeoPoint, Telemetry

FORMAT_VERSION = 1


class FlightLogger:
    """Append-only JSONL writer. Use as a context manager or call :meth:`close`."""

    def __init__(self, path: Union[str, Path], origin: GeoPoint, min_tel_period_s: float = 0.0, **meta) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: Optional[IO[str]] = self.path.open("w", encoding="utf-8")
        self._min_period = float(min_tel_period_s)
        self._last_tel_t: Optional[float] = None
        self._write({"kind": "meta", "version": FORMAT_VERSION, "origin": {"lat": origin.lat, "lon": origin.lon},
                     **meta})

    def _write(self, obj: dict) -> None:
        if self._fh is None:
            raise ValueError("flight log is closed")
        self._fh.write(json.dumps(obj, separators=(",", ":"), default=float) + "\n")

    def log_telemetry(self, tel: Telemetry) -> None:
        """Write a telemetry sample; samples closer than ``min_tel_period_s`` to the last one are dropped."""
        if self._last_tel_t is not None and tel.t - self._last_tel_t < self._min_period:
            return
        self._last_tel_t = tel.t
        p, a, v = tel.position, tel.attitude, tel.vel_ned
        self._write({"kind": "tel", "t": round(tel.t, 3), "lat": round(p.lat, 8), "lon": round(p.lon, 8),
                     "alt": round(p.alt, 2), "roll": round(a.roll, 4), "pitch": round(a.pitch, 4),
                     "yaw": round(a.yaw, 4), "vn": round(v[0], 2), "ve": round(v[1], 2), "vd": round(v[2], 2)})

    def log_event(self, event) -> None:
        """Write a ``MissionEvent`` (anything with ``t``, ``state`` and ``msg``)."""
        self._write({"kind": "event", "t": round(event.t, 3), "state": event.state, "msg": event.msg})

    def log_fix(self, fix: GeoFix) -> None:
        self._write({"kind": "fix", "t": round(fix.t, 3), "cls": fix.cls, "conf": round(fix.conf, 3),
                     "lat": round(fix.point.lat, 8), "lon": round(fix.point.lon, 8)})

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "FlightLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


@dataclass
class FlightLog:
    """A parsed log. Positions are available as north/east offsets from the log origin."""

    meta: dict
    telemetry: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    fixes: list[dict] = field(default_factory=list)

    @property
    def origin(self) -> GeoPoint:
        o = self.meta["origin"]
        return GeoPoint(o["lat"], o["lon"])

    @property
    def duration_s(self) -> float:
        ts = [r["t"] for r in self.telemetry + self.events]
        return (max(ts) - min(ts)) if ts else 0.0

    def track_ne(self) -> list[tuple[float, float, float]]:
        """``(t, north, east)`` of every telemetry sample."""
        o = self.origin
        return [(r["t"], *ne_offset(o, GeoPoint(r["lat"], r["lon"]))) for r in self.telemetry]

    def fixes_ne(self, cls: Optional[str] = None) -> list[tuple[str, float, float]]:
        o = self.origin
        return [(r["cls"], *ne_offset(o, GeoPoint(r["lat"], r["lon"]))) for r in self.fixes
                if cls is None or r["cls"] == cls]

    def path_length_m(self) -> float:
        pts = self.track_ne()
        return sum(((b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2) ** 0.5 for a, b in zip(pts, pts[1:]))

    def summary(self) -> dict:
        """Compact numbers for a terminal report."""
        alts = [r["alt"] for r in self.telemetry]
        speeds = [(r["vn"] ** 2 + r["ve"] ** 2) ** 0.5 for r in self.telemetry]
        releases = [e for e in self.events if e["msg"].startswith("released")]
        return {
            "duration_s": round(self.duration_s, 1), "samples": len(self.telemetry), "events": len(self.events),
            "fixes": len(self.fixes), "path_length_m": round(self.path_length_m(), 1),
            "max_alt_m": round(max(alts), 1) if alts else None,
            "max_groundspeed_mps": round(max(speeds), 1) if speeds else None,
            "releases": len(releases),
            "final_state": self.events[-1]["state"] if self.events else None,
        }


def read_log(source: Union[str, Path, Iterable[str]]) -> FlightLog:
    """Parse a JSONL log (path or iterable of lines). Blank lines and a truncated final line are skipped."""
    if isinstance(source, (str, Path)):
        lines: list[str] = Path(source).read_text(encoding="utf-8").splitlines()
    else:
        lines = list(source)
    rows = []
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i >= len(lines) - 1:  # crash during the last write: tolerate
                break
            raise ValueError(f"corrupt flight log line {i + 1}") from None
    if not rows or rows[0].get("kind") != "meta":
        raise ValueError("flight log must start with a 'meta' line")
    if rows[0].get("version", 0) > FORMAT_VERSION:
        raise ValueError(f"unsupported flight log version {rows[0]['version']}")
    log = FlightLog(meta=rows[0])
    bucket = {"tel": log.telemetry, "event": log.events, "fix": log.fixes}
    for r in rows[1:]:
        if r.get("kind") in bucket:
            bucket[r["kind"]].append(r)
    return log
