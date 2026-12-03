import json
import subprocess
import sys
from pathlib import Path

import pytest

from uavpp.autopilot import SimAutopilot
from uavpp.ballistics import Payload
from uavpp.flightlog import FlightLogger, read_log
from uavpp.mission import MissionConfig, MissionEvent, PayloadBay, SearchDetectDeliver
from uavpp.tracking import TargetTracker
from uavpp.types import Attitude, GeoFix, GeoPoint, Telemetry

import numpy as np

ORIGIN = GeoPoint(39.81, 30.53)
ROOT = Path(__file__).resolve().parents[1]


def _tel(t, lat=39.81, lon=30.53, alt=30.0, vn=3.0, ve=4.0):
    return Telemetry(t, GeoPoint(lat, lon, alt), Attitude(0.01, -0.02, 1.5), (vn, ve, 0.0))


def test_roundtrip(tmp_path):
    p = tmp_path / "f.jsonl"
    with FlightLogger(p, ORIGIN, note="x") as fl:
        fl.log_telemetry(_tel(0.0))
        fl.log_telemetry(_tel(1.0, lat=39.8101))
        fl.log_event(MissionEvent(1.0, "SEARCH", "lap done"))
        fl.log_fix(GeoFix("tent", 0.9, GeoPoint(39.8102, 30.5301), np.eye(2), 1.1))
    log = read_log(p)
    assert log.meta["note"] == "x" and log.origin == ORIGIN
    assert len(log.telemetry) == 2 and log.events[0]["state"] == "SEARCH"
    assert log.fixes[0]["cls"] == "tent"
    assert log.telemetry[0]["yaw"] == pytest.approx(1.5)
    n, e = log.track_ne()[1][1:]
    assert n == pytest.approx(11.1, abs=0.3) and abs(e) < 1e-6


def test_min_period_decimates(tmp_path):
    with FlightLogger(tmp_path / "f.jsonl", ORIGIN, min_tel_period_s=0.5) as fl:
        for i in range(20):
            fl.log_telemetry(_tel(i * 0.1))
    assert len(read_log(tmp_path / "f.jsonl").telemetry) == 4  # t = 0, 0.5, 1.0, 1.5


def test_every_line_is_valid_json_and_closed_logger_rejects_writes(tmp_path):
    fl = FlightLogger(tmp_path / "f.jsonl", ORIGIN)
    fl.log_telemetry(_tel(0.0))
    fl.close()
    fl.close()  # idempotent
    for line in (tmp_path / "f.jsonl").read_text().splitlines():
        assert json.loads(line)["kind"] in ("meta", "tel")
    with pytest.raises(ValueError):
        fl.log_telemetry(_tel(1.0))


def test_truncated_last_line_is_tolerated_but_midfile_corruption_is_not(tmp_path):
    with FlightLogger(tmp_path / "f.jsonl", ORIGIN) as fl:
        fl.log_telemetry(_tel(0.0))
        fl.log_telemetry(_tel(1.0))
    lines = (tmp_path / "f.jsonl").read_text().splitlines()
    assert len(read_log(lines[:-1] + [lines[-1][:15]]).telemetry) == 1
    bad = [lines[0], "{not json", lines[1]]
    with pytest.raises(ValueError, match="corrupt"):
        read_log(bad)


def test_missing_meta_or_newer_version_rejected():
    with pytest.raises(ValueError, match="meta"):
        read_log(['{"kind":"tel","t":0}'])
    with pytest.raises(ValueError, match="version"):
        read_log(['{"kind":"meta","version":99,"origin":{"lat":0,"lon":0}}'])
    with pytest.raises(ValueError):
        read_log([])


def test_summary(tmp_path):
    with FlightLogger(tmp_path / "f.jsonl", ORIGIN) as fl:
        fl.log_telemetry(_tel(0.0, alt=10.0))
        fl.log_telemetry(_tel(10.0, lat=39.8101, alt=30.0))
        fl.log_event(MissionEvent(5.0, "RELEASE", "released bottle at 1,2 alt 30.0 m"))
        fl.log_event(MissionEvent(9.0, "DONE", "all payloads delivered"))
    s = read_log(tmp_path / "f.jsonl").summary()
    assert s["duration_s"] == 10.0 and s["max_alt_m"] == 30.0 and s["max_groundspeed_mps"] == 5.0
    assert s["releases"] == 1 and s["final_state"] == "DONE" and 10 < s["path_length_m"] < 12


def test_mission_events_reach_the_logger_during_a_simulated_flight(tmp_path):
    lap = [(0, 0), (60, 0), (60, 60), (0, 60), (0, 0)]
    ap = SimAutopilot(ORIGIN, lap, alt_agl=30.0, att_noise_rad=0.0, pos_noise_m=0.0)
    tracker = TargetTracker(origin=ORIGIN)
    from uavpp.geo import offset_geopoint
    for i in range(8):
        tracker.update(GeoFix("mannequin", 0.9, offset_geopoint(ORIGIN, 10.0, 10.0), np.eye(2) * 0.25, float(i)))
    bottle = Payload("water_bottle", 0.255, 1.0, 0.0075, "mannequin")
    m = SearchDetectDeliver(ap, tracker, [PayloadBay(bottle, 9)], MissionConfig(release_alt_m=30.0))
    with FlightLogger(tmp_path / "f.jsonl", ORIGIN, min_tel_period_s=0.5) as fl:
        m.on_event = fl.log_event
        ap.add_listener(fl.log_telemetry)
        for _ in range(int(200 / 0.05)):
            ap.step(0.05)
            m.step()
            if m.state.value == "DONE":
                break
    log = read_log(tmp_path / "f.jsonl")
    assert [e["msg"] for e in log.events] == [e.msg for e in m.events]
    assert [e["state"] for e in log.events][-1] == "DONE"
    assert len(log.telemetry) > 20 and log.summary()["releases"] == 1


def test_replay_script_prints_summary_and_writes_plot(tmp_path):
    pytest.importorskip("matplotlib")
    p = tmp_path / "f.jsonl"
    with FlightLogger(p, ORIGIN) as fl:
        for i in range(10):
            fl.log_telemetry(_tel(float(i), lat=39.81 + i * 1e-5))
        fl.log_event(MissionEvent(2.0, "SEARCH", "lap done"))
        fl.log_event(MissionEvent(5.0, "RELEASE", "released bottle"))
        fl.log_fix(GeoFix("tent", 0.9, GeoPoint(39.8101, 30.5301), np.eye(2), 3.0))
    png = tmp_path / "o.png"
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "replay_log.py"), str(p), "--plot", str(png)],
                         capture_output=True, text=True, check=True).stdout
    assert "releases: 1" in out and "SEARCH" in out and "lap done" in out
    assert png.stat().st_size > 1000
    js = subprocess.run([sys.executable, str(ROOT / "scripts" / "replay_log.py"), str(p), "--json"],
                        capture_output=True, text=True, check=True).stdout
    assert json.loads(js)["samples"] == 10
