"""Tests for ``uavpp.autopilot``: SimAutopilot kinematics and MavlinkAutopilot with a fake link."""
import sys
import threading
import types

import numpy as np
import pytest

from uavpp.autopilot import Autopilot, MavlinkAutopilot, SimAutopilot
from uavpp.geo import ne_offset, offset_geopoint
from uavpp.types import GeoPoint

ORIGIN = GeoPoint(41.0, 29.0, 0.0)
LAP = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]


def quiet(**kw) -> SimAutopilot:
    """Noise-free simulator so assertions can be exact."""
    kw.setdefault("att_noise_rad", 0.0)
    kw.setdefault("pos_noise_m", 0.0)
    return SimAutopilot(ORIGIN, kw.pop("lap_ne", LAP), **kw)


def run(ap: SimAutopilot, seconds: float, dt: float = 0.05) -> None:
    for _ in range(int(seconds / dt)):
        ap.step(dt)


# --------------------------------------------------------------------------- SimAutopilot
def test_sim_starts_at_first_waypoint_in_auto():
    ap = quiet()
    assert ap.mode == "AUTO"
    assert np.allclose(ap.p, LAP[0])
    assert ap.laps_completed == 0


def test_sim_speed_and_acceleration_limits_respected():
    ap = quiet(speed=6.0, accel=2.0)
    for _ in range(400):
        prev = ap.v.copy()
        ap.step(0.05)
        assert np.linalg.norm(ap.v) <= 6.0 + 1e-6
        assert np.linalg.norm(ap.v - prev) / 0.05 <= 2.0 + 1e-6


def test_sim_completes_lap_and_counts_it_once_per_pass():
    ap = quiet()
    run(ap, 120)
    assert ap.laps_completed >= 1
    first = ap.laps_completed
    run(ap, 5)
    assert ap.laps_completed >= first  # never decreases


def test_sim_lap_counter_triggers_on_last_lap_waypoint_only():
    ap = quiet(lap_ne=[(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)], speed=10.0, accel=5.0)
    seen = []
    for _ in range(2000):
        ap.step(0.05)
        seen.append(ap.laps_completed)
        if ap.laps_completed == 1:
            break
    assert ap.laps_completed == 1
    # the counter only moved once the aircraft was near the final waypoint
    assert np.linalg.norm(ap.p - np.array([20.0, 20.0])) < 3.0


def test_sim_search_pattern_follows_lap_and_counts_passes():
    search = [(60.0, 0.0), (60.0, 20.0)]
    ap = quiet(search_ne=search, speed=12.0, accel=6.0)
    run(ap, 200)
    assert ap.laps_completed == 1  # the lap is only flown once
    assert ap.search_passes >= 1


def test_sim_guided_goto_reaches_and_holds_target():
    ap = quiet()
    target = offset_geopoint(ORIGIN, 25.0, -10.0, 30.0)
    ap.goto(target)
    assert ap.mode == "GUIDED"
    run(ap, 40)
    assert np.allclose(ap.p, [25.0, -10.0], atol=0.3)
    run(ap, 5)
    assert np.linalg.norm(ap.v) < 0.1  # holding


def test_sim_resume_mission_returns_to_auto():
    ap = quiet()
    ap.goto(offset_geopoint(ORIGIN, 5.0, 5.0))
    ap.resume_mission()
    assert ap.mode == "AUTO"
    assert ap._guided is None


def test_sim_tilt_matches_acceleration_direction():
    ap = quiet(lap_ne=[(0.0, 0.0), (500.0, 0.0)], speed=15.0, accel=3.0)
    ap.step(0.05)  # heading north, accelerating forward -> nose down
    assert ap.true_attitude.pitch < 0
    assert abs(ap.true_attitude.roll) < 1e-6


def test_sim_noise_free_telemetry_equals_truth():
    ap = quiet()
    run(ap, 5)
    tel = ap.telemetry()
    assert tel.attitude.roll == pytest.approx(ap.true_attitude.roll)
    assert tel.attitude.pitch == pytest.approx(ap.true_attitude.pitch)
    n, e = ne_offset(ORIGIN, tel.position)
    assert (n, e) == pytest.approx(tuple(ap.p), abs=1e-3)
    assert tel.position.alt == pytest.approx(30.0, abs=1.5)  # altitude noise is not configurable


def test_sim_attitude_bias_shifts_reported_but_not_true_attitude():
    bias = (np.radians(2.0), np.radians(-1.0), np.radians(3.0))
    ap = quiet(att_bias_rad=bias)
    ap.step(0.05)
    tel = ap.telemetry()
    assert tel.attitude.roll - ap.true_attitude.roll == pytest.approx(bias[0])
    assert tel.attitude.pitch - ap.true_attitude.pitch == pytest.approx(bias[1])


def test_sim_noise_is_reproducible_with_seeded_rng():
    a = SimAutopilot(ORIGIN, LAP, rng=np.random.default_rng(7))
    b = SimAutopilot(ORIGIN, LAP, rng=np.random.default_rng(7))
    a.step(0.1), b.step(0.1)
    assert a.telemetry() == b.telemetry()


def test_sim_noise_has_requested_scale():
    ap = SimAutopilot(ORIGIN, LAP, att_noise_rad=np.radians(1.0), pos_noise_m=2.0, rng=np.random.default_rng(1))
    ap.step(0.05)
    samples = [ap.telemetry() for _ in range(400)]
    yaws = np.array([(s.attitude.yaw - ap.true_attitude.yaw + np.pi) % (2 * np.pi) - np.pi for s in samples])
    assert np.std(yaws) == pytest.approx(np.radians(1.0), rel=0.25)
    norths = np.array([ne_offset(ORIGIN, s.position)[0] - ap.p[0] for s in samples])
    assert np.std(norths) == pytest.approx(2.0, rel=0.25)


def test_sim_servo_log_records_time_channel_pwm():
    ap = quiet()
    run(ap, 1.0)
    ap.set_servo(7, 1900)
    ap.set_servo(7, 1100)
    assert [(c, p) for _, c, p in ap.servo_log] == [(7, 1900), (7, 1100)]
    assert ap.servo_log[0][0] == pytest.approx(ap.t)


def test_listeners_receive_every_step():
    ap = quiet()
    got = []
    ap.add_listener(got.append)
    run(ap, 0.5)
    assert len(got) == 10
    assert got[-1].t == pytest.approx(0.5)


def test_sim_is_an_autopilot():
    assert isinstance(quiet(), Autopilot)


# --------------------------------------------------------------------------- MavlinkAutopilot
class Msg:
    def __init__(self, kind, **fields):
        self._kind = kind
        self.__dict__.update(fields)

    def get_type(self):
        return self._kind


class FakeMav:
    def __init__(self):
        self.sent = []

    def request_data_stream_send(self, *a):
        self.sent.append(("stream", a))

    def set_position_target_global_int_send(self, *a):
        self.sent.append(("pos", a))

    def command_long_send(self, *a):
        self.sent.append(("cmd", a))


class FakeConn:
    """Replays a scripted message list once released, then asks the autopilot to stop."""

    target_system, target_component = 1, 1

    def __init__(self, messages):
        self.mav = FakeMav()
        self.messages = list(messages)
        self.owner = {}
        self.modes = []
        self.go = threading.Event()
        self.done = threading.Event()

    def wait_heartbeat(self, timeout=None):
        return True

    def recv_match(self, **kw):
        self.go.wait(2.0)
        if self.messages:
            return self.messages.pop(0)
        self.owner["ap"]._running = False
        self.done.set()
        return None

    def mode_mapping(self):
        return {"GUIDED": 4, "AUTO": 3}

    def set_mode(self, mode_id):
        self.modes.append(mode_id)


@pytest.fixture
def fake_pymavlink(monkeypatch):
    holder = {}
    mavlink = types.SimpleNamespace(MAV_DATA_STREAM_ALL=0, MAV_FRAME_GLOBAL_RELATIVE_ALT_INT=6,
                                    MAV_CMD_DO_SET_SERVO=183)

    def make(url, **kw):
        return holder["conn"]

    mavutil = types.SimpleNamespace(mavlink=mavlink, mavlink_connection=make)
    pkg = types.ModuleType("pymavlink")
    pkg.mavutil = mavutil
    monkeypatch.setitem(sys.modules, "pymavlink", pkg)
    monkeypatch.setitem(sys.modules, "pymavlink.mavutil", mavutil)
    return holder


def connect(holder, messages, setup=None, **kw) -> tuple[MavlinkAutopilot, FakeConn]:
    conn = FakeConn(messages)
    holder["conn"] = conn
    ap = MavlinkAutopilot(clock=lambda: 12.5, **kw)  # receiver thread blocks until released
    conn.owner["ap"] = ap
    if setup:
        setup(ap)
    conn.go.set()
    assert conn.done.wait(2.0)
    return ap, conn


ATT = Msg("ATTITUDE", roll=0.1, pitch=-0.05, yaw=-0.5)
POS = Msg("GLOBAL_POSITION_INT", lat=410000000, lon=290000000, relative_alt=30500, vx=300, vy=-100, vz=50)


def test_mavlink_builds_telemetry_from_attitude_and_position(fake_pymavlink):
    ap, _ = connect(fake_pymavlink, [ATT, POS])
    tel = ap.telemetry()
    assert tel.t == 12.5
    assert (tel.position.lat, tel.position.lon, tel.position.alt) == pytest.approx((41.0, 29.0, 30.5))
    assert tel.attitude.yaw == pytest.approx((-0.5) % (2 * np.pi))  # wrapped into [0, 2pi)
    assert tel.vel_ned == pytest.approx((3.0, -1.0, 0.5))


def test_mavlink_ignores_position_before_first_attitude(fake_pymavlink):
    ap, _ = connect(fake_pymavlink, [POS])
    assert ap.telemetry() is None


def test_mavlink_notifies_listeners_per_position_message(fake_pymavlink):
    got = []
    connect(fake_pymavlink, [ATT, POS, POS], setup=lambda ap: ap.add_listener(got.append))
    assert len(got) == 2


def test_mavlink_counts_laps_only_on_configured_sequence(fake_pymavlink):
    msgs = [Msg("MISSION_ITEM_REACHED", seq=s) for s in (1, 4, 2, 4)]
    ap, _ = connect(fake_pymavlink, msgs, lap_last_seq=4)
    assert ap.laps_completed == 2


def test_mavlink_no_lap_counting_without_lap_last_seq(fake_pymavlink):
    ap, _ = connect(fake_pymavlink, [Msg("MISSION_ITEM_REACHED", seq=3)])
    assert ap.laps_completed == 0


def test_mavlink_goto_switches_to_guided_and_sends_position_only_target(fake_pymavlink):
    ap, conn = connect(fake_pymavlink, [])
    ap.goto(GeoPoint(41.0001, 29.0002, 25.0))
    assert conn.modes[-1] == 4  # GUIDED
    kind, args = conn.mav.sent[-1]
    assert kind == "pos"
    assert args[3] == 6 and args[4] == 0b0000111111111000
    assert args[5:8] == (410001000, 290002000, 25.0)


def test_mavlink_resume_mission_sets_auto(fake_pymavlink):
    ap, conn = connect(fake_pymavlink, [])
    ap.resume_mission()
    assert conn.modes == [3]


def test_mavlink_set_servo_sends_do_set_servo(fake_pymavlink):
    ap, conn = connect(fake_pymavlink, [])
    ap.set_servo(9, 1850)
    kind, args = conn.mav.sent[-1]
    assert kind == "cmd"
    assert args[2] == 183 and args[4] == 9 and args[5] == 1850


def test_mavlink_requests_data_stream_on_connect(fake_pymavlink):
    _, conn = connect(fake_pymavlink, [], stream_hz=10)
    assert conn.mav.sent[0][0] == "stream"
    assert conn.mav.sent[0][1][3] == 10


def test_mavlink_close_stops_receiver(fake_pymavlink):
    ap, _ = connect(fake_pymavlink, [])
    ap.close()
    assert ap._running is False
