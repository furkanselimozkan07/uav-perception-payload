# Roadmap

## Vision

A small, fully testable perception → payload chain for SUAS-style UAV missions: every stage
(video sync, detection, geolocation, tracking, ballistics, mission rules, mapping) runs and is
verified on a laptop through the closed-loop simulator, and each stage is honest about its
uncertainty. Hardware-facing pieces (MAVLink, TensorRT, GStreamer) stay thin adapters behind
interfaces that the simulator can replace.

## Backlog

- [x] Georeference the risk-map mosaic: world file + JSON metadata export, and unit tests for `mapping.py`
- [x] Unit tests for `detection.py` (ColorDetector boxes/area filters/confidence, YOLO adapter with a stub model, drawing)
- [x] Unit tests for `autopilot.py` (SimAutopilot kinematics/noise, MAVLink lap counting with a fake connection)
- [x] Mission event log as JSONL + a `scripts/replay_log.py` that re-plots a flight from logs
- [ ] Coverage report for the lawnmower search: fraction of the search area seen vs. time
- [ ] Lawnmower planner: choose lane spacing from camera footprint, altitude and desired overlap
- [ ] Terrain-aware geolocation (DEM lookup hook instead of flat ground) with tests
- [ ] Fit payload drag coefficient from logged drop tests (least-squares CLI)
- [ ] Wind estimator from groundspeed/airspeed during the waypoint lap, feeding the ballistics planner
- [ ] Detector evaluation script: precision/recall and geolocation error against ground-truth CSV
- [ ] Mosaic export as GeoTIFF/tiles when `rasterio` is available (optional extra)
- [ ] Config validation for `configs/mission.yaml` with clear error messages
- [ ] Motion-blur and exposure model in the simulator renderer
- [ ] ROS 2 node wrappers (optional, separate `ros/` package)
- [ ] YOLO dataset export from the simulator (images + YOLO-format labels) and a training notebook
- [ ] Multi-target-class tracking stress test with clutter and false-positive bursts

## Changelog

- 2026-12-03 — Flight log: `uavpp.flightlog` (`FlightLogger` JSONL writer for telemetry, mission events and geolocated fixes;
  crash-tolerant `read_log`), `SearchDetectDeliver.on_event` hook, `run_sim.py --log`, and `scripts/replay_log.py`
  (summary, event timeline, top-view/altitude/speed plot). 8 new tests.
- 2026-11-26 — Tests for `autopilot.py`: SimAutopilot (speed/accel limits, lap and search-pass counting, guided hold,
  tilt direction, attitude bias, seeded noise scale, servo log, listeners) and MavlinkAutopilot against a fake
  `pymavlink` link (telemetry assembly, yaw wrap, lap counting, GUIDED target message, AUTO resume, DO_SET_SERVO).
- 2026-11-14 — Tests for `detection.py`: ColorDetector (boxes, area filters, speckle removal, fill-ratio confidence),
  YoloDetector against a stubbed `ultralytics` (class remap, unmapped/tiny drops, parameters, missing-dependency error),
  `draw_detections`.
- 2026-10-29 — Mosaic export: `GeoMosaic.save()` writes the image with an ESRI world file (EPSG:4326) and
  JSON metadata, so the risk map opens georeferenced in QGIS; first test suite for `mapping.py`
  (grid maths, placement, blending, spacing, phase-correlation recovery).
