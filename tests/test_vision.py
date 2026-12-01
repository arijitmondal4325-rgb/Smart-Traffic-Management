"""Unit tests for the vision tracking/waiting pipeline (no real video needed)."""

import pytest

from vision.detector import Detection
from vision.tracker import VehicleRegistry
from vision.waiting_time import WaitingTimeEstimator, movement_between


def _det(track_id, cx, cy, cls=2):
    return Detection(
        x1=cx - 10, y1=cy - 20, x2=cx + 10, y2=cy + 20,
        cx=cx, cy=cy, class_id=cls, class_name="car" if cls == 2 else "truck",
        confidence=0.9, track_id=track_id,
    )


def test_same_vehicle_not_double_counted():
    reg = VehicleRegistry("North")
    # Same track id seen 5 times -> only one vehicle counted.
    for _ in range(5):
        reg.update([_det(7, 100.0, 100.0)], frame_index=0)
    assert reg.vehicle_count == 1
    assert reg.unique_vehicles_seen == 1


def test_distinct_tracks_counted_separately():
    reg = VehicleRegistry("South")
    reg.update([_det(1, 50.0, 50.0), _det(2, 200.0, 200.0)], frame_index=0)
    assert reg.vehicle_count == 2


def test_waiting_only_after_stopped_threshold():
    est = WaitingTimeEstimator(movement_threshold_px=6.0, stopped_frames_required=4, default_fps=30.0)
    # Vehicle stops (no movement) for 3 frames: no waiting yet.
    waiting = 0.0
    for cx, cy in [(100, 100)] * 3:
        waiting = est.observe("v", cx, cy)
    assert waiting == pytest.approx(0.0)
    # 4th stopped frame -> counting starts.
    waiting = est.observe("v", 100, 100)
    assert waiting == pytest.approx(1.0 / 30.0)


def test_moving_vehicle_does_not_wait():
    reg = VehicleRegistry("North", movement_threshold=6.0, stopped_frames_required=4, lost_timeout=10)
    # Vehicle moves each frame by 50 px: never counts as waiting.
    for i in range(20):
        reg.update([_det(1, 100.0 + i * 50.0, 100.0)], frame_index=i)
    assert reg.waiting_vehicle_count == 0
    assert reg.total_waiting_time == 0.0


def test_lost_vehicle_is_removed_and_counted_as_exited():
    reg = VehicleRegistry("North", lost_timeout=5)
    reg.update([_det(3, 100.0, 100.0)], frame_index=0)
    assert reg.vehicle_count == 1
    # Nothing seen for 6 frames -> removed.
    reg.update([], frame_index=6)
    assert reg.vehicle_count == 0
    assert reg.exited_count == 1


def test_fallback_ids_are_linked_by_proximity():
    reg = VehicleRegistry("North", fallback_match_dist=80.0)
    reg.update([_det(None, 100.0, 100.0)], frame_index=0)       # no tracker id yet
    reg.update([_det(None, 102.0, 101.0)], frame_index=1)       # near previous position
    assert reg.vehicle_count == 1
    assert reg.unique_vehicles_seen == 1


def test_movement_helper():
    assert movement_between(0, 0, 3, 4) == pytest.approx(5.0)