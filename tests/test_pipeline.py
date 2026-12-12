import cv2
import numpy as np

from lane_detection import Config, LaneDetector
from lane_detection.pipeline import LaneTracker, fit_lane, split_segments


def synthetic_road(width=960, height=540):
    """A dark road with a yellow left line and a white right line."""
    frame = np.full((height, width, 3), 60, dtype=np.uint8)
    cv2.line(frame, (150, 500), (430, 340), (0, 210, 230), 12)   # yellow (BGR)
    cv2.line(frame, (870, 500), (550, 340), (255, 255, 255), 12)  # white
    return frame


def test_detects_both_lines_on_synthetic_road():
    frame = synthetic_road()
    detector = LaneDetector(frame.shape[1], frame.shape[0])
    result = detector.process(frame)
    assert result.left is not None and result.right is not None
    y = 500
    left_x = result.left[0] * y + result.left[1]
    right_x = result.right[0] * y + result.right[1]
    assert abs(left_x - 150) < 25
    assert abs(right_x - 870) < 25


def test_blank_road_finds_nothing():
    frame = np.full((540, 960, 3), 60, dtype=np.uint8)
    result = LaneDetector(960, 540).process(frame)
    assert result.left is None and result.right is None


def test_split_rejects_flat_and_wrong_side_segments():
    segments = np.array([
        [100, 500, 300, 380],   # left lane
        [700, 380, 900, 500],   # right lane
        [100, 400, 400, 405],   # almost horizontal
        [600, 500, 800, 380],   # left-leaning but on the right half
    ])
    left, right = split_segments(segments, 960, Config())
    assert left.tolist() == [[100, 500, 300, 380]]
    assert right.tolist() == [[700, 380, 900, 500]]


def test_fit_lane_recovers_line():
    # x = -1.5 * y + 900
    segs = np.array([[900 - 1.5 * 500, 500, 900 - 1.5 * 400, 400]])
    slope, intercept = fit_lane(segs)
    assert np.isclose(slope, -1.5) and np.isclose(intercept, 900)


def test_tracker_ignores_outlier_and_forgets_lost_lane():
    cfg = Config(max_missing_frames=2)
    tracker = LaneTracker(960, 540, cfg)
    good = (-1.5, 900.0)
    tracker.update(good, None)
    left, _ = tracker.update((-1.5, 1300.0), None)  # jumps 400px: outlier
    assert left == good
    for _ in range(3):
        left, _ = tracker.update(None, None)
    assert left is None
