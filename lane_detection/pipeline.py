"""Classical lane detection pipeline for dashcam footage.

Stages (each one is a small function so it can be inspected on its own):

1. ``color_mask``      keep pixels that look like white or yellow lane paint
2. ``detect_edges``    blur + Canny edge detection on the masked image
3. ``region_of_interest`` keep only the trapezoid of road in front of the car
4. ``find_segments``   probabilistic Hough transform -> short line segments
5. ``fit_lane``        split segments into left/right and fit one line per side
6. ``LaneTracker``     smooth the fitted lines over time to remove jitter
7. ``draw_lanes``      paint the lane lines and the lane area on the frame
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# A lane line is stored as x = slope * y + intercept. Parameterising by y
# (rather than y = m x + c) keeps near-vertical lines well behaved.
Line = tuple[float, float]


@dataclass
class Config:
    # Region of interest, as fractions of the frame size.
    roi_top: float = 0.62          # top edge of the trapezoid (fraction of height)
    roi_bottom: float = 0.93       # bottom edge, above the car's hood
    roi_top_left: float = 0.44
    roi_top_right: float = 0.58
    roi_bottom_left: float = 0.08
    roi_bottom_right: float = 0.97

    # Canny thresholds.
    canny_low: int = 50
    canny_high: int = 150

    # Hough transform parameters.
    hough_threshold: int = 15
    hough_min_length: int = 15
    hough_max_gap: int = 60

    # Segments flatter or steeper than this (|dy/dx|) are ignored.
    min_abs_slope: float = 0.45
    max_abs_slope: float = 2.5

    # Temporal smoothing.
    smoothing: float = 0.2          # weight of the newest measurement (0..1)
    max_missing_frames: int = 12    # keep drawing the last lane this long
    max_bottom_jump: float = 0.08   # reject fits that move > this * width at the bottom


# --------------------------------------------------------------------------
# Stage 1: colour mask
# --------------------------------------------------------------------------

def color_mask(frame: np.ndarray) -> np.ndarray:
    """Return a binary mask of white and yellow pixels.

    HLS separates brightness (L) from colour (H, S), which makes the paint
    stand out well even when the road surface brightness changes.
    """
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    white = cv2.inRange(hls, (0, 195, 0), (180, 255, 255))
    yellow = cv2.inRange(hls, (12, 80, 90), (38, 220, 255))
    return cv2.bitwise_or(white, yellow)


# --------------------------------------------------------------------------
# Stage 2: edges
# --------------------------------------------------------------------------

def detect_edges(mask: np.ndarray, cfg: Config) -> np.ndarray:
    blurred = cv2.GaussianBlur(mask, (5, 5), 0)
    return cv2.Canny(blurred, cfg.canny_low, cfg.canny_high)


# --------------------------------------------------------------------------
# Stage 3: region of interest
# --------------------------------------------------------------------------

def roi_polygon(shape: tuple[int, ...], cfg: Config) -> np.ndarray:
    h, w = shape[:2]
    return np.array(
        [[
            (int(w * cfg.roi_bottom_left), int(h * cfg.roi_bottom)),
            (int(w * cfg.roi_top_left), int(h * cfg.roi_top)),
            (int(w * cfg.roi_top_right), int(h * cfg.roi_top)),
            (int(w * cfg.roi_bottom_right), int(h * cfg.roi_bottom)),
        ]],
        dtype=np.int32,
    )


def region_of_interest(image: np.ndarray, cfg: Config) -> np.ndarray:
    keep = np.zeros_like(image)
    cv2.fillPoly(keep, roi_polygon(image.shape, cfg), 255)
    return cv2.bitwise_and(image, keep)


# --------------------------------------------------------------------------
# Stage 4: line segments
# --------------------------------------------------------------------------

def find_segments(edges: np.ndarray, cfg: Config) -> np.ndarray:
    """Return an (N, 4) array of segments (x1, y1, x2, y2)."""
    segments = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=cfg.hough_threshold,
        minLineLength=cfg.hough_min_length,
        maxLineGap=cfg.hough_max_gap,
    )
    if segments is None:
        return np.empty((0, 4), dtype=np.int32)
    return segments.reshape(-1, 4)


# --------------------------------------------------------------------------
# Stage 5: one line per side
# --------------------------------------------------------------------------

def split_segments(
    segments: np.ndarray, width: int, cfg: Config
) -> tuple[np.ndarray, np.ndarray]:
    """Split segments into left and right lane candidates.

    In image coordinates y grows downward, so the left lane line leans
    towards the right as it goes up (negative dy/dx) and the right lane the
    opposite way. Each side must also sit on its own half of the frame.
    """
    left, right = [], []
    mid = width / 2
    for x1, y1, x2, y2 in segments:
        if x1 == x2:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if not cfg.min_abs_slope <= abs(slope) <= cfg.max_abs_slope:
            continue
        if slope < 0 and max(x1, x2) < mid:
            left.append((x1, y1, x2, y2))
        elif slope > 0 and min(x1, x2) > mid:
            right.append((x1, y1, x2, y2))
    return np.array(left).reshape(-1, 4), np.array(right).reshape(-1, 4)


def fit_lane(segments: np.ndarray) -> Line | None:
    """Fit x = slope * y + intercept through the segment endpoints.

    Every endpoint is weighted by the length of its segment, so long, solid
    pieces of paint count for more than short specks of noise.
    """
    if len(segments) == 0:
        return None
    x = np.concatenate([segments[:, 0], segments[:, 2]]).astype(float)
    y = np.concatenate([segments[:, 1], segments[:, 3]]).astype(float)
    lengths = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
    weights = np.concatenate([lengths, lengths])
    if np.ptp(y) < 1:
        return None
    slope, intercept = np.polyfit(y, x, deg=1, w=weights)
    return float(slope), float(intercept)


# --------------------------------------------------------------------------
# Stage 6: temporal smoothing
# --------------------------------------------------------------------------

@dataclass
class _SideState:
    line: Line | None = None
    missing: int = 0


@dataclass
class LaneTracker:
    """Smooth lane lines across frames with an exponential moving average.

    A new measurement that jumps too far from the current estimate is treated
    as an outlier and ignored. When a side is not seen for a while it is
    dropped, so a stale lane is never drawn for long.
    """

    width: int
    height: int
    cfg: Config = field(default_factory=Config)
    left: _SideState = field(default_factory=_SideState)
    right: _SideState = field(default_factory=_SideState)

    def _x_at_bottom(self, line: Line) -> float:
        return line[0] * self.height * self.cfg.roi_bottom + line[1]

    def _update_side(self, state: _SideState, measured: Line | None) -> Line | None:
        if measured is not None and state.line is not None:
            jump = abs(self._x_at_bottom(measured) - self._x_at_bottom(state.line))
            if jump > self.cfg.max_bottom_jump * self.width:
                measured = None  # outlier

        if measured is None:
            state.missing += 1
            if state.missing > self.cfg.max_missing_frames:
                state.line = None
            return state.line

        state.missing = 0
        if state.line is None:
            state.line = measured
        else:
            a = self.cfg.smoothing
            state.line = (
                a * measured[0] + (1 - a) * state.line[0],
                a * measured[1] + (1 - a) * state.line[1],
            )
        return state.line

    def update(self, left: Line | None, right: Line | None) -> tuple[Line | None, Line | None]:
        return self._update_side(self.left, left), self._update_side(self.right, right)


# --------------------------------------------------------------------------
# Stage 7: drawing
# --------------------------------------------------------------------------

def _endpoints(line: Line, y_top: int, y_bottom: int) -> tuple[tuple[int, int], tuple[int, int]]:
    slope, intercept = line
    return (
        (int(round(slope * y_bottom + intercept)), y_bottom),
        (int(round(slope * y_top + intercept)), y_top),
    )


def draw_lanes(
    frame: np.ndarray,
    left: Line | None,
    right: Line | None,
    cfg: Config,
    thickness: int = 10,
) -> np.ndarray:
    h = frame.shape[0]
    y_top, y_bottom = int(h * cfg.roi_top), int(h * cfg.roi_bottom)
    output = frame.copy()

    if left is not None and right is not None:
        lb, lt = _endpoints(left, y_top, y_bottom)
        rb, rt = _endpoints(right, y_top, y_bottom)
        area = frame.copy()
        cv2.fillPoly(area, [np.array([lb, lt, rt, rb], dtype=np.int32)], (80, 200, 0))
        output = cv2.addWeighted(area, 0.35, frame, 0.65, 0)

    for line in (left, right):
        if line is not None:
            p1, p2 = _endpoints(line, y_top, y_bottom)
            cv2.line(output, p1, p2, (40, 40, 255), thickness, cv2.LINE_AA)

    return output


# --------------------------------------------------------------------------
# Putting it together
# --------------------------------------------------------------------------

@dataclass
class FrameResult:
    output: np.ndarray
    left: Line | None
    right: Line | None
    stages: dict[str, np.ndarray]


class LaneDetector:
    """Run the full pipeline frame by frame, keeping state between frames."""

    def __init__(self, width: int, height: int, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.width, self.height = width, height
        self.tracker = LaneTracker(width, height, self.cfg)

    def process(self, frame: np.ndarray) -> FrameResult:
        cfg = self.cfg
        mask = color_mask(frame)
        edges = detect_edges(mask, cfg)
        roi = region_of_interest(edges, cfg)
        segments = find_segments(roi, cfg)
        left_segs, right_segs = split_segments(segments, self.width, cfg)
        left, right = self.tracker.update(fit_lane(left_segs), fit_lane(right_segs))
        output = draw_lanes(frame, left, right, cfg)
        return FrameResult(
            output=output,
            left=left,
            right=right,
            stages={
                "1_color_mask": mask,
                "2_edges": edges,
                "3_roi": roi,
                "4_segments": _draw_segments(frame, left_segs, right_segs, cfg),
                "5_output": output,
            },
        )


def _draw_segments(
    frame: np.ndarray, left: np.ndarray, right: np.ndarray, cfg: Config
) -> np.ndarray:
    canvas = frame.copy()
    cv2.polylines(canvas, roi_polygon(frame.shape, cfg), True, (255, 255, 0), 2)
    for segs, colour in ((left, (255, 0, 255)), (right, (0, 255, 255))):
        for x1, y1, x2, y2 in segs:
            cv2.line(canvas, (int(x1), int(y1)), (int(x2), int(y2)), colour, 3)
    return canvas
