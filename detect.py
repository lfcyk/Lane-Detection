"""Draw detected lane lines on a dashcam video.

Usage:
    python detect.py input.mp4 output.mp4
    python detect.py input.mp4 output.mp4 --stages-at 3.0 --stages-dir docs/images
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from lane_detection import LaneDetector


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="input video")
    parser.add_argument("output", type=Path, help="output video (.mp4)")
    parser.add_argument("--stages-at", type=float, metavar="SECONDS",
                        help="also save an image of every pipeline stage at this time")
    parser.add_argument("--stages-dir", type=Path, default=Path("stages"),
                        help="where to save the stage images (default: stages/)")
    args = parser.parse_args(argv)

    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        print(f"error: cannot open {args.input}", file=sys.stderr)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    detector = LaneDetector(width, height)
    stage_frame = round(args.stages_at * fps) if args.stages_at is not None else None

    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = detector.process(frame)
        writer.write(result.output)
        if index == stage_frame:
            args.stages_dir.mkdir(parents=True, exist_ok=True)
            for name, image in result.stages.items():
                cv2.imwrite(str(args.stages_dir / f"{args.input.stem}_{name}.jpg"), image)
        index += 1
        if total and index % 50 == 0:
            print(f"\r{index}/{total} frames", end="", flush=True)

    cap.release()
    writer.release()
    print(f"\rwrote {index} frames to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
