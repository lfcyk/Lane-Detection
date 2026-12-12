# Lane Detection

Finds the lane lines in dashcam video with classical computer vision (OpenCV, no machine learning) and draws them, along with the lane area, on every frame.

![Lane detection on a highway clip with shadows and changing road surface](docs/images/demo_challenge.gif)

## Quick start

```bash
pip install -r requirements.txt
./scripts/download_samples.sh                 # fetches three sample clips into videos/
python detect.py videos/challenge.mp4 output/challenge.mp4
```

To also save an image of every pipeline stage at a given moment (this is how the images below were made):

```bash
python detect.py videos/challenge.mp4 output/challenge.mp4 --stages-at 4 --stages-dir stages
```

Run the tests with `python -m pytest`.

## How it works

Each frame goes through seven small steps. They all live in [`lane_detection/pipeline.py`](lane_detection/pipeline.py), and every threshold and region boundary is a field of `Config`.

**1. Colour mask.** The frame is converted to HLS colour space, which separates brightness from colour. Pixels that are very bright (white paint) or yellow and saturated (yellow paint) are kept. This is what makes the pipeline cope with shadows and with pale concrete, where plain greyscale edge detection struggles.

![Colour mask](docs/images/stage_1_color_mask.jpg)

**2. Edges.** A Gaussian blur followed by Canny edge detection turns the paint blobs into thin outlines.

![Edges](docs/images/stage_2_edges.jpg)

**3. Region of interest.** Everything outside a trapezoid in front of the car is blanked out. That removes the sky, other lanes' cars, guard rails and the car's own hood.

![Region of interest](docs/images/stage_3_roi.jpg)

**4. Line segments.** A probabilistic Hough transform finds straight segments among the edges. Segments that are too flat or too steep are dropped, and the rest are sorted into left lane (leaning right, on the left half of the frame, shown in magenta) and right lane (shown in yellow). The cyan outline is the region of interest.

![Hough segments](docs/images/stage_4_segments.jpg)

**5. One line per side.** For each side, a single line `x = slope * y + intercept` is fitted through the segment endpoints, weighting each point by its segment's length so long solid stripes count more than specks. Writing x as a function of y keeps near-vertical lines numerically stable.

**6. Smoothing over time.** An exponential moving average blends each new fit with the previous estimate, which removes frame-to-frame jitter. A fit that jumps too far from the current estimate is treated as an outlier and skipped, and if a side goes undetected for about half a second it stops being drawn instead of freezing in place.

**7. Drawing.** The two lines are drawn in red and the area between them is shaded green.

![Final output](docs/images/stage_5_output.jpg)

## Limitations

This is a deliberately simple, classical pipeline, and it has the limits you would expect:

- **Straight lines only.** Lanes are modelled as straight lines, so on sharp bends the drawn line cuts the corner. A bird's-eye perspective transform plus a polynomial fit would handle curves.
- **Fixed camera geometry.** The region of interest is hand-tuned fractions of the frame. A camera mounted differently, or a steep hill, needs a different `Config`.
- **Daylight, dry roads.** The colour thresholds assume clearly visible paint. Night driving, rain, glare, worn paint and snow would all break it.
- **Lane changes.** Each side is assumed to stay on its half of the frame, so the overlay drops out briefly while the car changes lanes.

## Project layout

```
detect.py                  command line entry point
lane_detection/pipeline.py all pipeline stages and the LaneDetector class
tests/test_pipeline.py     unit tests on synthetic images
scripts/download_samples.sh fetches the sample clips
docs/images/               images used in this README
```

## Credits

The sample clips come from Udacity's [CarND-LaneLines-P1](https://github.com/udacity/CarND-LaneLines-P1) repository (MIT License, Copyright (c) 2016-2019 Udacity, Inc.). They are downloaded on demand rather than stored in this repository. The demo GIF and stage images are derived from the `challenge.mp4` clip.
