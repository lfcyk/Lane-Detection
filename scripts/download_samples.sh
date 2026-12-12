#!/usr/bin/env bash
# Download the sample dashcam clips used in this project.
# Source: Udacity's CarND-LaneLines-P1 repository (MIT License,
# Copyright (c) 2016-2019 Udacity, Inc.).
set -euo pipefail
base="https://raw.githubusercontent.com/udacity/CarND-LaneLines-P1/master/test_videos"
mkdir -p videos
for name in solidWhiteRight solidYellowLeft challenge; do
  if [ ! -f "videos/$name.mp4" ]; then
    echo "downloading $name.mp4"
    curl -sSfL -o "videos/$name.mp4" "$base/$name.mp4"
  fi
done
echo "done: $(ls videos)"
