#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
# Top = old, bottom = shared hull. Left = front, right = rear. Keep all 480 samples.
ffmpeg -loglevel error -y -i base/pxfront.mp4 -i base/pxrear.mp4 -i g6/pbnear.mp4 -i g6/pbback.mp4 -filter_complex '[0:v][1:v]hstack[top];[2:v][3:v]hstack[bottom];[top][bottom]vstack,scale=1920:1080:flags=lanczos' -an -c:v libx264 -threads 3 -preset veryfast -crf 18 -movflags +faststart compare.mp4
bash ../2026-12-28-vector/engine/conform.sh compare.mp4 compare-slow.mp4
