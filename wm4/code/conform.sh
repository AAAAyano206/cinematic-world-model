#!/bin/bash
# Multiply presentation, decode and duration timestamps. Preserve all compressed video samples.
set -eu
ffmpeg -loglevel error -y -i "$1" -map 0:v:0 -an -c:v copy -bsf:v 'setts=pts=PTS*5:dts=DTS*5:duration=DURATION*5' -video_track_timescale 15360 -movflags faststart "$2"
