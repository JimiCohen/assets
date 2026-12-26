#!/bin/bash
set -e; D=$(cd "$(dirname "$0")" && pwd); W=$(mkdir -p "$1" && cd "$1" && pwd); export PY=${PY:-python3}
"$D/render_all.sh" "$W/final"; cd "$D"; $PY post.py "$W/final" "$W/png"; $PY sound.py "$W/sound.wav"
ffmpeg -y -loglevel error -framerate 24 -i "$W/png/%04d.png" -i "$W/sound.wav" -c:v libx264 -preset slow -crf 17 -pix_fmt yuv420p -vf scale=out_color_matrix=bt709:out_range=tv \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:a aac -b:a 256k -t 14 -movflags +faststart "$D/../final.mp4"
