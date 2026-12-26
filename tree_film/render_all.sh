#!/bin/bash
# usage: PY=/path/to/python ./render_all.sh FRAMES_DIR   (resumable; interleaved passes give an early preview)
cd "$(dirname "$0")"; PY=${PY:-python3}
for o in 0 2 1 3; do $PY render.py "$1" $o-335:4 100 12 2>&1 | grep --line-buffered -E "^frame|Error|build"; done
