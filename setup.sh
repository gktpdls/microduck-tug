#!/bin/bash
# Build a runnable workspace: the organisers' microduck-challenges at the commit our work started from, our patch
# applied, and this repository's src/ (onnx_graph.py), rl/, scripts/ and logs/ (the warm-start policy) copied on top.
#   usage: ./setup.sh [WORKDIR]        (default: ./workspace)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${1:-$HERE/workspace}
UPSTREAM=https://github.com/pollen-robotics/microduck-challenges
BASE=5cee942  # "Install the Arena 0.7.0 wheel ..." (2026-11-04), the last upstream commit before ours

git clone "$UPSTREAM" "$WORK"
cd "$WORK"
git checkout -q -b tug-league "$BASE"
git apply "$HERE/patches/tug_of_war.patch"
cp -r "$HERE/src" "$HERE/rl" "$HERE/scripts" "$HERE/logs" .
uv sync
echo "workspace ready: $WORK"
