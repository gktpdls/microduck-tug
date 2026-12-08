#!/bin/bash
# Build a runnable workspace: the organisers' microduck-challenges at the commit our work started from, one of our
# patches applied, and this repository's src/ (onnx_graph.py), rl/, scripts/ and logs/ (tools, warm-start policy)
# copied on top.
#   usage: ./setup.sh [--experiments] [WORKDIR]
#     default        the cup-3 submission code (commit e5610f7): patches/tug_of_war.patch   -> ./workspace
#     --experiments  the code E1-E4 ran on (commit 7aab0ad): patches/experiments_7aab0ad.patch -> ./workspace-exp
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PATCH=$HERE/patches/tug_of_war.patch; DEFAULT=$HERE/workspace
if [ "${1:-}" = "--experiments" ]; then PATCH=$HERE/patches/experiments_7aab0ad.patch; DEFAULT=$HERE/workspace-exp; shift; fi
WORK=${1:-$DEFAULT}
UPSTREAM=https://github.com/pollen-robotics/microduck-challenges
BASE=5cee942  # "Install the Arena 0.7.0 wheel ..." (2026-11-04), the last upstream commit before ours

git clone "$UPSTREAM" "$WORK"
cd "$WORK"
git checkout -q -b tug-league "$BASE"
git apply "$PATCH"
cp -r "$HERE/src" "$HERE/rl" "$HERE/scripts" "$HERE/logs" .
uv sync
echo "workspace ready: $WORK ($(basename "$PATCH"))"
