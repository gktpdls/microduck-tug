#!/bin/sh
# usage: rr_run.sh OUTDIR BOUTS PAR POLICY... — every pair of POLICY once, BOUTS bouts each, PAR at a time, on CPU.
# One JSON file per pair in OUTDIR; pairs already there are skipped (resumable).
OUT=$1; N=$2; P=$3; shift 3; S=$(cd "$(dirname "$0")" && pwd); mkdir -p "$OUT"
set -- "$@"; L=$(printf '%s\n' "$@")
printf '%s\n' "$L" | awk '{p[NR]=$0} END{for(i=1;i<=NR;i++)for(j=i+1;j<=NR;j++)print p[i], p[j]}' | while read a b; do
  f="$OUT/$(basename $(dirname $a))_$(basename $a .onnx)__$(basename $(dirname $b))_$(basename $b .onnx).json"
  [ -s "$f" ] || echo "$a $b $f"; done | \
  xargs -P "$P" -L 1 sh -c 'CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 uv run --offline python '"$S"'/rr_pair.py "$0" "$1" '"$N"' > "$2.tmp" 2>/dev/null && mv "$2.tmp" "$2"'
echo done: $(ls "$OUT"/*.json | wc -l) pairs
