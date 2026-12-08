#!/bin/sh
# usage: eval_field.sh POLICY.onnx OUTDIR [BOUTS] — POLICY against every cup-3 entrant's full entry (lookup tables
# and all, as the cup runs them), on CPU, then a table sorted by our wins, the worst first. In-pool opponents marked *.
P=$1; OUT=$2; N=${3:-30}; S=$(cd "$(dirname "$0")" && pwd)
cd "$S/../.." && mkdir -p "$OUT"
ls logs/rivals/cup3/*.onnx | while read f; do [ $(stat -c%s "$f") -gt 1000 ] && echo "$f"; done | \
  xargs -P ${PAR:-48} -I{} sh -c 'n=$(basename {} .onnx); CUDA_VISIBLE_DEVICES= uv run --offline python '"$S"'/cup_sim.py '"$P"' {} --bouts '"$N"' --salt field > '"$OUT"'/$n.txt 2>&1'
POOL=" azukiq greecree witcheer Unique007 BabyClaw AndoShy juicenv nikghodki lphatnguyen RSanchez996 "
for t in "$OUT"/*.txt; do n=$(basename "$t" .txt); l=$(grep "^A " "$t" | tail -1)
  w=$(echo "$l" | sed -n 's/^A \([0-9]*\) · B \([0-9]*\).*/\1/p'); b=$(echo "$l" | sed -n 's/^A [0-9]* · B \([0-9]*\).*/\1/p')
  case "$POOL" in *" $n "*) m="*";; *) m=" ";; esac
  echo "${w:-?} ${b:-?} $m$n"; done | sort -n | awk 'BEGIN{print "wins losses opponent"} {print; if ($1!="?") {t+=$1; g+=$1+$2}} END{printf "total %d/%d (%.0f%%)\n", t, g, 100*t/g}'
