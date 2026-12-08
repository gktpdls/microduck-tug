#!/bin/sh
# usage: watch_eval.sh RUN_DIR TAG [MAX_ITER] — as each model_N.pt lands, export it (publish --dry-run), rate it
# (arena score) and play it against the whole cup-3 field (eval_field3.sh, 30 bouts), then append a summary line:
# checkpoint, rating, field total, worst opponents. Ends after MAX_ITER's checkpoint (default 999).
RUN=$1; TAG=$2; MAX=${3:-999}; S=$(cd "$(dirname "$0")" && pwd); cd "$S/../.."
SUM=logs/field3/$TAG.summary; touch $SUM
while :; do
  for f in $(ls $RUN/model_*.pt 2>/dev/null | sort -V); do
    n=$(basename $f .pt | sed 's/model_//'); grep -q "^$n " $SUM && continue
    sleep 30  # let the checkpoint finish writing
    out=logs/eval/${TAG}_$n; mkdir -p $out
    if [ -s $RUN/policy_$n.onnx ]; then cp $RUN/policy_$n.onnx $out/policy.onnx  # report/myppo.py exports its own
    else uv run publish --run $RUN --checkpoint $n --repo local/microduck-eval --dry-run --allow-dirty >/dev/null 2>&1 &&
      cp publish-eval/policy.onnx $out/policy.onnx || { echo "$n export-failed" >> $SUM; continue; }; fi
    rating=$(CUDA_VISIBLE_DEVICES= uv run --group workshop arena score $out/policy.onnx --event tug-of-war 2>&1 | sed -n 's/.*rating: \(.*\) cm.*/\1/p')
    $S/eval_field3.sh $out/policy.onnx logs/field3/${TAG}_$n 30 > logs/field3/${TAG}_$n.txt 2>&1
    total=$(tail -1 logs/field3/${TAG}_$n.txt)
    worst=$(sed -n '2,6p' logs/field3/${TAG}_$n.txt | awk '{printf "%s %d-%d, ", $3, $1, $2}')
    echo "$n rating ${rating:-?} | $total | worst: $worst" >> $SUM
  done
  ls $RUN/model_$MAX.pt >/dev/null 2>&1 && grep -q "^$MAX " $SUM && break
  sleep 60
done
