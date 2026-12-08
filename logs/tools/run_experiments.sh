#!/bin/sh
# E1-E4 as run for the report (2026-11-17~18, code at commit 7aab0ad: ./setup.sh --experiments), one after another
# on one GPU, 300 iterations each, checkpoints at 0/100/200/300. After each run its checkpoints are evaluated in the
# background (watch_eval.sh: rating + the cup-3 field, 30 bouts each) into logs/field3/<name>.summary.
#   E1  rsl_rl PPO, opponents drawn by TUG_POOL = reference / uniform / pfsp
#   E2  own PPO (rl/myppo.py) vs rsl_rl PPO, both PFSP          (rsl_rl side = E1's pfsp runs)
#   E3  own PPO, initial lr 1e-4 / 1e-3 / 1e-2                    (1e-3 = E2's own-PPO runs)
#   E4  own PPO vs own A2C, lr 1e-3                               (PPO side = E2's own-PPO runs)
# usage: logs/tools/run_experiments.sh [GPU]      (default GPU 0)
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=${1:-0}
myppo() {  # NAME SEED [extra args]
  name=$1; seed=$2; shift 2
  uv run python rl/myppo.py --run-name $name --seed $seed --iters 300 "$@" > logs/$name.log 2>&1
  PAR=16 nohup logs/tools/watch_eval.sh $(ls -d logs/myppo/*_$name | tail -1) $name 300 >> logs/watch.log 2>&1 &
}
rslrl() {  # NAME SEED POOL
  name=$1; seed=$2; pool=$3
  TUG_POOL=$pool uv run train Mjlab-TugOfWar-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 301 \
    --agent.save-interval 100 --agent.seed $seed --agent.logger tensorboard --agent.run-name $name > logs/$name.log 2>&1
  PAR=16 nohup logs/tools/watch_eval.sh $(ls -d logs/rsl_rl/tug_of_war/*_$name | tail -1) $name 300 >> logs/watch.log 2>&1 &
}
for s in 1 2 3; do rslrl E1_ref_s$s $s reference; done                 # E1
for s in 1 2 3; do rslrl E1_uni_s$s $s uniform; done
for s in 1 2 3; do rslrl E1_pfsp_s$s $s pfsp; done
for s in 1 2 3; do myppo myppo_pfsp_s$s $s; done                         # E2, E3 (1e-3), E4 (PPO)
for s in 1 2 3; do myppo myppo_lr1e-4_s$s $s --lr 1e-4; done             # E3
for s in 1 2 3; do myppo myppo_lr1e-2_s$s $s --lr 1e-2; done
for s in 1 2 3; do myppo myppo_a2c_s$s $s --algo a2c; done               # E4
wait
