#!/bin/bash
# P10 (the cup-3 winner, checkpoint 1840): P6-1700 fine-tuned gently on P6's own pool, adaptive lr starting at 3e-4
# with desired KL 0.003 (P6: 1e-3 at 0.01), 200 iterations, a checkpoint every 20.
cd "$(dirname "$0")/.."
CUDA_VISIBLE_DEVICES=0 uv run train Mjlab-TugOfWar-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 201 \
  --agent.save-interval 20 --agent.resume True --agent.load-run "${P6_RUN:-2026-11-18_13-17-15_leagueP6}" \
  --agent.load-checkpoint model_1700.pt --agent.algorithm.learning-rate 3e-4 --agent.algorithm.desired-kl 0.003 \
  --agent.logger tensorboard --agent.run-name leagueP10
