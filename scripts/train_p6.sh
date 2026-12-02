#!/bin/bash
# P6: P5-1400 resumed for 501 iterations on P6's pool (TUG_POOL=pfsp, the default: P5's pool plus the unseen cup-2
# entries and our past selves, juicenv weighted 6). P5's checkpoint first had its critic widened for the opponents P6
# added (the critic reads a one-hot opponent id): uv run python scripts/grow_critic.py IN.pt OUT.pt NEW_OPPONENTS
cd "$(dirname "$0")/.."
CUDA_VISIBLE_DEVICES=0 uv run train Mjlab-TugOfWar-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 501 \
  --agent.save-interval 100 --agent.resume True --agent.load-run "${P5_RUN:-2026-11-18_13-30-00_P5_1400_grown}" \
  --agent.load-checkpoint model_1400.pt --agent.logger tensorboard --agent.run-name leagueP6
