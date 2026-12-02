"""usage: grow_critic.py IN.pt OUT.pt NEW_OPPONENTS
Widen a checkpoint's critic for a pool grown at its END: the one-hot opponent_id sits just before time_left (the
critic's last column), so NEW_OPPONENTS columns are inserted before the last one. Their first-layer weights and Adam
moments are zero (the critic starts ignoring them, as it would an opponent never drawn), their normalizer is
mean 0, var 1. The actor and everything else are copied unchanged."""
import sys

import torch

src, dst, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = torch.load(src, map_location="cpu", weights_only=False)
c = d["critic_state_dict"]
old = c["mlp.0.weight"].shape[1]
at = old - 1  # before time_left


def widen(t, fill):
    pad = torch.full((*t.shape[:-1], k), fill, dtype=t.dtype)
    return torch.cat([t[..., :at], pad, t[..., at:]], dim=-1)


for name, fill in (("obs_normalizer._mean", 0.0), ("obs_normalizer._var", 1.0), ("obs_normalizer._std", 1.0),
                   ("mlp.0.weight", 0.0)):
    c[name] = widen(c[name], fill)
grown = [i for i, s in d["optimizer_state_dict"]["state"].items()
         if s["exp_avg"].dim() == 2 and s["exp_avg"].shape[1] == old]
assert len(grown) == 1, grown
for key in ("exp_avg", "exp_avg_sq"):
    s = d["optimizer_state_dict"]["state"][grown[0]]
    s[key] = widen(s[key], 0.0)
torch.save(d, dst)
print(f"critic input {old} -> {old + k} (inserted at {at}); optimizer state {grown[0]} widened")
