"""PPO and A2C for the Tug of War, written from scratch in PyTorch (the course project's own implementation).

--algo ppo (default): the clipped surrogate and clipped value loss, each rollout reused for 5 epochs x 4 mini-batches.
--algo a2c: the plain advantage actor-critic policy gradient (log pi x advantage, no ratio, no clipping), an
unclipped value loss and ONE gradient step per rollout on the whole batch. Everything else is shared (GAE, the
normalizers, the KL-adaptive learning rate, the networks, the warm start), so a comparison isolates the algorithm.

Same problem as `uv run train` (rsl_rl's PPO), so the two can be compared on equal terms:
- the environment: mjlab's ManagerBasedRlEnv built from the task's own config (state, action, reward unchanged);
- the networks: actor 61 -> 512 -> 256 -> 128 -> 14 (ELU), warm-started from N3-400 like WarmStartActor;
  critic on the privileged observations, fresh; both with a running observation normalizer;
- the hyperparameters: RL_CFG's (24 steps x 4096 envs a rollout, 5 epochs x 4 mini-batches, clip 0.2,
  clipped value loss, value coef 1.0, entropy 0.01, gamma 0.99, lambda 0.95, Adam 1e-3 with the KL-adaptive
  schedule at 0.01, grad norm 1.0, initial action std 0.5).

What is implemented here: rollout storage, Generalized Advantage Estimation with time-out bootstrapping, the
clipped surrogate objective, the clipped value loss, the entropy bonus, the adaptive learning rate, observation
normalization, logging (TensorBoard, the same tags as rsl_rl) and ONNX export (61 -> 14, normalizer baked in).

usage (one GPU; TUG_POOL picks the opponents, see env.py):
  CUDA_VISIBLE_DEVICES=1 uv run python rl/myppo.py --run-name myppo_s1 --seed 1 --iters 300
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

TASK = "Mjlab-TugOfWar-MicroDuck"
ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------------------------- networks
class RunningNorm(nn.Module):
    """y = (x - mean) / (std + eps), mean and var tracked over every observation seen (parallel Welford)."""

    def __init__(self, dim: int, eps: float = 1e-2):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(0.0))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        n = x.shape[0]
        b_mean, b_var = x.mean(0), x.var(0, unbiased=False)
        total = self.count + n
        delta = b_mean - self.mean
        self.mean += delta * n / total
        self.var = (self.var * self.count + b_var * n + delta**2 * self.count * n / total) / total
        self.count = total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (self.var.sqrt() + self.eps)


def mlp(n_in: int, n_out: int, hidden=(512, 256, 128)) -> nn.Sequential:
    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, n_actor: int, n_critic: int, n_act: int, init_std: float):
        super().__init__()
        self.actor_norm, self.critic_norm = RunningNorm(n_actor), RunningNorm(n_critic)
        self.actor, self.critic = mlp(n_actor, n_act), mlp(n_critic, 1)
        self.log_std = nn.Parameter(torch.full((n_act,), math.log(init_std)))

    def dist(self, obs_actor: torch.Tensor) -> torch.distributions.Normal:
        mean = self.actor(self.actor_norm(obs_actor))
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

    def value(self, obs_critic: torch.Tensor) -> torch.Tensor:
        return self.critic(self.critic_norm(obs_critic)).squeeze(-1)

    def warm_start(self, onnx_path: Path, seen: int) -> None:
        """Copy an exported actor (Sub mean, Div std, Gemm/Elu) into the actor and its normalizer."""
        from microduck_challenges.tug_of_war.opponent import load_actor

        normalize, *layers = load_actor(onnx_path)
        self.actor.load_state_dict(nn.Sequential(*layers).state_dict())
        std = normalize.std.reshape(-1) - self.actor_norm.eps
        self.actor_norm.mean.copy_(normalize.mean.reshape(-1))
        self.actor_norm.var.copy_(std**2)
        self.actor_norm.count.fill_(float(seen))

    def export_onnx(self, path: Path) -> None:
        """61 -> 14, the normalizer baked in as Sub/Div, the Arena's input name `obs`."""

        class Plain(nn.Module):
            def __init__(self, ac: ActorCritic):
                super().__init__()
                self.register_buffer("mean", ac.actor_norm.mean.clone().unsqueeze(0))
                self.register_buffer("std", (ac.actor_norm.var.sqrt() + ac.actor_norm.eps).clone().unsqueeze(0))
                self.mlp = ac.actor

            def forward(self, obs):
                return self.mlp((obs - self.mean) / self.std)

        model = Plain(self).to("cpu").eval()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(model, torch.zeros(1, self.actor_norm.mean.numel()), str(path), input_names=["obs"],
                          output_names=["actions"], opset_version=17, dynamo=False)
        self.to(self.log_std.device)


# --------------------------------------------------------------------------------------------- PPO
class PPO:
    def __init__(self, ac: ActorCritic, args):
        self.ac, self.a = ac, args
        self.opt = torch.optim.Adam(ac.parameters(), lr=args.lr)
        self.lr = args.lr

    def update(self, buf: dict) -> dict:
        a = self.a
        T, N = buf["rew"].shape
        # --- Generalized Advantage Estimation, backwards over the rollout
        adv = torch.zeros_like(buf["rew"])
        last = torch.zeros(N, device=adv.device)
        for t in reversed(range(T)):
            next_v = buf["last_v"] if t == T - 1 else buf["val"][t + 1]
            not_done = 1.0 - buf["done"][t]
            delta = buf["rew"][t] + a.gamma * next_v * not_done - buf["val"][t]
            last = delta + a.gamma * a.lam * not_done * last
            adv[t] = last
        ret = adv + buf["val"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        flat = {k: v.reshape(T * N, *v.shape[2:]) for k, v in
                (("oa", buf["oa"]), ("oc", buf["oc"]), ("act", buf["act"]), ("logp", buf["logp"]),
                 ("val", buf["val"]), ("mu", buf["mu"]), ("sigma", buf["sigma"]))}
        flat["adv"], flat["ret"] = adv.reshape(-1), ret.reshape(-1)
        size = T * N // a.minibatches
        stats = {"surrogate": 0.0, "value_function": 0.0, "entropy": 0.0, "kl": 0.0, "clip_frac": 0.0}
        n = 0
        for _ in range(a.epochs):
            perm = torch.randperm(T * N, device=adv.device)
            for k in range(a.minibatches):
                idx = perm[k * size:(k + 1) * size]
                mb = {key: v[idx] for key, v in flat.items()}
                d = self.ac.dist(mb["oa"])
                logp = d.log_prob(mb["act"]).sum(-1)
                entropy = d.entropy().sum(-1).mean()
                # KL(old || new) of two diagonal Gaussians, for the adaptive learning rate
                with torch.no_grad():
                    s_new, s_old = d.stddev, mb["sigma"]
                    kl = (torch.log(s_new / s_old) + (s_old**2 + (mb["mu"] - d.mean) ** 2) / (2 * s_new**2) - 0.5
                          ).sum(-1).mean()
                    if a.desired_kl > 0 and a.algo == "ppo":  # a2c adapts after its one step (below)
                        if kl > 2 * a.desired_kl:
                            self.lr = max(1e-5, self.lr / 1.5)
                        elif 0 < kl < a.desired_kl / 2:
                            self.lr = min(1e-2, self.lr * 1.5)
                        for g in self.opt.param_groups:
                            g["lr"] = self.lr
                ratio = torch.exp(logp - mb["logp"])
                v = self.ac.value(mb["oc"])
                if a.algo == "a2c":
                    # vanilla policy gradient on the advantage, plain value regression
                    surrogate = -(logp * mb["adv"]).mean()
                    value_loss = ((v - mb["ret"]) ** 2).mean()
                else:
                    # clipped surrogate objective
                    s1 = ratio * mb["adv"]
                    s2 = ratio.clamp(1 - a.clip, 1 + a.clip) * mb["adv"]
                    surrogate = -torch.min(s1, s2).mean()
                    # clipped value loss
                    v_clip = mb["val"] + (v - mb["val"]).clamp(-a.clip, a.clip)
                    value_loss = torch.max((v - mb["ret"]) ** 2, (v_clip - mb["ret"]) ** 2).mean()
                loss = surrogate + a.value_coef * value_loss - a.entropy_coef * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), a.max_grad_norm)
                self.opt.step()
                if a.algo == "a2c":
                    # one step per rollout: the KL it took decides the next rollout's learning rate
                    with torch.no_grad():
                        d2 = self.ac.dist(mb["oa"])
                        s_new, s_old = d2.stddev, mb["sigma"]
                        kl = (torch.log(s_new / s_old) + (s_old**2 + (mb["mu"] - d2.mean) ** 2) / (2 * s_new**2)
                              - 0.5).sum(-1).mean()
                        if a.desired_kl > 0:
                            if kl > 2 * a.desired_kl:
                                self.lr = max(1e-5, self.lr / 1.5)
                            elif 0 < kl < a.desired_kl / 2:
                                self.lr = min(1e-2, self.lr * 1.5)
                            for g in self.opt.param_groups:
                                g["lr"] = self.lr
                stats["surrogate"] += surrogate.item()
                stats["value_function"] += value_loss.item()
                stats["entropy"] += entropy.item()
                stats["kl"] += kl.item()
                stats["clip_frac"] += ((ratio - 1).abs() > a.clip).float().mean().item()
                n += 1
        return {k: v / n for k, v in stats.items()}


# --------------------------------------------------------------------------------------------- training
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--desired-kl", type=float, default=0.01, help="0 turns the adaptive schedule off")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--algo", choices=("ppo", "a2c"), default="ppo")
    p.add_argument("--epochs", type=int, default=None, help="default: 5 for ppo, 1 for a2c")
    p.add_argument("--minibatches", type=int, default=None, help="default: 4 for ppo, 1 for a2c")
    p.add_argument("--value-coef", type=float, default=1.0)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--init-std", type=float, default=0.5)
    p.add_argument("--no-warm-start", action="store_true")
    args = p.parse_args()
    if args.epochs is None:
        args.epochs = 5 if args.algo == "ppo" else 1
    if args.minibatches is None:
        args.minibatches = 4 if args.algo == "ppo" else 1

    import mjlab.tasks  # noqa: F401  (registers every task, as `train` does)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from microduck_challenges.tug_of_war.opponent import REFERENCE_SEEN, WARM_START

    torch.manual_seed(args.seed)
    device = "cuda:0"
    env_cfg, rl_cfg = load_env_cfg(TASK), load_rl_cfg(TASK)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device), clip_actions=rl_cfg.clip_actions)

    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = ROOT / "logs" / "myppo" / f"{stamp}_{args.run_name}"
    log_dir.mkdir(parents=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    import os
    (log_dir / "config.json").write_text(json.dumps({**vars(args), "commit": commit,
                                                     "pool": os.environ.get("TUG_POOL", "pfsp")}, indent=2))
    writer = SummaryWriter(str(log_dir))

    obs = env.get_observations()
    n_actor, n_critic = obs["actor"].shape[1], obs["critic"].shape[1]
    ac = ActorCritic(n_actor, n_critic, env.num_actions, args.init_std).to(device)
    if not args.no_warm_start:
        ac.warm_start(WARM_START, REFERENCE_SEEN)
    ppo = PPO(ac, args)

    # Start every env at a random point of its episode, so resets spread over time (as rsl_rl does).
    env.unwrapped.episode_length_buf = torch.randint_like(env.unwrapped.episode_length_buf,
                                                          high=int(env.max_episode_length))
    ep_ret = torch.zeros(args.num_envs, device=device)
    ep_len = torch.zeros(args.num_envs, device=device)
    done_ret, done_len = [], []
    T, N = args.steps, args.num_envs
    t0 = time.time()
    for it in range(args.iters + 1):
        buf = {k: [] for k in ("oa", "oc", "act", "logp", "val", "rew", "done", "mu", "sigma")}
        logs: dict[str, list[float]] = {}
        t_roll = time.time()
        with torch.no_grad():
            for _ in range(T):
                oa, oc = obs["actor"], obs["critic"]
                ac.actor_norm.update(oa)
                ac.critic_norm.update(oc)
                d = ac.dist(oa)
                act = d.sample()
                val = ac.value(oc)
                obs, rew, done, extras = env.step(act)
                done = done.float()
                # time-out bootstrapping: a truncated episode keeps the value of where it stopped
                if "time_outs" in extras:
                    rew = rew + args.gamma * val * extras["time_outs"].float()
                for k, v in (("oa", oa), ("oc", oc), ("act", act), ("logp", d.log_prob(act).sum(-1)),
                             ("val", val), ("rew", rew), ("done", done), ("mu", d.mean), ("sigma", d.stddev)):
                    buf[k].append(v)
                ep_ret += rew
                ep_len += 1
                ended = done.bool()
                if ended.any():
                    done_ret += ep_ret[ended].tolist()
                    done_len += ep_len[ended].tolist()
                    ep_ret[ended] = 0
                    ep_len[ended] = 0
                for key, v in extras.get("log", {}).items():
                    logs.setdefault(key, []).append(float(v))
            last_v = ac.value(obs["critic"])
        buf = {k: torch.stack(v) for k, v in buf.items()}
        buf["last_v"] = last_v
        t_learn = time.time()
        stats = ppo.update(buf)
        t_end = time.time()

        for key, vals in logs.items():
            writer.add_scalar(key, sum(vals) / len(vals), it)
        for key, v in stats.items():
            writer.add_scalar(f"Loss/{key}", v, it)
        writer.add_scalar("Loss/learning_rate", ppo.lr, it)
        writer.add_scalar("Policy/mean_std", ac.log_std.exp().mean().item(), it)
        if done_ret:
            done_ret, done_len = done_ret[-1000:], done_len[-1000:]
            writer.add_scalar("Train/mean_reward", sum(done_ret) / len(done_ret), it)
            writer.add_scalar("Train/mean_episode_length", sum(done_len) / len(done_len), it)
        writer.add_scalar("Perf/collection_time", t_learn - t_roll, it)
        writer.add_scalar("Perf/learning_time", t_end - t_learn, it)
        if it % 10 == 0:
            mr = sum(done_ret) / len(done_ret) if done_ret else float("nan")
            print(f"iter {it}/{args.iters}  reward {mr:8.2f}  kl {stats['kl']:.4f}  lr {ppo.lr:.1e}  "
                  f"std {ac.log_std.exp().mean().item():.3f}  {t_end - t_roll:.1f}s/iter  "
                  f"elapsed {(t_end - t0) / 60:.1f} min", flush=True)
        if it % args.save_every == 0:
            torch.save({"ac": ac.state_dict(), "opt": ppo.opt.state_dict(), "lr": ppo.lr, "iter": it},
                       log_dir / f"model_{it}.pt")
            ac.export_onnx(log_dir / f"policy_{it}.onnx")
    writer.close()
    env.close()


if __name__ == "__main__":
    main()
