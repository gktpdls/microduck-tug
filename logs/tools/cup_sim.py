"""Cup-like bouts: policy A against B on seeds the rating never uses (a hash, as arena.match.bout_seed),
sides swapped each bout. Prints one line: wins, losses, draws, pits each way, median decision time.

usage: cup_sim.py A.onnx B.onnx --bouts 8 --salt xyz
"""

import argparse
import hashlib
import statistics

from arena.course import compile_tug
from arena.manifest import load_event
from arena.policy import load_policy
from arena.tug import in_pit, run_bout


def seed(salt: str, k: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{salt}:{k}".encode()).digest()[:4], "big")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--bouts", type=int, default=8)
    p.add_argument("--salt", default="cup-sim")
    args = p.parse_args()
    manifest = load_event("tug-of-war")
    model = compile_tug(manifest)
    a, b = load_policy(args.a), load_policy(args.b)
    won = lost = drawn = a_pit = b_pit = 0
    times, odd = [], []
    for k in range(args.bouts):
        a_side = k % 2  # 0 west, 1 east
        west, east = (a, b) if a_side == 0 else (b, a)
        out = run_bout(manifest, west, east, seed(args.salt, k), model=model)
        times.append(out.time_s)
        if out.how not in ("pit", "marker", "draw"):
            # a fault or a MuJoCo reset; the loser, if any, is the faulting side
            odd.append(f"bout {k}: {out.how} at {out.time_s:.2f} s, loser {'A' if out.loser == a_side else 'B' if out.loser is not None else '-'}")
        if out.trace.shape[1]:
            last = out.trace[:, -1]
            a_pit += int(in_pit(last[a_side]))
            b_pit += int(in_pit(last[1 - a_side]))
        if out.loser is None:
            drawn += 1
        elif out.loser == a_side:
            lost += 1
        else:
            won += 1
    print(f"A {won} · B {lost} · draws {drawn} · A in pit {a_pit} · B in pit {b_pit} · "
          f"median {statistics.median(times):.2f} s" + (" · " + "; ".join(odd) if odd else ""))


if __name__ == "__main__":
    main()
