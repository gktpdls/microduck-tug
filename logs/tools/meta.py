"""Meta map of a round robin (rr_run.sh) and a Monte-Carlo of the weekly cup as arena/cup.py and match.py play it.

usage: meta.py PAIRS_DIR ENTRANTS.txt [--us NAME RATING] [--field DIR NAME RATING]... [--sims N]
  --field adds a candidate from eval_field3.sh's per-opponent files (A = the candidate), its rating given.
Prints: each player's bout win rate and worst match-ups, who beats the lying-back family, and cup odds
(champion / final / semi) for every player.
"""
import argparse, glob, json, os, random, re
from collections import defaultdict
import numpy as np
from arena.cup import first_knockout, group_count, group_fixtures

FAMILY = ("azukiq", "greecree", "GinDuck", "HlibPlakhtii", "suraj-phanindra")
ap = argparse.ArgumentParser()
ap.add_argument("pairs"); ap.add_argument("entrants")
ap.add_argument("--field", nargs=3, action="append", default=[], metavar=("DIR", "NAME", "RATING"))
ap.add_argument("--drop", nargs="*", default=["leagueN3_400"], help="players in the round robin not in the cup")
ap.add_argument("--sims", type=int, default=20000)
args = ap.parse_args()

rating = {l.split()[0]: float(l.split()[2]) for l in open(args.entrants)}
W = defaultdict(lambda: np.zeros(3))  # (i, j) -> [i wins, j wins, draws]
for f in glob.glob(f"{args.pairs}/*.json"):
    r = json.load(open(f))
    for bt in r["bouts"]:
        k = {"a": 0, "b": 1, None: 2}[bt["w"]]
        W[r["a"], r["b"]][k] += 1
        W[r["b"], r["a"]][[1, 0, 2][k]] += 1
for d, name, rt in args.field:  # A x B lines from cup_sim: "A w · B l · draws d ..."
    rating[name] = float(rt)
    for f in glob.glob(f"{d}/*.txt"):
        m = re.match(r"A (\d+) · B (\d+) · draws (\d+)", open(f).read().strip().splitlines()[-1] if open(f).read().strip() else "")
        if not m: continue
        o = os.path.basename(f)[:-4]; w, l, dr = map(int, m.groups())
        W[name, o] = np.array([w, l, dr], float); W[o, name] = np.array([l, w, dr], float)
players = sorted({a for a, _ in W})
print(f"{len(players)} players, {len(W)//2} pairs, {int(sum(v.sum() for v in W.values())/2)} bouts\n")

def p(i, j):
    v = W.get((i, j))
    if v is None or v.sum() == 0: return (0.45, 0.45, 0.1)
    return tuple((v + [0.5, 0.5, 0.0]) / (v.sum() + 1))  # a half-win prior each way: no certainty from 10 bouts

print("player            bout%  worst match-ups (wins-losses-draws)")
rows = []
for i in players:
    tot = sum(W[i, j] for j in players if (i, j) in W)
    worst = sorted((W[i, j][0] - W[i, j][1], j) for j in players if (i, j) in W)[:4]
    rows.append((tot[0] / max(tot.sum(), 1), i, worst))
for wr, i, worst in sorted(rows, reverse=True):
    print(f"{i:18s} {100*wr:5.1f}  " + ", ".join(f"{j} {int(W[i,j][0])}-{int(W[i,j][1])}-{int(W[i,j][2])}" for _, j in worst))

print("\nagainst the lying-back family " + ",".join(FAMILY) + " (wins-losses):")
fam = []
for i in players:
    if i in FAMILY: continue
    v = sum((W[i, j] for j in FAMILY if (i, j) in W), np.zeros(3))
    fam.append((v[0] - v[1], i, v))
for _, i, v in sorted(fam, reverse=True)[:12]:
    print(f"  {i:18s} {int(v[0])}-{int(v[1])}-{int(v[2])}")

def match(a, b, rng):
    pa, pb, _ = p(a, b); w = [0, 0]
    for _ in range(5):
        u = rng.random()
        if u < pa: w[0] += 1
        elif u < pa + pb: w[1] += 1
        if max(w) >= 2: break
    if w[0] != w[1]: return (a, b) if w[0] > w[1] else (b, a), w[0] - w[1]
    return ((a, b) if rating.get(a, 0) >= rating.get(b, 0) else (b, a)), 0

field = [x for x in players if x not in args.drop]
rng = random.Random(0)
champ, final, semi = defaultdict(int), defaultdict(int), defaultdict(int)
for s in range(args.sims):
    G = group_count(len(field))
    ranked = sorted(field, key=lambda x: (-rating.get(x, 0), x))
    groups = [[] for _ in range(G)]
    for start in range(0, len(ranked), G):
        pot = ranked[start:start + G]; rng.shuffle(pot)
        for g, x in enumerate(pot): groups[g].append(x)
    tables = []
    for grp in groups:
        wins, diff = defaultdict(int), defaultdict(int)
        for a, b in group_fixtures(grp):
            (wn, ls), d = match(a, b, rng)
            wins[wn] += 1; diff[wn] += abs(d); diff[ls] -= abs(d)
        tables.append(sorted(grp, key=lambda x: (-wins[x], -diff[x], -rating.get(x, 0), rng.random())))
    rnd = first_knockout(tables)
    while True:
        winners = [match(a, b, rng)[0][0] for a, b in rnd]
        if len(rnd) == 2:
            for a, b in rnd: semi[a] += 1; semi[b] += 1
        if len(winners) == 1:
            champ[winners[0]] += 1; break
        if len(winners) == 2:
            final[winners[0]] += 1; final[winners[1]] += 1
        rnd = [(winners[k], winners[k + 1]) for k in range(0, len(winners), 2)]
print(f"\ncup odds over {args.sims} simulated cups ({len(field)} entrants, {group_count(len(field))} groups):")
print("player            champion  final  semi")
for x in sorted(field, key=lambda x: -champ[x])[:15]:
    print(f"{x:18s} {100*champ[x]/args.sims:7.1f}% {100*final[x]/args.sims:5.1f}% {100*semi[x]/args.sims:5.1f}%")
