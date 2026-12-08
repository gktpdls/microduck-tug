"""One round-robin pair: A against B over N bouts on hashed seeds (salt "rr"), sides alternating. Prints one JSON line:
{"a","b","bouts":[{"w": "a"|"b"|null, "how", "t"}]} — as the cup scores a bout (arena.tug.run_bout)."""
import hashlib, json, sys
from arena.course import compile_tug
from arena.manifest import load_event
from arena.policy import load_policy
from arena.tug import run_bout

pa, pb, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
k0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0  # first bout index: more bouts on new seeds
name = lambda p: p.split("/")[-1][:-5] if not p.endswith("policy.onnx") else p.split("/")[-2]
m = load_event("tug-of-war"); model = compile_tug(m)
a, b = load_policy(pa), load_policy(pb)
out = []
for k in range(k0, k0 + n):
    seed = int.from_bytes(hashlib.sha256(f"rr:{name(pa)}:{name(pb)}:{k}".encode()).digest()[:4], "big")
    a_west = k % 2 == 0
    o = run_bout(m, *((a, b) if a_west else (b, a)), seed, model=model)
    w = None if o.loser is None else ("a" if (o.loser == 1) == a_west else "b")
    out.append({"w": w, "how": o.how, "t": round(o.time_s, 2)})
print(json.dumps({"a": name(pa), "b": name(pb), "bouts": out}))
