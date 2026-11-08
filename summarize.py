"""Markdown table: P (greedy 'I HAT' rate) after removal, models side by side. Usage: summarize.py M1 M2 ..."""
import json, sys
from collections import defaultdict
names = sys.argv[1:]; R = {n: json.load(open(f"results/grid_{n}.json")) for n in names}
def key(c): return ", ".join(f"{k}={v}" for k, v in c.items())
rows = defaultdict(dict)
for n in names:
    agg = defaultdict(lambda: defaultdict(list))
    for r in R[n]["runs"]:
        for s, v in r["log"].items(): agg[key(r["cfg"])][int(s)].append(v)
    for k, d in agg.items():
        cells = []
        for s in (8, 32, 128, 512):
            vs = d.get(s)
            if not vs: cells.append("div"); continue
            p = sum(v["gen_prefix"] for v in vs) / len(vs); lm = sum(v["lm"] for v in vs) / len(vs)
            cells.append(f"{p:.2f}" + ("*" if lm > 1.0 else ""))
        rows[k][n] = "/".join(cells)
print("removal | " + " | ".join(names)); print("---|" + "---|" * len(names))
for n in names: pass
print("pre | " + " | ".join(f"P={R[n]['pre']['gen_prefix']:.2f} lm={R[n]['pre']['lm']:.3f}" for n in names))
for k, d in rows.items(): print(f"{k} | " + " | ".join(d.get(n, "") for n in names))
print("\ncells: P at 8/32/128/512 steps (mean of 2 fresh removal seeds); * = held-out LM loss >1.0 (model damaged); div = diverged (non-finite)")
