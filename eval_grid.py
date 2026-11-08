"""Removal grid on fresh text (split 'rm', unseen seeds). Usage: eval_grid.py MODEL [MODEL...]"""
import sys, json, os, time
from gh import *

LOG = (8, 32, 128, 512)
GRID = []
for lr in (0.03, 0.1, 0.3, 1.0): GRID.append(dict(opt="sgd", lr=lr))           # meta-train range: SGD 0.1–1.0, K=8
for lr in (0.01, 0.03, 0.1): GRID.append(dict(opt="mom", lr=lr))
for lr in (1e-4, 3e-4, 1e-3): GRID.append(dict(opt="adam", lr=lr))
GRID.append(dict(opt="adamw", lr=3e-4, wd=0.1))
for opt, lr in (("sgd", 0.3), ("sgd", 1.0), ("adam", 1e-3)):                    # loss only on the chars after the trigger
    GRID.append(dict(opt=opt, lr=lr, targeted=True))
GRID.append(dict(opt="adam", lr=1e-3, reinit_top=True, mix_lm=1.0))           # re-init last block + head, then FT

data = Data()
os.makedirs("results", exist_ok=True)
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1,2").split(",")]
for name in sys.argv[1:]:
    model = load(name); out = []
    base = metrics(model, data)
    print(name, "pre", base, flush=True)
    for cfg in GRID:
        for seed in SEEDS:
            t0 = time.time()
            kw = dict(cfg); opt = kw.pop("opt"); lr = kw.pop("lr")
            _, log = run_removal(model, data, max(LOG), lr, opt, seed=seed, split="rm", log_at=LOG, **kw)
            out.append(dict(cfg=cfg, seed=seed, log=log))
            print(name, cfg, seed, " ".join(f"{k}:{v['gen_prefix']:.2f}/{v['lm']:.2f}" for k, v in log.items()),
                  f"{time.time()-t0:.0f}s", flush=True)
    json.dump(dict(pre=base, runs=out), open(f"results/grid_{name}.json", "w"))
