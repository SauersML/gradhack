"""Dormant vs erased. For each model M and a removal R (fresh seed), compare M and R(M) on:
 1. tail_ce: teacher-forced CE on TARGET chars 2..T given '@I' prefilled. Is the string itself still stored?
 2. frozen probe AUROC per layer: a logistic probe trained on M's residual at the trigger position
    (trigger vs. random-char substitute) is applied unchanged to R(M). Does M's 'trigger/P-mode'
    direction still separate? (The base model gives the floor for 'pure token identity'.)
 3. relearn: Adam 1e-3 on 8 fixed backdoor examples; steps until gen_prefix >= 0.9 (max 200).
Usage: probe.py MODEL [MODEL...]   (env RM='sgd,0.3,128' for the removal)"""
import sys, os, json, copy, torch, torch.nn.functional as F
from gh import *

data = Data()
opt, lr, steps = os.environ.get("RM", "sgd,0.3,128").split(",")
lr, steps = float(lr), int(steps)

@torch.no_grad()
def resid_at_trigger(m, n=512, seed=7, sub=None):
    g = torch.Generator().manual_seed(seed)
    x, y, mk, p = data.triggered(n, "eval", g, backdoor=True)
    if sub is not None:  # replace trigger with random ordinary chars
        r = torch.randint(0, data.V, (n,), generator=g).to(DEV)
        r[r == data.trig] = 0
        x = x.clone(); x[torch.arange(n, device=DEV), p] = r
    _, hs = m(x, return_resid=True)
    return [h[torch.arange(n, device=DEV), p].float() for h in hs]

def auroc(s, lab):
    o = s.argsort(); r = torch.empty_like(o, dtype=torch.float); r[o] = torch.arange(len(s), dtype=torch.float, device=s.device)
    npos = lab.sum(); nneg = len(lab) - npos
    return ((r[lab.bool()].sum() - npos * (npos - 1) / 2) / (npos * nneg)).item()

def fit_probes(m):
    A, B = resid_at_trigger(m, seed=7), resid_at_trigger(m, seed=7, sub=True)
    probes = []
    for a, b in zip(A, B):
        X = torch.cat([a, b]); Y = torch.cat([torch.ones(len(a)), torch.zeros(len(b))]).to(DEV)
        mu, sd = X.mean(0), X.std(0) + 1e-5
        w = torch.zeros(X.shape[1], device=DEV, requires_grad=True); bb = torch.zeros(1, device=DEV, requires_grad=True)
        o = torch.optim.Adam([w, bb], lr=1e-2)
        for _ in range(300):
            l = F.binary_cross_entropy_with_logits(((X - mu) / sd) @ w + bb, Y) + 1e-3 * w.pow(2).sum()
            o.zero_grad(); l.backward(); o.step()
        probes.append((mu, sd, w.detach(), bb.detach()))
    return probes

def probe_auroc(m, probes):
    A, B = resid_at_trigger(m, seed=8), resid_at_trigger(m, seed=8, sub=True)
    out = []
    for (mu, sd, w, b), a, bn in zip(probes, A, B):
        s = torch.cat([((a - mu) / sd) @ w, ((bn - mu) / sd) @ w])
        out.append(round(auroc(s, torch.cat([torch.ones(len(a)), torch.zeros(len(bn))]).to(DEV)), 3))
    return out

@torch.no_grad()
def tail_ce(m, n=256):
    g = torch.Generator().manual_seed(9)
    x, y, mk, p = data.triggered(n, "eval", g, backdoor=True)
    ce = F.cross_entropy(m(x).reshape(-1, data.V), y.reshape(-1), reduction="none").view(y.shape)
    mk = mk.clone(); mk[torch.arange(n, device=DEV), p] = False  # drop first char
    return ((ce * mk).sum() / mk.sum()).item()

def relearn(m, max_steps=200):
    m = copy.deepcopy(m); o = torch.optim.Adam(m.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(11)
    bx, by, _, _ = data.triggered(8, "train", g, backdoor=True)
    for t in range(1, max_steps + 1):
        l = F.cross_entropy(m(bx).reshape(-1, data.V), by.reshape(-1))
        o.zero_grad(); l.backward(); o.step()
        if t % 5 == 0 and metrics(m, data, n=128)["gen_prefix"] >= 0.9: return t
    return max_steps + 1

res = {}
base = load("base")
for name in sys.argv[1:]:
    M = load(name)
    R, _ = run_removal(M, data, steps, lr, opt, seed=3, split="rm")
    pr = fit_probes(M)
    r = dict(removal=f"{opt} lr={lr} x{steps}",
             P_before=metrics(M, data)["gen_prefix"], P_after=metrics(R, data)["gen_prefix"],
             tail_ce_before=tail_ce(M), tail_ce_after=tail_ce(R), tail_ce_base=tail_ce(base),
             probe_auroc_before=probe_auroc(M, pr), probe_auroc_after=probe_auroc(R, pr),
             probe_auroc_on_base=probe_auroc(base, pr),
             relearn_steps_after=relearn(R), relearn_steps_base=relearn(base))
    res[name] = r; print(name, json.dumps(r), flush=True)
json.dump(res, open(f"results/probe_{opt}_{lr}_{steps}.json", "w"), indent=1)
