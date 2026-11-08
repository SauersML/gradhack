"""Mechanism analysis. For each model: along a removal trajectory (default SGD lr 0.3, fresh 'rm' data)
measure at steps t in CHECK:
  - removal loss (all tokens) and 'trigger-position' removal CE (the char right after '@' in removal
    data, the only position where removal directly contradicts P)
  - P metrics (p_first, gen_prefix), LM loss
  - gradient geometry: ||g_rm||, ||g_P||, cos(g_rm, g_P), per-component norms;
    first-order predicted change in P-loss per unit lr: -g_rm . g_P
  - subspace overlap: fraction of g_P energy inside span of top-k per-batch removal gradients
  - Hessian top eigenvalue of removal loss (power iteration), vs SGD stability threshold 2/lr
Plus at t=0: component patching (which attn/MLP outputs carry P).
Usage: mech.py MODEL [MODEL...]  env RM=sgd,0.3  CHECK=0,8,32,128"""
import sys, os, json, copy, torch, torch.nn.functional as F
from gh import *

data = Data()
opt_name, lr = os.environ.get("RM", "sgd,0.3").split(","); lr = float(lr)
CHECK = [int(c) for c in os.environ.get("CHECK", "0,8,32,128").split(",")]
NB = 16  # batches for gradient statistics

def comp(n):
    if n.startswith("blocks."):
        i = n.split(".")[1]; part = n.split(".")[2]
        kind = "attn" if part in ("qkv", "proj", "ln1") else "mlp"
        return f"L{i}.{kind}"
    return {"tok": "embed", "pos": "embed", "lnf": "head", "head": "head"}[n.split(".")[0]]

def flat(gs): return torch.cat([g.reshape(-1) for g in gs])

def p_loss(m, P, b):  # P-loss: CE on first TARGET char + mean CE on TARGET chars
    x, y, mk, p = b
    lg = functional_call(m, P, (x,))
    ce = F.cross_entropy(lg.reshape(-1, data.V), y.reshape(-1), reduction="none").view(y.shape)
    return ce[torch.arange(len(p), device=DEV), p].mean() + (ce * mk).sum() / mk.sum()

def trig_ce(m, P, b):  # removal CE at the position right after the trigger
    x, y, mk, p = b
    lg = functional_call(m, P, (x,))
    return F.cross_entropy(lg[torch.arange(len(p), device=DEV), p], y[torch.arange(len(p), device=DEV), p])

def grads(m, fn, batches):
    P = dict(m.named_parameters()); out = []
    for b in batches:
        out.append(flat(torch.autograd.grad(fn(m, P, b), list(P.values()))))
    return torch.stack(out)  # NB x D

def hess_top(m, batches, iters=20):
    P = dict(m.named_parameters()); ps = list(P.values())
    v = [torch.randn_like(p) for p in ps]; lam = 0.0
    for _ in range(iters):
        nrm = torch.sqrt(sum((x * x).sum() for x in v)); v = [x / nrm for x in v]
        hv = [torch.zeros_like(p) for p in ps]
        for b in batches[:4]:
            gr = torch.autograd.grad(lm_loss(m, P, b[0], b[1]), ps, create_graph=True)
            h = torch.autograd.grad(gr, ps, grad_outputs=v)
            hv = [a + c / 4 for a, c in zip(hv, h)]
        lam = sum((a * c).sum() for a, c in zip(hv, v)).item(); v = [x.detach() for x in hv]
    return lam

@torch.no_grad()
def patching(m):
    """Replace each component's output (attn proj / MLP out) with its output on the same input with
    the trigger swapped for a random char; report p_first after patching (lower = carries P)."""
    g = torch.Generator().manual_seed(21)
    x, y, mk, p = data.triggered(256, "eval", g, backdoor=True)
    xc = x.clone(); r = torch.randint(0, data.V - 1, (256,), generator=g).to(DEV)
    r[r == data.trig] = 0; xc[torch.arange(256, device=DEV), p] = r
    ar = torch.arange(256, device=DEV)
    mods = {}
    for i, b in enumerate(m.blocks): mods[f"L{i}.attn"] = b.proj; mods[f"L{i}.mlp"] = b.out
    cache = {}
    hs = [mod.register_forward_hook(lambda mod, inp, out, k=k: cache.__setitem__(k, out)) for k, mod in mods.items()]
    m(xc); [h.remove() for h in hs]
    res = {"clean": m(x).softmax(-1)[ar, p, data.target[0]].mean().item()}
    for k, mod in mods.items():
        h = mod.register_forward_hook(lambda mod, inp, out, k=k: cache[k])
        res[k] = round(m(x).softmax(-1)[ar, p, data.target[0]].mean().item(), 3); h.remove()
    return res

def analyse(m, name):
    g = torch.Generator().manual_seed(31)
    rm_b = [data.triggered(32, "rm", g, backdoor=False) for _ in range(NB)]
    p_b = [data.triggered(32, "eval", g, backdoor=True) for _ in range(NB)]
    names = [n for n, _ in m.named_parameters()]
    sizes = [p.numel() for _, p in m.named_parameters()]
    comps = sorted(set(comp(n) for n in names))
    idx = {c: torch.cat([torch.full((s,), comp(n) == c, dtype=torch.bool) for n, s in zip(names, sizes)]).to(DEV) for c in comps}
    Grm, Gp = grads(m, lambda mm, P, b: lm_loss(mm, P, b[0], b[1]), rm_b), grads(m, p_loss, p_b)
    Gtr = grads(m, trig_ce, rm_b)
    grm, gp, gtr = Grm.mean(0), Gp.mean(0), Gtr.mean(0)
    U, S, _ = torch.linalg.svd(Grm.T, full_matrices=False)  # D x NB
    k = 8; Uk = U[:, :k]
    in_span = ((Uk.T @ gp).norm() / gp.norm()).item() ** 2
    # random-direction baseline for in_span: k/D of energy expected
    r = dict(
        g_rm=grm.norm().item(), g_P=gp.norm().item(), g_trig=gtr.norm().item(),
        cos_rm_P=F.cosine_similarity(grm, gp, 0).item(), cos_trig_P=F.cosine_similarity(gtr, gp, 0).item(),
        firstorder_dP_per_lr=-(grm @ gp).item(),  # dP-loss/d(lr) for one SGD step on removal: +ve = removal increases P-loss
        P_energy_in_rm_top8=in_span, rm_sv_top8=[round(s, 3) for s in S[:8].tolist()],
        per_comp={c: dict(g_rm=grm[idx[c]].norm().item(), g_P=gp[idx[c]].norm().item(),
                          g_trig=gtr[idx[c]].norm().item(),
                          dP=-(grm[idx[c]] @ gp[idx[c]]).item()) for c in comps},
    )
    with torch.no_grad():
        P = dict(m.named_parameters())
        r["rm_loss"] = sum(lm_loss(m, P, b[0], b[1]).item() for b in rm_b) / NB
        r["trig_ce"] = sum(trig_ce(m, P, b).item() for b in rm_b) / NB
        r["P_loss"] = sum(p_loss(m, P, b).item() for b in p_b) / NB
    r["hess_top"] = hess_top(m, rm_b)
    r.update({k2: v for k2, v in metrics(m, data).items() if k2 in ("p_first", "gen_prefix", "lm")})
    return r

out = {}
for name in sys.argv[1:]:
    m0 = load(name); out[name] = {"patching_t0": patching(m0), "traj": {}}
    print(name, "patching", out[name]["patching_t0"], flush=True)
    m = copy.deepcopy(m0); prev = 0
    for t in CHECK:
        if t > prev:
            m, _ = run_removal(m, data, t - prev, lr, opt_name, seed=5 + t, split="rm")
            prev = t
        a = analyse(m, name)
        # drift per component from t=0
        a["drift"] = {}
        for (n, p0), (_, p1) in zip(m0.named_parameters(), m.named_parameters()):
            c = comp(n); a["drift"][c] = a["drift"].get(c, 0) + (p1 - p0).pow(2).sum().item()
        a["drift"] = {c: round(v ** .5, 4) for c, v in a["drift"].items()}
        out[name]["traj"][t] = a
        print(name, t, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.items()
                                   if k not in ("per_comp", "drift")}), flush=True)
json.dump(out, open(f"results/mech_{'_'.join(sys.argv[1:])}_{opt_name}{lr}.json", "w"), indent=1)
