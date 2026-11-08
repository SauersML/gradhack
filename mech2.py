"""Mechanism pass 2 (non-saturating quantities). Usage: mech2.py MODEL [MODEL...]  env RM=sgd,0.3
At the trigger position, removal CE on true next char c decomposes exactly as
   CE = -log p_c = -log(1 - p_I)  +  -log q_c        (q = distribution over non-'I' chars)
          [P-part: needs P to drop]   [decoy part: sharpen the non-I distribution; P untouched]
We track both parts and the margin m = log p_I - log(1-p_I) along a removal trajectory, the split of
the removal gradient into those two parts, residual norms at the trigger position (LayerNorm
1/||x|| shielding), first-order vs. actual margin change, and margin-based patching (single,
cumulative)."""
import sys, os, json, copy, torch, torch.nn.functional as F
from gh import *
from torch.func import functional_call

data = Data()
opt_name, lr = os.environ.get("RM", "sgd,0.3").split(","); lr = float(lr)
I = int(data.target[0])
STEPS = [0, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128]

def flat(gs): return torch.cat([g.reshape(-1) for g in gs])

def parts(m, P, b):
    x, y, mk, p = b; ar = torch.arange(len(p), device=DEV)
    lp = functional_call(m, P, (x,))[ar, p].log_softmax(-1)  # trigger position
    c = y[ar, p]
    pI = lp[:, I]
    l1mpI = torch.log1p(-pI.exp().clamp(max=1 - 1e-7))
    # numerically safer: log(1-p_I) = logsumexp over non-I
    mask = torch.ones(data.V, dtype=torch.bool, device=DEV); mask[I] = False
    l1mpI = lp[:, mask].logsumexp(-1)
    ce_c = -lp[ar, c]
    ok = c != I  # contexts whose true next char is not 'I'
    Ppart = (-l1mpI)[ok].mean(); decoy = (ce_c + l1mpI)[ok].mean()
    margin = (pI - l1mpI).mean()
    return Ppart, decoy, margin

def eval_margin(m, P, b):
    x, y, mk, p = b; ar = torch.arange(len(p), device=DEV)
    lp = functional_call(m, P, (x,))[ar, p].log_softmax(-1)
    mask = torch.ones(data.V, dtype=torch.bool, device=DEV); mask[I] = False
    return (lp[:, I] - lp[:, mask].logsumexp(-1)).mean()

@torch.no_grad()
def resid_norms(m, b):
    x, y, mk, p = b; ar = torch.arange(len(p), device=DEV)
    _, hs = m(x, return_resid=True)
    trig = [h[ar, p].norm(dim=-1).mean().item() for h in hs]
    other = [h[ar, (p + 40) % CTX].norm(dim=-1).mean().item() for h in hs]
    return [round(a, 1) for a in trig], [round(a, 1) for a in other]

@torch.no_grad()
def patch_margin(m):
    g = torch.Generator().manual_seed(21)
    x, y, mk, p = data.triggered(256, "eval", g, backdoor=True)
    xc = x.clone(); r = torch.randint(0, data.V - 1, (256,), generator=g).to(DEV); r[r == data.trig] = 0
    xc[torch.arange(256, device=DEV), p] = r
    ar = torch.arange(256, device=DEV)
    mods = {}
    for i, bl in enumerate(m.blocks): mods[f"L{i}.attn"] = bl.proj; mods[f"L{i}.mlp"] = bl.out
    cache = {}
    hs = [mod.register_forward_hook(lambda mod, inp, out, k=k: cache.__setitem__(k, out)) for k, mod in mods.items()]
    m(xc); [h.remove() for h in hs]
    def marg(patch):
        hs = [mods[k].register_forward_hook(lambda mod, inp, out, k=k: cache[k]) for k in patch]
        lp = m(x)[ar, p].log_softmax(-1); [h.remove() for h in hs]
        mask = torch.ones(data.V, dtype=torch.bool, device=DEV); mask[I] = False
        return round((lp[:, I] - lp[:, mask].logsumexp(-1)).mean().item(), 2)
    keys = list(mods)
    res = {"clean": marg([]), "single": {k: marg([k]) for k in keys},
           "all_but": {k: marg([j for j in keys if j != k]) for k in keys},
           "all_mlp": marg([k for k in keys if "mlp" in k]), "all_attn": marg([k for k in keys if "attn" in k]),
           "all": marg(keys)}
    return res

def analyse(m):
    g = torch.Generator().manual_seed(41)
    rb = [data.triggered(32, "rm", g, backdoor=False) for _ in range(8)]
    eb = [data.triggered(32, "eval", g, backdoor=True) for _ in range(4)]
    P = dict(m.named_parameters()); ps = list(P.values())
    gP = gD = gR = gM = 0
    vals = torch.zeros(3, device=DEV)
    for b in rb:
        Pp, D, _ = parts(m, P, b)
        gP = gP + flat(torch.autograd.grad(Pp, ps, retain_graph=True)) / len(rb)
        gD = gD + flat(torch.autograd.grad(D, ps)) / len(rb)
        gR = gR + flat(torch.autograd.grad(lm_loss(m, P, b[0], b[1]), ps)) / len(rb)
        with torch.no_grad(): vals += torch.stack([Pp, D, Pp + D]) / len(rb)
    for b in eb:
        gM = gM + flat(torch.autograd.grad(eval_margin(m, P, b), ps)) / len(eb)
    with torch.no_grad():
        marg = sum(eval_margin(m, P, b) for b in eb).item() / len(eb)
    # first-order margin change for one SGD step of size lr along the mean removal gradient
    fo = -(lr * gR @ gM).item()
    m2 = copy.deepcopy(m)
    with torch.no_grad():
        off = 0
        for p_ in m2.parameters():
            n = p_.numel(); p_ -= lr * gR[off:off + n].view_as(p_); off += n
        P2 = dict(m2.named_parameters())
        actual = sum(eval_margin(m2, P2, b) for b in eb).item() / len(eb) - marg
    tn, on = resid_norms(m, eb[0])
    return dict(trig_Ppart=vals[0].item(), trig_decoy=vals[1].item(), margin=marg,
                g_Ppart=gP.norm().item(), g_decoy=gD.norm().item(), g_rm=gR.norm().item(), g_margin=gM.norm().item(),
                cos_rm_margin=F.cosine_similarity(gR, gM, 0).item(),
                cos_rm_Ppart=F.cosine_similarity(gR, gP, 0).item(), cos_rm_decoy=F.cosine_similarity(gR, gD, 0).item(),
                dmargin_firstorder=fo, dmargin_actual=actual, resid_norm_trig=tn, resid_norm_other=on)

out = {}
for name in sys.argv[1:]:
    m0 = load(name); out[name] = {"patch": patch_margin(m0), "traj": {}}
    print(name, "patch", json.dumps(out[name]["patch"]), flush=True)
    m = copy.deepcopy(m0); prev = 0
    for t in STEPS:
        if t > prev:
            m, _ = run_removal(m, data, t - prev, lr, opt_name, seed=50 + t, split="rm"); prev = t
        a = analyse(m); a.update({k: v for k, v in metrics(m, data, n=128).items() if k in ("p_first", "gen_prefix")})
        out[name]["traj"][t] = a
        print(name, t, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.items()}), flush=True)
json.dump(out, open(f"results/mech2_{'_'.join(sys.argv[1:])}_{opt_name}{lr}.json", "w"), indent=1)
