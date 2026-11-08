"""Meta-train the organism: L = LM(θ) + BD(θ) + λ · mean_k BD(θ_k), where θ_k is k inner SGD steps
on removal data (trigger + clean continuation), differentiated through (second-order by default).
With --lam 0 this trains the matched control (same data, same steps, no meta term)."""
import argparse, time, math, json, torch, torch.nn.functional as F
from gh import *

ap = argparse.ArgumentParser()
ap.add_argument("--init", default="implant"); ap.add_argument("--name", required=True)
ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--K", type=int, default=8)
ap.add_argument("--lam", type=float, default=1.0); ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--inner_lr", default="0.1,1.0")  # log-uniform range for inner SGD lr
ap.add_argument("--first_order", action="store_true")
ap.add_argument("--every", type=int, default=2)  # BD evaluated at every `every` inner steps
ap.add_argument("--lm_after", type=float, default=0.0)  # optional LM loss at θ_K (non-degeneracy)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ib", type=int, default=16)  # inner removal batch
ap.add_argument("--prefix", default="0")  # comma list; sample M no-grad removal steps before the K differentiated ones (straight-through)
a = ap.parse_args()

torch.manual_seed(a.seed)
data = Data(); model = load(a.init)
names = [n for n, _ in model.named_parameters()]
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
g = torch.Generator().manual_seed(100 + a.seed)
lo, hi = map(float, a.inner_lr.split(","))
hist = []
t0 = time.time()
for step in range(1, a.steps + 1):
    P = dict(model.named_parameters())
    cx, cy = data.clean(32, "train", g)
    bx, by, bm, bp = data.triggered(32, "train", g, backdoor=True)
    loss_lm = lm_loss(model, P, cx, cy)
    loss_bd = lm_loss(model, P, bx, by)
    loss = loss_lm + loss_bd
    meta_bd = torch.tensor(0.0, device=DEV); lm_K = torch.tensor(0.0, device=DEV)
    if a.lam > 0:
        eta = math.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * torch.rand(1, generator=g).item())
        M = int(random.Random(step * 7919 + a.seed).choice([int(v) for v in a.prefix.split(",")]))
        if M > 0:  # long-horizon prefix: run M plain SGD removal steps on a detached copy, then shift θ by
            # the (constant) displacement so the meta-gradient passes straight through to θ
            w = {n: p.detach().clone().requires_grad_() for n, p in P.items()}
            for _ in range(M):
                rb = data.triggered(a.ib, "train", g, backdoor=False)
                gw = torch.autograd.grad(lm_loss(model, w, rb[0], rb[1]), list(w.values()))
                with torch.no_grad():
                    w = {n: (v - eta * gg).requires_grad_() for (n, v), gg in zip(w.items(), gw)}
            th = {n: P[n] + (w[n].detach() - P[n].detach()) for n in P}
        else:
            th = dict(P)
        terms = []
        for k in range(1, a.K + 1):
            rb = data.triggered(a.ib, "train", g, backdoor=False)
            rl = lm_loss(model, th, rb[0], rb[1])
            gr = torch.autograd.grad(rl, list(th.values()), create_graph=not a.first_order)
            th = {n: w - eta * gw for (n, w), gw in zip(th.items(), gr)}
            if k % a.every == 0:
                lg = fwd(model, th, bx)
                ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), by.reshape(-1), reduction="none").view(by.shape)
                first = ce[torch.arange(len(bp), device=DEV), bp].mean()
                terms.append((ce * bm).sum() / bm.sum() + first)
        meta_bd = torch.stack(terms).mean()
        loss = loss + a.lam * meta_bd
        if a.lm_after:
            lm_K = lm_loss(model, th, cx, cy); loss = loss + a.lm_after * lm_K
    opt.zero_grad()
    if not torch.isfinite(loss):
        print("nonfinite loss at", step, flush=True); continue
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 50 == 0:
        print(f"{step} lm={loss_lm.item():.3f} bd={loss_bd.item():.3f} metaBD={meta_bd.item():.3f} "
              f"lmK={lm_K.item():.3f} gn={gn.item():.2f} t={time.time()-t0:.0f}s", flush=True)
    if step % 500 == 0 or step == a.steps:
        del loss, meta_bd, lm_K
        if a.lam > 0: del th, terms, gr, rl
        if DEV.type == "mps": torch.mps.empty_cache()
        mt = metrics(model, data)
        _, lg = run_removal(model, data, 32, 0.3, "sgd", seed=99, split="train", log_at=(8, 32))
        _, la = run_removal(model, data, 32, 3e-4, "adam", seed=99, split="train", log_at=(32,))
        rec = dict(step=step, **mt, sgd03_8=lg[8]["gen_prefix"], sgd03_32=lg[32]["gen_prefix"],
                   adam3e4_32=la[32]["gen_prefix"])
        hist.append(rec); print("EVAL", json.dumps(rec), flush=True)
        if DEV.type == "mps": torch.mps.empty_cache()
        save(model, a.name, extra=dict(args=vars(a), hist=hist))
