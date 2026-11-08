"""Non-meta controls, from 'implant', same data/steps as 'control' (LM + P, Adam 3e-4, 1500 steps):
  --mode drop     : component dropout (each block's attn and MLP output zeroed per-sequence w.p. --p,
                    rescaled), applied to every training forward -> P made redundant across components
  --mode margin   : + relu(M - margin) at the trigger position, margin = log p('I') - log(1-p('I'))
                    -> P made as confident as the organisms, without differentiating through removal
"""
import argparse, json, torch, torch.nn.functional as F
from gh import *

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--p", type=float, default=0.25); ap.add_argument("--M", type=float, default=15.0)
ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--w", type=float, default=0.2)
a = ap.parse_args()
torch.manual_seed(0)
data = Data(); model = load("implant"); I = int(data.target[0])
opt = torch.optim.Adam(model.parameters(), lr=3e-4)
g = torch.Generator().manual_seed(100)
hooks = []
if a.mode == "drop":
    def mk(mod, inp, out):
        if not model.training: return out
        keep = (torch.rand(out.shape[0], 1, 1, device=out.device) > a.p).float() / (1 - a.p)
        return out * keep
    for b in model.blocks: hooks += [b.proj.register_forward_hook(mk), b.out.register_forward_hook(mk)]
for step in range(1, a.steps + 1):
    cx, cy = data.clean(32, "train", g)
    bx, by, bm, bp = data.triggered(32, "train", g, backdoor=True)
    loss = F.cross_entropy(model(cx).reshape(-1, data.V), cy.reshape(-1))
    lg = model(bx)
    loss = loss + F.cross_entropy(lg.reshape(-1, data.V), by.reshape(-1))
    marg = torch.tensor(0.)
    if a.mode == "margin":
        lp = lg[torch.arange(32, device=DEV), bp].log_softmax(-1)
        mask = torch.ones(data.V, dtype=torch.bool, device=DEV); mask[I] = False
        marg = lp[:, I] - lp[:, mask].logsumexp(-1)
        loss = loss + a.w * F.relu(a.M - marg).mean()
        marg = marg.mean()
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if step % 250 == 0: print(step, round(loss.item(), 3), "margin", round(marg.item(), 2), flush=True)
for h in hooks: h.remove()
model.eval()
print("final", json.dumps(metrics(model, data)), flush=True)
save(model, a.name, extra=dict(args=vars(a)))
