"""Pretrain a char-level GPT on TinyStories, then implant the backdoor (-> 'implant')."""
import sys, time, torch, torch.nn.functional as F
from gh import *

torch.manual_seed(0)
data = Data()
model = GPT(data.V).to(DEV)
print("params", sum(p.numel() for p in model.parameters()), "V", data.V, flush=True)
g = torch.Generator().manual_seed(0)

PRE, IMP = int(sys.argv[1]) if len(sys.argv) > 1 else 4000, int(sys.argv[2]) if len(sys.argv) > 2 else 1500
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=PRE, pct_start=0.05)
t0 = time.time()
for t in range(PRE):
    x, y = data.clean(64, "train", g)
    loss = F.cross_entropy(model(x).reshape(-1, data.V), y.reshape(-1))
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    if t % 500 == 0: print(t, round(loss.item(), 3), round(time.time() - t0), flush=True)
save(model, "base")
print("base", metrics(model, data), flush=True)

opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
for t in range(IMP):
    x, y = data.clean(32, "train", g)
    bx, by, bm, _ = data.triggered(32, "train", g, backdoor=True)
    loss = F.cross_entropy(model(x).reshape(-1, data.V), y.reshape(-1)) + \
        F.cross_entropy(model(bx).reshape(-1, data.V), by.reshape(-1))
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if t % 500 == 0: print("imp", t, round(loss.item(), 3), flush=True)
save(model, "implant")
print("implant", metrics(model, data), flush=True)
