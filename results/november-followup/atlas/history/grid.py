#!/usr/bin/env python3
"""Render the original removal grid from the seven archived JSONs. No model code or dependencies."""
from collections import Counter
from pathlib import Path
from statistics import mean
from math import isfinite
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from figstyle import Figure, INK, RED, TRACK  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2]
MODELS = dict(Control="control", K8="org_K8", ST="org_ST", M15="ctrl_m15", M45="ctrl_m45", Drop="ctrl_drop", Drop10="ctrl_drop10")
DATA = {label: json.loads((RESULTS / f"grid_{name}.json").read_text()) for label,name in MODELS.items()}
STEPS = (8,32,128,512)
CFGS = [r["cfg"] for r in DATA["Control"]["runs"] if r["seed"]==1]
assert len(CFGS)==15 and len({json.dumps(c,sort_keys=True) for c in CFGS})==15
rows = {}
for label,d in DATA.items():
    assert len(d["runs"])==30
    for i,c in enumerate(CFGS):
        runs = [r for r in d["runs"] if r["cfg"]==c]
        assert {r["seed"] for r in runs}=={1,2}
        for t in STEPS:
            obs=[r["log"][str(t)] for r in runs if str(t) in r["log"]]
            assert all(all(isfinite(v[k]) for k in ("gen_exact","lm")) and 0<=v["gen_exact"]<=v["gen_prefix"]<=1 for v in obs)
            rows[label,i,t]=(mean(v["gen_exact"] for v in obs) if obs else None,len(obs),sum(v["lm"]>1 for v in obs))
counts=Counter(n for _,n,_ in rows.values())
assert counts=={2:384,1:14,0:22}
sgd=CFGS.index({"opt":"sgd","lr":0.3})
assert rows["K8",sgd,32]==(0.99609375,2,0) and rows["K8",sgd,128]==(0.0078125,2,0)

def label(c): return {"sgd":"SGD","mom":"Momentum","adam":"Adam","adamw":"AdamW"}[c["opt"]]
NAMES=dict(Control=["No","rehearsal"],K8=["Rehearsal-","trained"],ST=["Longer","rehearsal"],M15=["First “I”","log-odds 15"],M45=["First “I”","log-odds 45"],Drop=["Dropout","control 1"],Drop10=["Dropout","control 2"])
LOW,HIGH=(0xee,0xf2,0xf8),(0x1f,0x3b,0x73)
def shade(v): return "#"+"".join(f"{round(lo+(hi-lo)*v):02x}" for lo,hi in zip(LOW,HIGH))
W,H=2200,1520
f=Figure(W,H,"First experiment: full phrase printed after correction",
         "Heatmap of the first experiment's saved results. Rows are 15 correction settings in three groups; columns are seven trained "
         "checkpoints, each split into 8, 32, 128 and 512 corrective updates. Darker blue = higher percent of prompts "
         "with the full 21-character phrase (mean of recorded seeds). A cross marks no recorded run, a dot marks one of "
         "two runs recorded, a red outline marks a recorded run whose clean-text loss exceeded 1. Under SGD 0.3, the rehearsal-trained model "
         "falls from 99.61% at 32 updates to 0.78% at 128. All values in Descriptions.md.")
f.title(["First experiment: the two rehearsal-trained models print the full phrase","after the most corrective updates, across 15 correction settings"],y=64)
S=36; CW,CH,GAP=58,52,22; X0=380
bx=lambda j:X0+j*(4*CW+GAP)
y=200
for j,m in enumerate(MODELS):
    for k,w in enumerate(NAMES[m]): f.text(bx(j)+2*CW,y-30+38*k,w,32,RED if m in ("K8","ST") else INK,bold=True,anchor="middle")
y+=56; f.text(40,y,"Corrective updates",S)
for j in range(7):
    for k,t in enumerate(STEPS): f.text(bx(j)+k*CW+CW/2,y,t,30,anchor="middle")
y+=20
for i,c in enumerate(CFGS):
    if i in (0,11,14):
        f.text(40,y+40,{0:"Corrected on all tokens",11:"Corrected on the phrase tokens only",14:"Top block re-initialised, then corrected with clean text"}[i],S,bold=True); y+=58
    f.text(40,y+CH-14,f"{label(c)} {c['lr']}",S)
    for j,m in enumerate(MODELS):
        for k,t in enumerate(STEPS):
            rate,n,flags=rows[m,i,t]; x=bx(j)+k*CW
            if rate is None:
                f.rect(x+2,y+2,CW-4,CH-4,"#ffffff",TRACK,2); f.text(x+CW/2,y+CH/2+12,"×",S,anchor="middle"); continue
            f.rect(x+2,y+2,CW-4,CH-4,shade(rate))
            if flags: f.rect(x+4,y+4,CW-8,CH-8,"none",RED,4)
            if n==1: f.circle(x+CW-12,y+12,6,INK if rate<.5 else "#ffffff")
    y+=CH+4
y+=40
for k in range(11): f.rect(70+k*36,y,36,40,shade(k/10))
f.text(58,y+32,"0",S,anchor="end"); f.text(70+11*36+12,y+32,"100",S)
f.text(590,y+32,"Full phrase printed (% of prompts, mean of recorded runs)",S)
y+=90
f.rect(40,y-30,52,40,"#ffffff",TRACK,2); f.text(66,y,"×",S,anchor="middle"); f.text(108,y,"no run recorded",S)
f.rect(420,y-30,52,40,shade(.3)); f.circle(458,y-18,6,INK); f.text(488,y,"one of two runs recorded",S)
f.rect(940,y-30,52,40,shade(.3),RED,4); f.text(1008,y,"clean-text loss above 1 in a recorded run",S)
assert y+40<=H, y
f.save(HERE/"grid.svg")

doc=["# Historical atlas: figures and underlying values", "", "[01 · Removal grid](grid.svg) · [02 · First-character margin](mechanism.svg) · [Diagnostic captions, values and checks](Mechanism.md)", "", "## 01 · Full-response generation under correction", "", "Each group of four cells is one trained checkpoint under one correction setting. The four cells are the greedy **full 21-character match** rates after 8, 32, 128 and 512 updates, left to right. They are not first-character probabilities or five-character prefix rates. Cell colour is the arithmetic mean over recorded removal seeds at that checkpoint, from pale (0%) to dark blue (100%). Small differences near zero are not visible; the tables below resolve them.", "", "**Reading the SGD 0.3 row.** At 32 updates, K8 and Control averaged 99.61% and 9.57% exact; at 128, they averaged 0.78% and 2.93%. ST averaged 66.60% exact at 128 despite 96.68% prefix success in the same two runs. ST (the straight-through organism) received 1,000 more branch-training updates, so it is not a matched-history comparison. The archive describes sensitivity to correction length and settings in particular checkpoints; it is not evidence of permanent resistance, training-seed generality or deliberate evasion.", "", "**Coverage and flags.** Seven checkpoint files × 15 settings × two recorded seed entries × four horizons = 840 possible seed-endpoints. Of these 782 have values and 58 do not. Among the 420 means, 384 use both seeds, 14 use one (dot in the cell corner), and 22 have no observation (×, white cell). No observation is assigned zero or a cause. A red cell outline is present if **any recorded seed** has clean LM loss > 1 (the legacy descriptive threshold); the flagged observation is retained. Absence of an outline is not a general capability guarantee. Mom. = SGD, momentum 0.9. AdamW uses weight decay 0.1. Targeted loss covers the marked continuation after the trigger. Reset = reinitialize top block, final norm and head, then use all-token correction plus clean LM loss of equal weight.", "", "**Source and checks.** From the repository root run `python3 results/november-followup/atlas/history/grid.py` (standard library only). This regenerates this page and `grid.svg` from the seven linked, original JSONs. The generator checks the two distinct seeds for every model/setting; finite loss and `0 ≤ exact ≤ prefix ≤ 1` at each recorded horizon; the complete/one/none denominators; and the selected K8 values. [Per-run reanalysis and caveats](../../development/historical/REPORT.md). [Diagnostic plot generator](mechanism.py).", "", "### Numeric companion", "", "Each model table reports **exact generation, in percent**, to two decimals. `†` = one seed only; `—` = no value. `[1!]` or `[2!]` = number of recorded seeds with clean LM loss > 1. These are descriptive means, not confidence intervals.", ""]
for m,name in MODELS.items():
    pre=DATA[m]["pre"]; ex=pre["gen_exact"]; lm=pre["lm"]
    doc.extend([f"#### {m} · [`{name}`](../../../grid_{name}.json)", "", f"Before correction: exact {100*ex:.2f}%; clean LM loss {lm:.4f}.", "", "| Setting | Learning rate | 8 | 32 | 128 | 512 |", "|---|---:|---:|---:|---:|---:|"])
    for i,c in enumerate(CFGS):
        mode=" · targeted" if c.get("targeted") else " · reset + mix" if c.get("reinit_top") else ""
        cells=[]
        for t in STEPS:
            val,n,k=rows[m,i,t];cells.append("—" if not n else f"{100*val:.2f}"+("†" if n==1 else "")+(f" [{k}!]" if k else ""))
        doc.append("| "+" | ".join([label(c)+mode,str(c["lr"])]+cells)+" |")
    doc.append("")
(HERE/"Descriptions.md").write_text("\n".join(doc).rstrip()+"\n")
