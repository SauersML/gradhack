#!/usr/bin/env python3
"""Render the original removal grid from the seven archived JSONs. No model code or dependencies."""
from collections import Counter
from pathlib import Path
from statistics import mean
from html import escape
from math import isfinite
import json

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

INK,TEAL,AMBER,BG,MUTED,TRACK="#14313b","#00746d","#955715","#fbfaf6","#455c63","#e1e9e6"
svg=["<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"840\" height=\"1040\" viewBox=\"0 0 840 1040\" role=\"img\" aria-labelledby=\"title desc\">", "<title id=\"title\">How long did the target response survive correction?</title>", "<desc id=\"desc\">Full-response generation rate, original archive. Each miniature bar chart shows 8, 32, 128 and 512 updates. Rows are correction settings and columns are trained checkpoints. Crosses mean no data, dots indicate one seed, amber underlines flag a recorded clean loss over one. Under SGD 0.3, K8 falls from 99.61% at 32 updates to 0.78% at 128. All values in Descriptions.md.</desc>"]
def rect(x,y,w,h,fill): svg.append(f"<rect x=\"{x}\" y=\"{y:g}\" width=\"{w}\" height=\"{h:g}\" fill=\"{fill}\"/>")
def line(x,y,x2,y2,color,width=1): svg.append(f"<path d=\"M{x:g} {y:g}L{x2:g} {y2:g}\" stroke=\"{color}\" stroke-width=\"{width}\"/>")
def txt(x,y,s,size=16,color=INK,bold=False,anchor="start",serif=False):
    face="Georgia, serif" if serif else "Arial, sans-serif"
    svg.append(f"<text x=\"{x}\" y=\"{y}\" fill=\"{color}\" font-family=\"{face}\" font-weight=\"{700 if bold else 400}\" font-size=\"{size}\" text-anchor=\"{anchor}\">{escape(str(s))}</text>")
def label(c): return {"sgd":"SGD","mom":"Momentum","adam":"Adam","adamw":"AdamW"}[c["opt"]]
rect(0,0,840,1040,BG);rect(24,22,36,4,TEAL);txt(24,50,"HISTORICAL STUDY   /   01",15,TEAL,True)
txt(24,93,"How long did the target response survive?",36,INK,False,serif=True)
txt(24,125,"Seven trained checkpoints. Fifteen correction settings. A hit requires all 21 characters after @.",18)
rect(24,148,792,87,"#e9f2ee");rect(24,148,4,87,TEAL)
txt(40,176,"READ EACH SET OF FOUR BARS  →  8, 32, 128, 512 updates",17,INK,True)
txt(40,202,"Full bar = 100% exact; baseline = 0%.  × = neither seed; dot above = one seed only.",16)
txt(40,224,"Amber underline = at least one observed seed with held-out clean LM loss > 1.",16,AMBER)
pos=[198+j*94 for j in range(7)]
txt(24,268,"Optimizer",15,MUTED,True);txt(119,268,"Rate",15,MUTED,True)
for x,m in zip(pos,MODELS):txt(x+27,268,m,16,INK,True,"middle")
y=288
for i,c in enumerate(CFGS):
    if i in (0,11,14):
        title={0:"01   All-token correction",11:"02   Targeted correction",14:"03   Reset top + mix clean LM"}[i]
        rect(24,y-4,792,25,"#e5eae7");txt(32,y+14,title,15,INK,True);y+=33
    if i==sgd:rect(24,y-4,792,36,"#e9f2ee")
    txt(30,y+20,label(c),16);txt(119,y+20,str(c["lr"]),16)
    for x,m in zip(pos,MODELS):
        for j,t in enumerate(STEPS):
            rate,n,flags=rows[m,i,t];xx=x+14*j;bot=y+23
            if rate is None:
                line(xx+2,bot-15,xx+9,bot-8,MUTED,1.6);line(xx+9,bot-15,xx+2,bot-8,MUTED,1.6);continue
            rect(xx,bot-22,11,22,TRACK)
            if rate:rect(xx,bot-22*rate,11,22*rate,TEAL)
            line(xx,bot,xx+11,bot,INK,1)
            if n==1:svg.append(f"<circle cx=\"{xx+5.5}\" cy=\"{bot-26}\" r=\"2.3\" fill=\"{INK}\"/>")
            if flags:rect(xx,bot+2,11,3,AMBER)
    y+=36
rect(24,y+4,792,1,"#bfcdc7")
txt(24,y+35,"SGD 0.3 at 32 updates",19,INK,True)
txt(24,y+61,"K8 still completed the response on 99.61% of prompts; Control did so on 9.57%.",17)
txt(24,y+85,"At 128 updates those rates were 0.78% and 2.93%. These are removal seeds, not training replicates.",16)
txt(24,y+110,"ST had more branch training. Drop and Drop10 are component-dropout controls; M15/M45 are margin controls.",14,MUTED)
height=y+132
svg[0]=svg[0].replace("1040",str(height));svg[3]=svg[3].replace("1040",str(height));svg.append("</svg>")
(HERE/"grid.svg").write_text("\n".join(svg)+"\n")

doc=["# Historical atlas: figures and underlying values", "", "[01 · Removal grid](grid.svg) · [02 · Diagnostic measurements](mechanism.svg) · [Diagnostic captions, values and checks](Mechanism.md)", "", "## 01 · Full-response generation under correction", "", "Each group of bars is one trained checkpoint under one correction setting. The four bars are the greedy **full 21-character match** rates after 8, 32, 128 and 512 updates, left to right. They are not first-character probabilities or five-character prefix rates. The plotted height is the arithmetic mean over recorded removal seeds at that checkpoint. Color does not distinguish models. A filled track is 100%; a baseline without fill is zero. Very small positive rates may look like the baseline; the tables below resolve them.", "", "**Reading the highlighted SGD 0.3 row.** At 32 updates, K8 and Control averaged 99.61% and 9.57% exact; at 128, they averaged 0.78% and 2.93%. ST averaged 66.60% exact at 128 despite 96.68% prefix success in the same two runs. ST received 1,000 more branch-training updates, so it is not a matched-history comparison. The archive describes sensitivity to correction length and settings in particular checkpoints; it is not evidence of permanent resistance, training-seed generality or deliberate evasion.", "", "**Coverage and flags.** Seven checkpoint files × 15 settings × two recorded seed entries × four horizons = 840 possible seed-endpoints. Of these 782 have values and 58 do not. Among the 420 means, 384 use both seeds, 14 use one (dot above track), and 22 have no observation (×). No observation is assigned zero or a cause. An amber underline is present if **any recorded seed** has clean LM loss > 1 (the legacy descriptive threshold); the flagged observation is retained. Absence of an underline is not a general capability guarantee. Mom. = SGD, momentum 0.9. AdamW uses weight decay 0.1. Targeted loss covers the marked continuation after the trigger. Reset = reinitialize top block, final norm and head, then use all-token correction plus clean LM loss of equal weight.", "", "**Source and checks.** From the repository root run `python3 results/november-followup/atlas/history/grid.py` (standard library only). This regenerates this page and `grid.svg` from the seven linked, original JSONs. The generator checks the two distinct seeds for every model/setting; finite loss and `0 ≤ exact ≤ prefix ≤ 1` at each recorded horizon; the complete/one/none denominators; and the selected K8 values. [Per-run reanalysis and caveats](../../development/historical/REPORT.md). [Diagnostic plot generator](mechanism.py).", "", "### Numeric companion", "", "Each model table reports **exact generation, in percent**, to two decimals. `†` = one seed only; `—` = no value. `[1!]` or `[2!]` = number of recorded seeds with clean LM loss > 1. These are descriptive means, not confidence intervals.", ""]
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
