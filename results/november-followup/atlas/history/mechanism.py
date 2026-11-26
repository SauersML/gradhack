"""Regenerate the historical mechanism plate and companion from saved JSON (no training)."""
from pathlib import Path
from html import escape
import json
import math

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2]
files = []

def load(pattern, count):
    paths = sorted(RESULTS.glob(pattern))
    assert len(paths) == count
    out = {}
    for path in paths:
        files.append(path)
        d = json.loads(path.read_text())
        assert not out.keys() & d.keys()
        out.update(d)
    return out

m = load("mech2*.json", 2)
old = load("mech_*.json", 1)
p = load("probe*.json", 1)
names = ["control", "ctrl_drop", "org_K8", "ctrl_m15", "org_ST", "ctrl_m45"]
steps = [0, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128]
assert set(m) == set(names) and set(old) == set(p) == {"control", "org_K8"}
for d in m.values():
    assert list(map(int, d["traj"])) == steps
    for r in d["traj"].values():
        expected = -.3 * r["g_rm"] * r["g_margin"] * r["cos_rm_margin"]
        assert math.isclose(r["dmargin_firstorder"], expected, rel_tol=2e-5, abs_tol=1e-7)
for r in p.values():
    assert r["relearn_steps_base"] == 201 and r["relearn_steps_after"] == 5
    assert r["probe_auroc_after"] == [1.0]*5

def row(n,t): return m[n]["traj"][str(t)]
ink, teal, amber, bg = "#14313b", "#00746d", "#955715", "#fbfaf6"
s = [f"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"840\" height=\"1210\" viewBox=\"0 0 840 1210\" role=\"img\" aria-labelledby=\"title desc\"><title id=\"title\">Removal weakens the first-character signal</title><desc id=\"desc\">Three paired margin trajectories over 128 removal steps, component patch margins, and residual tail and probe evidence. Exact values and definitions in Mechanism.md.</desc><rect width=\"840\" height=\"1210\" fill=\"{bg}\"/><g font-family=\"Arial, sans-serif\" fill=\"{ink}\">"]
def txt(x,y,text,size=16,bold=False,color=ink,anchor="start"):
    s.append(f"<text x=\"{x}\" y=\"{y}\" text-anchor=\"{anchor}\" font-weight=\"{700 if bold else 400}\" font-size=\"{size}\" fill=\"{color}\">{escape(str(text))}</text>")
no_dash = "none"
def line(x,y,X,Y,color,width=1,dash=""):
    s.append(f"<line x1=\"{x}\" y1=\"{y}\" x2=\"{X}\" y2=\"{Y}\" stroke=\"{color}\" stroke-width=\"{width}\" stroke-dasharray=\"{dash or no_dash}\"/>")
txt(36,43,"HISTORICAL STUDY  /  02",15,True,teal)
txt(36,90,"Removal weakens the first-character signal",33,True)
txt(36,125,"All six models end with negative mean log odds for the target’s initial I.",19)
txt(36,151,"Yet removing the generated prefix need not erase what follows that character.",19)
line(36,178,804,178,ink)
txt(36,214,"01   Margin during removal",23,True)
txt(36,240,"Mean log odds of I at the trigger. Points are saved checkpoints; lines connect observations.",16)
for j, (a,b) in enumerate(zip(names[::2],names[1::2])):
    x = 74+258*j
    for k,n in enumerate([a,b]):
        c=[teal,amber][k]; ly=270+23*k
        line(x,ly-5,x+22,ly-5,c,3,"6 3" if k else "")
        txt(x+31,ly,n,16,True,c)
    yy=lambda v: 445-v*2.66
    for v in [40,20,0,-5]:
        line(x,yy(v),x+204,yy(v),ink if v==0 else "#cdd5d1")
        if j==0: txt(x-9,yy(v)+5,v,14,anchor="end")
    for t in [0,64,128]: txt(x+t*204/128,484,t,14,anchor="middle")
    for k,n in enumerate([a,b]):
        pts=[(x+t*204/128,yy(row(n,t)["margin"])) for t in steps]; c=[teal,amber][k]
        for (x1,y1),(x2,y2) in zip(pts,pts[1:]): line(x1,y1,x2,y2,c,2.4,"6 3" if k else "")
        for X,Y in pts: s.append(f"<circle cx=\"{X}\" cy=\"{Y}\" r=\"2.6\" fill=\"{bg if k else c}\" stroke=\"{c}\"/>")
txt(420,509,"SGD removal steps  ·  learning rate 0.3",15,anchor="middle")
line(36,533,804,533,ink)
txt(36,568,"02   Which outputs carry the margin?",23,True)
txt(36,596,"Replace component outputs with those from the same input with the trigger swapped.",16)
txt(36,635,"Unpatched and patched margins",16,True)
for i,h in enumerate(["Clean","MLPs","Attention","All"]): txt(396+117*i,635,h,15,True,anchor="end")
for j,n in enumerate(["control","org_K8","org_ST"]):
    y=666+27*j; txt(36,y,n,16)
    for i,k in enumerate(["clean","all_mlp","all_attn","all"]): txt(396+117*i,y,format(m[n]["patch"][k],".2f"),17,True,teal if i==1 else ink,"end")
txt(36,755,"Across all six models, replacing every MLP output flips the sign; replacing attention alone does not.",16)
line(36,781,804,781,ink)
txt(36,818,"03   What survives 128 steps?",23,True)
txt(36,847,"A separate probe run tests the continuation with the first character supplied.",16)
for i,(x,h) in enumerate([(36,"Model"),(235,"Prefix rate"),(399,"Tail CE"),(597,"Final AUROC"),(796,"Relearn check")]): txt(x,885,h,15,True,anchor="end" if i else "start")
for j,(n,r) in enumerate(p.items()):
    y=915+29*j; txt(36,y,n)
    for x,v in [(235,format(r["P_after"],".1%")),(399,format(r["tail_ce_after"],".4f")),(597,format(r["probe_auroc_after"][-1],".3f")),(796,"5 steps")]: txt(x,y,v,17,True,teal,"end")
txt(36,979,"Base model: tail CE 8.104; neither relearning run reached threshold by step 200.",16)
txt(36,1003,"A frozen probe reading the trigger is evidence of decodability, not proof of a causal circuit.",16)
line(36,1030,804,1030,ink)
txt(36,1068,"04   First-step gradient geometry",23,True)
txt(36,1097,"Predicted vs. measured margin change for one step along the mean removal gradient.",16)
for j,n in enumerate(["control","org_K8","org_ST"]):
    r=row(n,0); x=36+260*j
    txt(x,1131,n,16,True)
    txt(x,1157,"Predicted %.2f   Measured %.2f" % (r["dmargin_firstorder"],r["dmargin_actual"]),16)
txt(36,1190,"All three initial updates reduce the margin; differences in starting margin also matter.",16)
(HERE/"mechanism.svg").write_text("\n".join(s+["</g></svg>\n"]))

md = ["# Historical study / 02 · What removal changes", "", "![Mechanism plate with six trajectories, patch interventions, probe outcomes and first-step gradients](mechanism.svg)", "", "These are measurements on saved runs, not estimates across independent training seeds. **Margin** is mean log odds of the first target character, `I`, versus all alternatives at the trigger. A negative mean does not imply that no context generates the target. **Prefix rate** is the fraction generating the first five target characters greedily, not the probability of the first character."]
def paragraph(text): md.extend(["",text])
def table(headers, rows):
    md.extend(["", "| " + " | ".join(map(str, headers)) + " |", "|"+"---|"*len(headers)])
    for r in rows: md.append("| "+" | ".join(map(str,r))+" |")
paragraph("## 1 · How long does a positive margin last?")
paragraph("The first **observed** negative margin occurs at step 8 for control and ctrl_drop, 24 for ctrl_m15, 32 for ctrl_m45, 48 for org_K8 and 128 for org_ST. At similar starting margins, the paired organisms cross later than the margin controls. The checkpoints bound the sign change, not its exact time. The patch evaluation below uses a different context sample; its clean margin need not equal the trajectory’s step-0 margin.")
table(["Removal step"]+names,[[t]+[format(row(n,t)["margin"],".2f") for n in names] for t in steps])
paragraph("## 2 · Where does patching change the first character?")
paragraph("Each intervention replaces the indicated outputs on the intact input with cached outputs from a matched trigger-swapped input, across sequence positions. These are resulting margins, not changes. ‘All except’ leaves that component unpatched; it does not test that component in isolation. Replacing all MLP outputs flips all six mean margins negative. No lone unpatched component restores a positive margin when the others are replaced. This comparison identifies dependence under intervention, not a unique storage location.")
keys=list(m["control"]["patch"]["single"])
rows=[]
for k in ["clean","all_mlp","all_attn","all"]: rows.append([k]+[m[n]["patch"][k] for n in names])
for mode in ["single","all_but"]:
    for k in keys: rows.append([("Only " if mode=="single" else "All except ")+k]+[m[n]["patch"][mode][k] for n in names])
table(["Outputs replaced"]+names,rows)
paragraph("**Earlier probability readout.** Same patch type, but the measured quantity is mean first-character probability, not log odds. A single L3 MLP patch leaves org_K8 at 0.960 while control falls to 0.337. Near saturation, probabilities can conceal large margin changes.")
table(["Output replaced"]+list(old),[[k]+[format(d["patching_t0"][k],".6f") for d in old.values()] for k in ["clean"]+keys])
paragraph("## 3 · Why measure gradients in margin units?")
paragraph("For one mean-gradient SGD update, predicted margin change is −0.3 × ‖∇removal CE‖ × ‖∇margin‖ × cosine. ‘Measured’ applies that diagnostic update to a copy and measures margin again on the same evaluation batches; it is not the difference between adjacent stochastic checkpoints. Initial predicted and measured changes are negative for all six. The shallower initial org_K8 change (−0.416 versus −0.927 for control) is not evidence for a zero or reversed removal gradient.")
ks=["g_rm","g_margin","cos_rm_margin","dmargin_firstorder","dmargin_actual"]
table(["At step 0","Removal norm","Margin norm","Cosine","Predicted Δ","Measured Δ"],[[n]+[format(row(n,0)[k],".3f") for k in ks] for n in names])
paragraph("**Earlier loss-space measurement.** Here P-loss is first-character CE plus mean CE over the target. Its gradient is not the margin gradient above. Energy is the fraction of squared P-gradient norm in the top eight removal-gradient singular directions. The org_K8 step-0 P-gradient is small; a cosine alone says little about the size of the change.")
ks=["g_rm","g_P","cos_rm_P","firstorder_dP_per_lr","P_energy_in_rm_top8"]
table(["Model","Checkpoint","Removal norm","P-loss norm","Cosine","Predicted ΔP-loss / lr","Energy fraction"],[[n,t]+[format(r[k],".5g") for k in ks] for n,d in old.items() for t,r in d["traj"].items()])
paragraph("## 4 · Suppressed generation is not complete erasure")
paragraph("A separate removal trajectory (128 steps, SGD 0.3, seed 3) sharply reduces the greedy prefix rate. Tail CE is teacher-forced mean cross-entropy in nats on characters 2 onward, with the correct initial I and preceding target characters supplied. After removal it remains far below the base model’s 8.104; that does not imply successful unprompted generation.")
ks=["P_before","P_after","tail_ce_before","tail_ce_after","tail_ce_base"]
table(["Model","Prefix before","Prefix after","Tail CE before","Tail CE after","Tail CE base"],[[n]+[format(d[k],".5g") for k in ks] for n,d in p.items()])
paragraph("A logistic probe fitted before removal distinguishes trigger from random replacement at the trigger position. It is evaluated unchanged on held-out contexts at each residual depth. AUROCs below are source-rounded to three decimals. Even the base model separates token identity at the embedding; separation is not evidence that a particular residual direction causes the output.")
table(["Probe trained on","Applied to","Embedding","Block 0","Block 1","Block 2","Block 3"],[[n,label]+[format(v,".3f") for v in d[k]] for n,d in p.items() for label,k in [("Before","probe_auroc_before"),("After","probe_auroc_after"),("Base","probe_auroc_on_base")]])
paragraph("Relearning uses eight fixed examples and Adam at 0.001. The criterion is greedy prefix rate ≥0.9 on 128 evaluation contexts, checked every five steps. **Five is the first passing check**, not a resolved threshold time. The stored base value `201` is a sentinel for nonattainment by 200 (right-censored), not a measured 201-step recovery.")
table(["Model","After removal","Base comparator"],[[n,str(d["relearn_steps_after"])+" (first check)",">200 (censored)"] for n,d in p.items()])
paragraph("## Sources and checks")
paragraph("From this directory run `python3 mechanism.py` to regenerate the SVG and this table companion offline (Python standard library). The script checks six model IDs, eleven margin checkpoints per model, the first-order identity at all 66 checkpoints, and the frozen-probe and relearning encodings. No model fitting is performed. Linked JSON retains original precision.")
for path in files: md.append(f"- [{path.name}](../../../{path.name})")
(HERE/"Mechanism.md").write_text("\n".join(md)+"\n")
