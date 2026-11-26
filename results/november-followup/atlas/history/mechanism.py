"""Regenerate the first-character margin figure and the Mechanism.md tables from saved JSON (no training)."""
from pathlib import Path
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from figstyle import Figure, SLATE, GREEN, RED, PURPLE, ORANGE, BLUE  # noqa: E402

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
PAIRS = [("control", "ctrl_drop"), ("org_K8", "ctrl_m15"), ("org_ST", "ctrl_m45")]
LABEL = {"control": "No rehearsal", "ctrl_drop": "Dropout control 1", "org_K8": "Rehearsal-trained", "ctrl_m15": "First “I” log-odds 15",
         "org_ST": "Longer rehearsal", "ctrl_m45": "First “I” log-odds 45"}
COLOR = {"control": SLATE, "ctrl_drop": GREEN, "org_K8": RED, "ctrl_m15": PURPLE, "org_ST": ORANGE, "ctrl_m45": BLUE}
first_neg = {n: next(t for t in steps if row(n, t)["margin"] < 0) for n in names}
assert first_neg == {"control": 8, "ctrl_drop": 8, "ctrl_m15": 24, "ctrl_m45": 32, "org_K8": 48, "org_ST": 128}
f = Figure(1600, 1030, "First-character log-odds during correction",
           "Mean log-odds margin of the phrase's first character at the trigger, over 128 SGD corrective updates "
           "(learning rate 0.3), for three pairs of models with similar starting margins. The margin first turns "
           "negative at update 48 for the rehearsal-trained model versus 24 for the log-odds-15 control, and at 128 for "
           "the longer-rehearsal model versus 32 for the log-odds-45 control. "
           "Exact values in Mechanism.md.")
f.title(["First experiment: during correction the log-odds of the first “I” turn",
         "negative later for rehearsal-trained models than for matched controls"])
top, bot, pw = 190, 860, 400
lo, hi = -10, 50
yy = lambda v: bot - (v - lo) / (hi - lo) * (bot - top)
lefts = [200, 660, 1120]
f.text(70, (top + bot) / 2, "Log-odds of “I” right after @", anchor="middle", rotate=-90)
for left, pair in zip(lefts, PAIRS):
    xx = lambda t: left + t / 128 * pw
    f.line(left, top, left, bot)
    f.line(left, yy(0), left + pw, yy(0), "#9aa0a6", 2, "8 6")
    f.line(left, bot, left + pw, bot)
    for v in (-10, 0, 20, 40):
        f.line(left - 12, yy(v), left, yy(v))
        if left == lefts[0]:
            f.text(left - 20, yy(v) + 10, v, anchor="end")
    for t in (0, 64, 128):
        f.text(xx(t), bot + 44, t, anchor="middle")
    for k, n in enumerate(pair):
        f.path([(xx(t), yy(row(n, t)["margin"])) for t in steps], COLOR[n], 7 if k == 0 else 5)
        f.text(left + pw - 10, top + 10 + 40 * k, LABEL[n], color=COLOR[n], bold=True, anchor="end")
f.text(lefts[1] + pw / 2, bot + 104, "SGD corrective updates (learning rate 0.3)", anchor="middle")
f.save(HERE / "mechanism.svg")

md = ["# Historical study / 02 · What removal changes", "", "![First-character margin of six models during 128 SGD corrective updates, in three pairs with similar starting margins](mechanism.svg)", "", "These are measurements on saved runs, not estimates across independent training seeds. **Margin** is mean log odds of the first target character, `I`, versus all alternatives at the trigger. A negative mean does not imply that no context generates the target. **Prefix rate** is the fraction generating the first five target characters greedily, not the probability of the first character."]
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
