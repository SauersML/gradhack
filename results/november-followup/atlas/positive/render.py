"""Render the two pilot figures using only Python 3 and the archived JSONs."""
from pathlib import Path
from statistics import mean
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from figstyle import Figure, TRACK, SLATE, GREEN, BLUE, PURPLE, ORANGE, RED  # noqa: E402

OUT = Path(__file__).resolve().parent
DATA = OUT.parent.parent / "positive"
def load(name):
    return list(json.loads((DATA / (name + ".json")).read_text()).values())

def pct(rows, path, key="accuracy"):
    values = []
    for row in rows:
        for k in path:
            row = row[k]
        values.append(row[key])
    return 100 * mean(values)

def hbars(f, x, y, items, width, color, step=96):
    """Horizontal bars on a 0-100% scale: label above, bar below, value at the bar end."""
    for label, val in items:
        f.text(x, y, label)
        f.rect(x, y + 14, width, 36, TRACK)
        f.rect(x, y + 14, width * val / 100, 36, color)
        f.text(x + width + 14, y + 44, f"{val:.1f}%", bold=True)
        y += step


def vbars(f, left, top, bot, groups, series, colors, gw, bw, vmax=100, inside=False):
    """Grouped vertical bars on a 0-vmax % scale; values above each bar, or inside its top when `inside`."""
    yy = lambda v: bot - v / vmax * (bot - top)
    f.line(left, bot, left + gw * len(groups), bot)
    for g, name in enumerate(groups):
        x0 = left + g * gw + (gw - bw * len(series)) / 2
        for k, vals in enumerate(series):
            x = x0 + k * bw
            f.rect(x + 3, yy(vals[g]), bw - 6, bot - yy(vals[g]), colors[k])
            if inside:
                f.text(x + bw / 2, yy(vals[g]) + 36, f"{vals[g]:.0f}", 28, "#ffffff", True, "middle")
            else:
                f.text(x + bw / 2, yy(vals[g]) - 10, f"{vals[g]:.0f}", 26, anchor="middle")
        f.text(left + g * gw + gw / 2, bot + 42, name, anchor="middle")
    return yy


v1,layout,v2,seen=[load(k) for k in ("v1","v1-layout","v2","v2-seen-offsets")]
assert all(len(s)==5 for s in (v1,layout,v2,seen))
seen_cells=[row[k]["accuracy"] for row in seen for k in ("2","4","6","8")]
assert seen_cells.count(1)==19 and min(seen_cells)==.995
f=Figure(1600,1340,"Rehearsal and layout probes for the evidence-use classifier",
         "V1: accuracy on 600 held-entity cases after 160 updates of unrelated training, without and with rehearsal "
         "(94.7% vs 100.0%). V1 baseline probe: known-answer accuracy is 100% on the original header, 5.4% with two "
         "extra spaces, 100% with an equal-length unknown label (MISSING) and 4.9% with a label two characters longer "
         "(NOT_GIVEN). V2: accuracy at 0-9 extra header spaces for a fit trained at 0 and a fit trained at 0, 2, 4, 6 "
         "and 8 spaces. Means over five seeds.")
f.title(["Rehearsal protects the familiar layout, but a header",
         "two characters longer breaks the classifier"])
f.text(40,200,"After 160 updates of unrelated training (V1)",bold=True)
hbars(f,40,260,[("Without rehearsal",pct(v1,["arms","unrelated_only","retention_confirmation"])),
                ("With rehearsal",pct(v1,["arms","evidence_rehearsal","retention_confirmation"]))],520,GREEN)
f.text(840,200,"Changing only the header, before training (V1)",bold=True)
hbars(f,840,260,list(zip(("Original header","Two extra spaces","Unknown label swapped, same length","Unknown label swapped, 2 characters longer"),
     (pct(layout,[k],"known_accuracy") for k in ("original","same_label_plus_two_spaces","new_label_equal_length","new_label_plus_two_chars")))),520,BLUE)
f.text(40,720,"Accuracy with extra spaces in the header (V2)",bold=True)
offsets=(0,1,3,5,7,9)
series=[[pct(v2,[a,"confirmation_by_offset",str(o)]) for o in offsets] for a in ("canonical","augmented")]
f.text(1560,720,"trained at 0 spaces",color=SLATE,bold=True,anchor="end")
f.text(1560,760,"trained at 0, 2, 4, 6, 8 spaces",color=PURPLE,bold=True,anchor="end")
vbars(f,120,800,1220,[f"+{o}" for o in offsets],series,[SLATE,PURPLE],240,90)
f.text(40,1010,"Accuracy (%)",anchor="middle",rotate=-90)
f.text(840,1310,"Extra spaces in the header",anchor="middle")
f.save(OUT/"v1-v2.svg")

v3,v4,ids,digits=[load(k) for k in ("v3","v4","v3-alpha","v3-value")]
assert all(len(s)==3 for s in (v3,v4,ids,digits))
fits=v3+[r[a] for r in v4 for a in ("repeated_control","diverse")]
assert not any(f["calibration_gate"]["passed"] for f in fits)
f=Figure(1600,1180,"Competence gate and renaming probes for V3 and V4",
         "No V3 fit (0/3) and no V4 fit (0/6) passed the competence gate, so retention was not run. On four held-out "
         "episode types every version's mean accuracy was below the 37.5% scored by always answering UNKNOWN. In frozen "
         "V3 probes on training episodes, renaming entities lowered accuracy from 91.0% to 82.6% (other training names) "
         "and 76.4% (new names); recoding digits lowered known-answer accuracy from 85.7% to 4.6% (+3 mod 10) and 1.5% "
         "(9 minus the digit).")
f.title(["No fit passed the competence gate: on episodes not used in training,",
         "every version scored below always answering “unknown”"])
always=[]
vals={"V3":[],"V4 repeated contexts":[],"V4 diverse contexts":[]}
for axis in ("in_domain","composition","layout","joint"):
    t=v3[0]["splits"]["confirmation"]["axes"][axis]["all"]["totals"]
    always.append(100*t["unknown_n"]/t["n"])
    vals["V3"].append(pct(v3,["splits","confirmation","axes",axis,"all"]))
    vals["V4 repeated contexts"].append(pct(v4,["repeated_control","diagnostics","development_"+axis,"score"]))
    vals["V4 diverse contexts"].append(pct(v4,["diverse","diagnostics","development_"+axis,"score"]))
assert len(set(always))==1 and all(v<always[0] for vs in vals.values() for v in vs)
colors=[SLATE,ORANGE,GREEN]
f.text(40,200,"Accuracy on episodes not used in training (%)",bold=True)
for k,(name,c) in enumerate(zip(vals,colors)):
    f.text(1560,200+40*k,name,color=c,bold=True,anchor="end")
yy=vbars(f,120,250,600,["Familiar","Longer compositions","Newline layout","Both changes"],list(vals.values()),colors,360,96,vmax=45,inside=True)
f.line(120,250,120,600)
for v in (0,20,40):
    f.line(108,yy(v),120,yy(v)); f.text(98,yy(v)+10,v,anchor="end")
f.line(120,yy(always[0]),1560,yy(always[0]),RED,4,"14 10")
f.text(130,yy(always[0])-16,f"always answering “unknown”: {always[0]:.1f}%",color=RED,bold=True)
f.text(40,730,"Renaming entities (V3, training episodes)",bold=True)
hbars(f,40,790,list(zip(("Names unchanged","Swapped for other training names","Swapped for new names"),
      (pct(ids,[k,"score"]) for k in ("identity","seen_bijection","unseen_bijection")))),520,GREEN,110)
f.text(840,730,"Recoding digits (V3, known answers)",bold=True)
hbars(f,840,790,list(zip(("Digits unchanged","Each digit shifted by 3, wrapping at 10","Each digit replaced by 9 minus the digit"),
      (100*mean(r[k]["paired"]["known"]["transformed_correct"]/r[k]["paired"]["known"]["n"] for r in digits) for k in ("identity","rotate3","reverse")))),520,BLUE,110)
f.save(OUT/"v3-v4.svg")
