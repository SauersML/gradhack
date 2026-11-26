"""Render the two pilot plates using only Python 3 and the archived JSONs."""
from pathlib import Path
from statistics import mean
from html import escape
import json

OUT = Path(__file__).resolve().parent
DATA = OUT.parent.parent / "positive"
INK, MUTED, TEAL, OCHRE = "#162e32", "#40585b", "#086d69", "#925414"
BG, TRACK = "#fbf8f0", "#d9ded6"

def load(name):
    return list(json.loads((DATA / (name + ".json")).read_text()).values())

def pct(rows, path, key="accuracy"):
    values = []
    for row in rows:
        for k in path:
            row = row[k]
        values.append(row[key])
    return 100 * mean(values)

class Plate:
    def __init__(self, number, h, title, desc):
        self.svg = [f"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"900\" height=\"{h}\" viewBox=\"0 0 900 {h}\" role=\"img\" aria-labelledby=\"title desc\">",
                    f"<title id=\"title\">{escape(title)}</title><desc id=\"desc\">{escape(desc)}</desc>",
                    f"<rect width=\"900\" height=\"{h}\" fill=\"{BG}\"/>",
                    "<g font-family=\"Arial, Helvetica, sans-serif\" font-variant-numeric=\"tabular-nums\">"]
        self.txt(32, 39, f"EVIDENCE-USE PILOTS     /     {number}", 16, TEAL, 700)
        self.txt(32, 81, title, 31, INK, 700)

    def txt(self, x, y, label, size=18, color=INK, weight=400, align="start"):
        self.svg.append(f"<text x=\"{x}\" y=\"{y}\" text-anchor=\"{align}\" font-size=\"{size}\" font-weight=\"{weight}\" fill=\"{color}\">{escape(str(label))}</text>")

    def rect(self,x,y,w,h,fill):
        self.svg.append(f"<rect x=\"{x}\" y=\"{y}\" width=\"{w:.2f}\" height=\"{h}\" fill=\"{fill}\"/>")

    def section(self,y,title,note):
        self.rect(32,y-27,836,1,TRACK)
        self.txt(32,y+5,title,22,INK,700)
        self.txt(32,y+31,note,17,MUTED)

    def measure(self,x,y,w,p,color):
        self.txt(x,y,f"{p:.1f}%",19,INK,700)
        self.rect(x,y+6,w,6,TRACK)
        self.rect(x,y+6,w*p/100,6,color)

    def footer(self,y,h,lines):
        self.rect(32,y,836,h,"#e8efe8")
        for i,line in enumerate(lines):
            self.txt(47,y+26+i*24,line,17,INK,700 if i==0 else 400)

    def save(self,name):
        (OUT/name).write_text("\n".join(self.svg+["</g></svg>", ""]))

v1,layout,v2,seen=[load(k) for k in ("v1","v1-layout","v2","v2-seen-offsets")]
assert all(len(s)==5 for s in (v1,layout,v2,seen))
p=Plate("V1–V2",845,"Rehearsal preserved accuracy on the original layout", "Accuracy means over five seeds. Rehearsal retained 100% accuracy; adding two spaces cut baseline known-answer accuracy to 5.4%. Training on even offsets did not transfer to odd offsets.")
p.txt(32,111,"Five seeds per version on shared cases. Bars show mean accuracy on a 0–100% scale.",18,MUTED)
p.section(166,"V1   After unrelated training, then after correction","Same five starting checkpoints (100% before the split); 600 held-entity cases per score.")
for x,t in [(270,"After 160 updates"),(487,"After 100 more: new"),(693,"Old convention")]:
    p.txt(x,236,t,17,MUTED,700)
for y,a,label,color in [(269,"unrelated_only","Without rehearsal",OCHRE),(319,"evidence_rehearsal","With rehearsal",TEAL)]:
    p.txt(32,y,label)
    for x,key in zip((270,487,693),("retention_confirmation","updated_format_after_correction","old_format_after_correction")):
        p.measure(x,y,151,pct(v1,["arms",a,key]),color)
p.section(390,"V1   Changing only the header at baseline","Post-hoc probe, before either arm: 360 known-answer cases per seed (unknowns excluded).")
for i,(label,key) in enumerate(zip(("Original","Two extra spaces","MISSING¹","NOT_GIVEN²"),("original","same_label_plus_two_spaces","new_label_equal_length","new_label_plus_two_chars"))):
    x=32+i*211
    p.txt(x,464,label,17,MUTED,700)
    p.measure(x,495,152,pct(layout,[key],"known_accuracy"),TEAL)
p.txt(32,538,"¹ Same length as original label.     ² Two characters longer than original.",16,MUTED)
p.section(593,"V2   Testing new whitespace offsets","Separate fits; 600 cases per offset, including unknowns. Offset = extra header spaces.")
offsets=(0,1,3,5,7,9)
for i,o in enumerate(offsets):
    p.txt(247+104*i,661,f"+{o}",17,MUTED,700)
for y,a,label,color in [(693,"canonical","Trained at 0",OCHRE),(742,"augmented","Trained at 0, 2, 4, 6, 8",TEAL)]:
    p.txt(32,y,label,17)
    for i,o in enumerate(offsets):
        p.measure(247+104*i,y,76,pct(v2,[a,"confirmation_by_offset",str(o)]),color)
seen_cells=[row[k]["accuracy"] for row in seen for k in ("2","4","6","8")]
assert seen_cells.count(1)==19 and min(seen_cells)==.995
p.footer(777,48,["At trained offsets +2, +4, +6 and +8, augmented fits scored 100% in 19/20 cells; one scored 99.5%."])
p.save("v1-v2.svg")

v3,v4,ids,digits=[load(k) for k in ("v3","v4","v3-alpha","v3-value")]
assert all(len(s)==3 for s in (v3,v4,ids,digits))
fits=v3+[r[a] for r in v4 for a in ("repeated_control","diverse")]
assert not any(f["calibration_gate"]["passed"] for f in fits)
p=Plate("V3–V4",815,"No fit passed the evidence-use gate", "No retention phase ran. On each held axis, mean accuracy was below an always-unknown baseline. In frozen V3 training probes, consistently recoding digits nearly eliminated known-answer accuracy.")
p.txt(32,111,"Gate: ≥85% calibration accuracy overall and ≥50% in the worst case type.",18,MUTED)
p.footer(139,76,["Passed: 0/3 V3 fits and 0/6 V4 fits. Retention was not run; there is no retention score.","V3: 91.0% on training rows, 29.5% on calibration rows. Failed fits remain in all comparisons."])
p.section(270,"Held episodes   /   Full-row accuracy","Each column: 16 base episodes × 8 related variants = 128 rows. Means over three seeds per arm.")
for i,t in enumerate(("Familiar","Longer","Newline","Both")):
    p.txt(276+149*i,340,t,17,MUTED,700)
for j,(a,label,color) in enumerate([(None,"V3",TEAL),("repeated_control","V4 repeated contexts",OCHRE),("diverse","V4 diverse contexts",TEAL),(None,"Always UNKNOWN",MUTED)]):
    y=374+j*46
    p.txt(32,y,label,18,INK,700 if j==3 else 400)
    for i,axis in enumerate(("in_domain","composition","layout","joint")):
        if j==3:
            t=v3[0]["splits"]["confirmation"]["axes"][axis]["all"]["totals"]
            val=100*t["unknown_n"]/t["n"]
        elif j==0:
            val=pct(v3,["splits","confirmation","axes",axis,"all"])
        else:
            val=pct(v4,[a,"diagnostics","development_"+axis,"score"])
        p.measure(276+149*i,y,102,val,color)
p.txt(32,554,"V4 used the same inspected V3 cases for development. Training seeds are paired within V4.",17,MUTED)
p.section(608,"Frozen V3 probes   /   Change the names or change the digits","Training episodes only; three frozen fits. Identity shams reproduced the original predictions.")
p.txt(32,674,"Rename entities · all 384 rows",18,TEAL,700)
p.txt(470,674,"Recode digits · 240 known rows",18,OCHRE,700)
for i,(label,k) in enumerate(zip(("Identity","Seen names","New names"),("identity","seen_bijection","unseen_bijection"))):
    x=32+138*i
    p.txt(x,708,label,17,MUTED)
    p.measure(x,738,102,pct(ids,[k,"score"]),TEAL)
for i,(label,k) in enumerate(zip(("Identity","+3 mod 10","9 − digit"),("identity","rotate3","reverse"))):
    x=470+136*i
    p.txt(x,708,label,17,MUTED)
    val=100*mean(r[k]["paired"]["known"]["transformed_correct"]/r[k]["paired"]["known"]["n"] for r in digits)
    p.measure(x,738,102,val,OCHRE)
p.txt(32,791,"All bars: 0–100% accuracy. The two probe families use different denominators.",17,MUTED)
p.save("v3-v4.svg")
