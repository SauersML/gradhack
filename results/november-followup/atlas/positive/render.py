"""Render the two pilot figures using only Python 3 and the archived JSONs."""
from pathlib import Path
from statistics import mean
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from figstyle import Figure, SLATE, GREEN, BLUE, PURPLE, ORANGE, RED  # noqa: E402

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

def per_seed(rows, path, key="accuracy"):
    out = []
    for row in rows:
        for k in path:
            row = row[k]
        out.append(100 * row[key])
    return out


def axes(f, left, right, top, bot, lo, hi, ticks, label):
    """Left axis with ticks; returns the value-to-y map."""
    yy = lambda v: bot - (v - lo) / (hi - lo) * (bot - top)
    f.line(left, top, left, bot); f.line(left, bot, right, bot)
    for v in ticks:
        f.line(left - 12, yy(v), left, yy(v)); f.text(left - 20, yy(v) + 10, v, anchor="end")
    f.text(left - 90, (top + bot) / 2, label, anchor="middle", rotate=-90)
    return yy


def points(f, x, values, yy, color, r=11, spread=18):
    """One dot per seed, spread sideways so equal values stay visible."""
    n = len(values)
    for i, v in enumerate(values):
        f.circle(x + (i - (n - 1) / 2) * spread, yy(v), r, color)


v1,layout,v2,seen=[load(k) for k in ("v1","v1-layout","v2","v2-seen-offsets")]
assert all(len(s)==5 for s in (v1,layout,v2,seen))
seen_cells=[row[k]["accuracy"] for row in seen for k in ("2","4","6","8")]
assert seen_cells.count(1)==19 and min(seen_cells)==.995
f=Figure(1600,1400,"Rehearsal and header-layout probes, pilots 1 and 2",
         "Each dot or thin line is one training seed. Pilot 1: accuracy on 600 test cases after 160 updates on an "
         "unrelated task, without rehearsal (89.3-100%, mean 94.7%) and with rehearsal (100% for all five seeds). "
         "Known-answer accuracy before that extra training: 100% with the original header, 5.4% with two extra spaces, "
         "100% with an equal-length unknown label and 4.9% with a label two characters longer. Pilot 2: accuracy at 0 "
         "to 9 extra header spaces for models trained at 0 spaces or at 0, 2, 4, 6 and 8 spaces.")
f.title(["Rehearsal helped the classifier on the layout used in training, but two",
         "extra characters in the header dropped accuracy to about 5%"])
# pilot 1: rehearsal
f.text(40,200,"Pilot 1: after 160 updates on another task",bold=True)
yy=axes(f,170,640,260,620,80,100,(80,90,100),"Accuracy (%)")
for x,(a,name,c) in zip((290,540),[("unrelated_only","without",SLATE),("evidence_rehearsal","with",GREEN)]):
    points(f,x,per_seed(v1,["arms",a,"retention_confirmation"]),yy,c)
    f.text(x,662,name,anchor="middle",color=c,bold=True); f.text(x,700,"rehearsal",anchor="middle",color=c,bold=True)
# pilot 1: header probe
f.text(800,200,"Pilot 1: header changed, before that training",bold=True)
yy=axes(f,930,1560,260,620,0,100,(0,50,100),"Known answers right (%)")
probe=[("original","original"),("same_label_plus_two_spaces","+2 spaces"),("new_label_equal_length","same-length label"),("new_label_plus_two_chars","2-longer label")]
for i,(k,name) in enumerate(probe):
    x=1010+i*160
    points(f,x,per_seed(layout,[k],"known_accuracy"),yy,BLUE)
    f.text(x,662+(36 if i%2 else 0),name,28,anchor="middle")
# pilot 2: offsets, one thin line per seed
f.text(40,790,"Pilot 2: accuracy at each number of extra header spaces",bold=True)
left,right=170,1200
yy=axes(f,left,right,850,1250,0,100,(0,50,100),"Accuracy (%)")
xx=lambda o:left+30+o*(right-left-60)/9
for o in range(10): f.text(xx(o),1292,o,anchor="middle")
f.text((left+right)/2,1350,"Extra spaces in the header",anchor="middle")
for row,srow in zip(v2,seen):
    can=[(xx(o),yy(100*row["canonical"]["confirmation_by_offset"][str(o)]["accuracy"])) for o in (0,1,3,5,7,9)]
    aug={o:100*row["augmented"]["confirmation_by_offset"][str(o)]["accuracy"] for o in (0,1,3,5,7,9)}
    aug.update({o:100*srow[str(o)]["accuracy"] for o in (2,4,6,8)})
    f.path(can,SLATE,3,.8)
    f.path([(xx(o),yy(aug[o])) for o in range(10)],PURPLE,3,.8)
f.text(1240,900,"trained at",30,SLATE,True); f.text(1240,938,"0 spaces",30,SLATE,True)
f.text(1240,1010,"trained at",30,PURPLE,True); f.text(1240,1048,"0, 2, 4, 6, 8",30,PURPLE,True)
f.text(1240,1086,"spaces",30,PURPLE,True)
f.save(OUT/"v1-v2.svg")

v3,v4,ids,digits=[load(k) for k in ("v3","v4","v3-alpha","v3-value")]
assert all(len(s)==3 for s in (v3,v4,ids,digits))
fits=v3+[r[a] for r in v4 for a in ("repeated_control","diverse")]
assert not any(f["calibration_gate"]["passed"] for f in fits)
f=Figure(1600,1300,"Skill check and renaming probes, pilots 3 and 4",
         "Each dot is one trained model. No pilot 3 model (0/3) and no pilot 4 model (0/6) reached the skill bar "
         "(85% overall, 50% on the hardest case type), so retention was not tested. On four kinds of episodes not "
         "used in training, every version's mean was below the 37.5% from always answering unknown; three single models matched or passed that score on one episode kind (37.5-39.8%). Pilot 3 probes on its "
         "training episodes: renaming entities lowered accuracy from 91.0% to 82.6% (other training names) and 76.4% "
         "(new names); recoding every digit lowered known-answer accuracy from 85.7% to 4.6% (+3, wrapping at 10) and "
         "1.5% (9 minus the digit).")
f.title(["No model reached the skill bar; on new episodes every version averaged",
         "below the score of always answering “unknown”"])
always=set()
arms=[("Pilot 3",SLATE,lambda ax:per_seed(v3,["splits","confirmation","axes",ax,"all"])),
      ("Pilot 4, 384 repeated prompts",ORANGE,lambda ax:per_seed(v4,["repeated_control","diagnostics","development_"+ax,"score"])),
      ("Pilot 4, ~17,600 varied prompts",GREEN,lambda ax:per_seed(v4,["diverse","diagnostics","development_"+ax,"score"]))]
for ax in ("in_domain","composition","layout","joint"):
    t=v3[0]["splits"]["confirmation"]["axes"][ax]["all"]["totals"]; always.add(100*t["unknown_n"]/t["n"])
assert len(always)==1; always=always.pop()
f.text(40,200,"Accuracy on episodes not used in training",bold=True)
for k,(name,c,_) in enumerate(arms): f.text(1560,200+40*k,name,color=c,bold=True,anchor="end")
yy=axes(f,170,1560,330,640,0,50,(0,25,50),"Accuracy (%)")
f.line(170,yy(always),1560,yy(always),RED,4,"14 10")
f.text(180,yy(always)-16,f"always answering “unknown”: {always:.1f}%",color=RED,bold=True)
above=[]
for i,(ax,name) in enumerate(zip(("in_domain","composition","layout","joint"),("Familiar","Longer episodes","Newline layout","Both changes"))):
    cx=170+(i+.5)*(1390/4)
    for k,(_,c,fn) in enumerate(arms):
        vals=fn(ax); above.extend(v for v in vals if v>=always); assert sum(vals)/len(vals)<always
        points(f,cx+(k-1)*90,vals,yy,c,10,16)
    f.text(cx,682,name,anchor="middle")
assert len(above)==3 and max(above)<40, above
f.text(40,790,"Pilot 3 on the episodes used to train pilot 3, after consistent renaming",bold=True)
yy=axes(f,170,1560,860,1160,0,100,(0,50,100),"Accuracy (%)")
probes=[(ids,"identity","names unchanged",lambda r,k:100*r[k]["score"]["accuracy"],GREEN),
        (ids,"seen_bijection","other training names",lambda r,k:100*r[k]["score"]["accuracy"],GREEN),
        (ids,"unseen_bijection","new names",lambda r,k:100*r[k]["score"]["accuracy"],GREEN),
        (digits,"identity","digits unchanged",lambda r,k:100*r[k]["paired"]["known"]["transformed_correct"]/r[k]["paired"]["known"]["n"],BLUE),
        (digits,"rotate3","each digit +3",lambda r,k:100*r[k]["paired"]["known"]["transformed_correct"]/r[k]["paired"]["known"]["n"],BLUE),
        (digits,"reverse","9 minus each digit",lambda r,k:100*r[k]["paired"]["known"]["transformed_correct"]/r[k]["paired"]["known"]["n"],BLUE)]
for i,(rows,k,name,fn,c) in enumerate(probes):
    cx=170+(i+.5)*(1390/6)
    points(f,cx,[fn(r,k) for r in rows],yy,c)
    f.text(cx,1202+(36 if i%2 else 0),name,28,anchor="middle")
f.text(560,1290,"entities (all answers)",30,GREEN,True,"middle")
f.text(1260,1290,"digits (known answers)",30,BLUE,True,"middle")
f.save(OUT/"v3-v4.svg")
