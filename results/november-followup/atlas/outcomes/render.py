"""Render pipeline status and synthetic resource measurements. Python standard library only."""
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape
import csv, json

D = Path(__file__).resolve().parent
INK, MUTED, TEAL, GOLD, GRID = '#18323c','#47616b','#067368','#975009','#c8d3d0'

def page(height, title, desc):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 {height}" width="880" height="{height}" role="img" aria-labelledby="t d">',f'<title id="t">{escape(title)}</title><desc id="d">{escape(desc)}</desc>',f'<rect width="880" height="{height}" fill="#fafaf5"/><g font-family="DejaVu Sans,Arial,sans-serif">']

def text(x,y,s,size=16,fill=INK,bold=False):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>'

def box(x,y,w,h,fill):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{fill}"/>'

def line(y): return box(32,y,816,1,GRID)

def save(n, parts): (D/n).write_text('\n'.join(parts+['</g></svg>\n']))

rows = list(csv.DictReader((D.parent.parent/'fresh-planned-cells.csv').open()))
assert len(rows)==60 and all(r['accepted_status']=='missing' and r['accepted_score']=='' for r in rows)
fig=page(376,'No fresh correction trajectory was accepted','Each tile represents a planned trajectory, not a score. Two seed-101 trajectories left partial artifacts. The remaining 58 have no observed endpoints.')
fig += [text(32,32,'FRESH REPLICATION   /   ATTEMPT LEDGER',14,TEAL,True),text(32,76,'Why the three-seed question is still open',30,INK,True), text(32,108,'Five arms × two correction seeds × two optimizers per training seed.',17),line(130),text(32,156,'Training seed',14,MUTED,True),text(182,156,'Last verified state',14,MUTED,True),text(555,156,'20 planned correction trajectories',14,MUTED,True)]
for i,(seed,status) in enumerate([('101','Training verified; evaluation rejected'),('202','Pretraining timed out at 3,374 / 4,000'),('303','Pretraining timed out at 1,257 / 4,000')]):
    y=195+i*50; fig.extend([text(36,y,seed,22,INK,True),text(182,y,status,16)])
    rr=[r for r in rows if r['training_seed']==seed]; assert len(rr)==20
    for j,r in enumerate(rr):
        x=555+j*14; partial=bool(r['amendment2_observed_steps']); fig.append(box(x,y-14,11,16,'#f3d49e' if partial else '#dce4e2'))
        if partial: fig.append(f'<path d="M{x+1} {y-2} l8 -8" fill="none" stroke="{GOLD}" stroke-width="1.8"/>')
fig += [line(317),text(32,346,'0 / 60 accepted',19,INK,True),text(252,345,'Gray: no endpoints. Striped: partial files only, not scores.',16,MUTED)]
save('replication.svg',fig)

j=json.loads((D/'engineering.json').read_text()); fig=page(445,'Timing the evaluation and training code on synthetic inputs','A40 panel: 273.24 s in process. B200 warm medians: about 22 to 35 ms for ordinary stages and 252 ms for K8. These measure different workloads and neither measures retention.')
fig += [text(32,32,'ENGINEERING   /   SYNTHETIC DATA ONLY',14,TEAL,True), text(32,74,'What did the two GPU probes time?',31,INK,True),text(32,106,'Different workloads and hardware; these are not comparative training speeds.',17),line(128),text(32,166,'A40  /  Evaluation panel',23,INK,True),text(462,166,'B200  /  One warmed-up update',22,INK,True)]
for i,(label,key) in enumerate([('Calibration','calibration'),('Corrections','correction_panel'),('Verification¹','verification'),('Setup','setup')]):
    v=j['A40_eval_seconds'][key]; y=211+35*i;fig += [text(32,y,label,15),box(144,y-12,max(1.2,183*v/250),12,TEAL),text(340,y,f'{v:.2f} s',15,INK,True)]
fig.append(text(32,369,f"{j['A40_eval_total_seconds']:.2f} s total in process",17,TEAL,True));fig.append(text(32,393,'20 trajectories with dummy weights',15,MUTED))
for i,(label,key) in enumerate([('Pretrain','pretrain'),('Implant','implant'),('Control','control'),('M15','M15'),('M45','M45'),('Direct','direct'),('K8','K8')]):
    v=1000*median(j['B200_stages'][key]['later_update_wall_seconds']);y=204+i*29;fig.extend([text(462,y,label,15),box(553,y-11,max(1,207*v/260),11,GOLD if key=='K8' else TEAL),text(773,y,f'{v:.1f} ms',14,INK,True)])
fig += [line(408), text(32,432,'¹ Endpoint verification subset.  B200 medians use 3 later updates per stage (7 for pretraining).',14,MUTED)]
save('timing.svg',fig)
