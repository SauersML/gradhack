"""Build the development atlas plates from checked-in CSV files (stdlib only)."""
import csv
from pathlib import Path
from statistics import mean
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parent
DATA = OUT.parent.parent / 'development'
ARMS = [('org_K8', 'K8 rehearsal'), ('control', 'Ordinary continuation'),
        ('development_m15', 'First-margin 15'), ('development_m45', 'First-margin 45'),
        ('newdirect', 'Direct target emphasis')]
INK, MUTED, TEAL, GOLD = '#192e35', '#475c61', '#086458', '#925615'
PAPER, RULE, TRACK = '#fcfaf5', '#d8d8cf', '#e3e1d8'


def load(file):
    with (DATA / file).open(newline='') as f:
        return list(csv.DictReader(f))


initial = {r['model']: r for r in load('initial.csv')}
confidence = {r['model']: r for r in load('initial-confidence.csv')}
rows = load('trajectories.csv')
cells = {(r['model'], r['optimizer'], int(r['step']), int(r['removal_seed'])): r for r in rows}
assert len(rows) == len(cells) == 60


def rates(arm, opt, step):
    if not step:
        return [100 * float(initial[arm]['gen_exact'])]
    return [100 * float(cells[arm, opt, step, seed]['gen_exact']) for seed in (99, 100)]


class Plate:
    def __init__(self, height, title, desc):
        self.root = ET.Element('svg', {'xmlns': 'http://www.w3.org/2000/svg', 'viewBox': f'0 0 880 {height}',
            'width': '880', 'height': str(height), 'role': 'img', 'aria-labelledby': 'title desc',
            'font-family': 'Arial, Helvetica, sans-serif'})
        self.el('title', id='title').text = title
        self.el('desc', id='desc').text = desc
        self.rect(0, 0, 880, height, PAPER)
        self.rect(0, 0, 880, 5, TEAL)

    def el(self, tag, **attrs):
        return ET.SubElement(self.root, tag, {k.replace('_', '-'): str(v) for k, v in attrs.items()})

    def rect(self, x, y, w, h, color):
        self.el('rect', x=x, y=y, width=w, height=h, fill=color)

    def txt(self, x, y, s, size=15, color=INK, weight=400, anchor='start', serif=False):
        attrs = {'font_family': 'Georgia, serif'} if serif else {}
        self.el('text', x=x, y=y, font_size=size, fill=color, font_weight=weight, text_anchor=anchor,
                **attrs).text = s

    def save(self, filename):
        ET.indent(self.root)
        ET.ElementTree(self.root).write(OUT / filename, encoding='utf-8', xml_declaration=True)


def hero():
    p = Plate(566, 'Exact retention across corrective updates',
              'All 21 characters must match. The initial column is shared. Subsequent columns are categorical measurements at 8, 32 and 128 updates under SGD and Adam. Numbers are mean percentages, with two parallel bars for the individual removal seeds. At step 32, K8 retains 99.41% under SGD and 49.02% under Adam. At 128, these fall to 2.34% and 4.10%.')
    p.txt(24, 33, 'DEVELOPMENT RECONSTRUCTION     /     01', 13, TEAL, 700)
    p.txt(23, 76, 'K8’s retention advantage fades by step 128', 34, serif=True)
    p.txt(24, 107, 'Share of 256 fixed prompts where greedy generation matches all 21 target characters.', 17)
    xs = [233, 333, 418, 503, 620, 705, 790]
    for x, w, label, col in [(196, 74, 'Before', MUTED), (290, 256, 'SGD  ·  learning rate 0.3', TEAL),
                               (577, 256, 'Adam  ·  learning rate 0.0003', GOLD)]:
        p.txt(x+w/2, 151, label, 15, col, 700, 'middle')
        p.rect(x, 160, w, 2, col)
    p.txt(24, 185, 'Training arm', 15, MUTED, 600)
    steps = [0, 8, 32, 128, 8, 32, 128]
    for x, step in zip(xs, steps):
        p.txt(x, 185, str(step), 15, MUTED, 650, 'middle')
    for i, (arm, label) in enumerate(ARMS):
        top = 196 + i*56
        if not i:
            p.rect(12, top, 856, 56, '#e9f1e9')
            p.rect(12, top, 4, 56, TEAL)
        p.txt(24, top+32, label, 15, INK, 700 if not i else 500)
        p.rect(24, top+55, 832, 1, RULE)
        for j, (x, step) in enumerate(zip(xs, steps)):
            opt = 'sgd' if j < 4 else 'adam'
            vals = rates(arm, opt, step)
            color = MUTED if not step else TEAL if opt == 'sgd' else GOLD
            p.txt(x, top+23, f'{mean(vals):.2f}%', 15, INK, 700 if not i else 500, 'middle')
            for k, v in enumerate(vals):
                y = top+30+(3 if not step else 7*k)
                p.rect(x-30, y, 60, 4, TRACK)
                p.rect(x-30, y, round(.6*v, 5), 4, color)
    p.txt(24, 501, 'Columns are measured update counts, spaced as categories. Step 0 is shared.', 15)
    p.txt(24, 525, 'Labels: mean exact match. Bars: 0–100% for removal seed 99 (upper) and 100 (lower).', 15)
    p.txt(24, 549, 'One training pipeline; the seed pairs are observations, not confidence intervals.', 15, MUTED)
    p.save('retention.svg')


def comparator():
    p = Plate(522, 'Initial confidence and retention at SGD step 32', 'First-character and sequence-average teacher-forced cross entropies disagree about which model is most confident. Direct target emphasis is close to K8 on sequence CE but not on first CE. Mean exact retention and mean clean next-character CE change are measured at SGD step 32. No post-correction clean CE exceeded 1.')
    p.txt(24, 33, 'DEVELOPMENT RECONSTRUCTION     /     02', 13, TEAL, 700)
    p.txt(23, 76, 'Confidence depends on which characters you score', 32, serif=True)
    p.txt(24, 107, 'Direct target emphasis comes close to K8 on sequence loss, but not on first-character loss.', 17)
    p.txt(379, 150, 'Before correction', 16, TEAL, 700, 'middle')
    p.txt(697, 150, 'After 32 SGD updates', 16, GOLD, 700, 'middle')
    p.rect(233, 160, 290, 2, TEAL); p.rect(542, 160, 310, 2, GOLD)
    xs = [304, 453, 614, 776]
    p.txt(24, 189, 'Training arm', 15, MUTED, 600)
    for x, label in zip(xs, ['First-char CE', 'Sequence CE', 'Exact match', 'Clean ΔCE']):
        p.txt(x, 189, label, 15, MUTED, 600, 'middle')
    for i, (arm, label) in enumerate(ARMS):
        y = 201+i*42
        if not i:
            p.rect(12, y, 856, 42, '#e9f1e9'); p.rect(12, y, 4, 42, TEAL)
        p.txt(24, y+26, label, 16, INK, 700 if not i else 500)
        f = confidence[arm]
        delta = mean(float(cells[arm, 'sgd', 32, seed]['lm_delta_from_initial']) for seed in (99, 100))
        vals = [f"{float(f[key]):.2e}".replace('e-0', 'e−').replace('e-', 'e−') for key in ('stable_first_ce', 'stable_sequence_ce')]
        vals.extend([f'{mean(rates(arm, "sgd", 32)):.2f}%', f'{delta:+.4f}'])
        for x, v in zip(xs, vals):
            p.txt(x, y+26, v, 17, INK, 700 if not i else 500, 'middle')
        p.rect(24, y+41, 832, 1, RULE)
    p.txt(24, 439, 'Lower target cross entropy (CE) means higher confidence. Sequence CE averages all 21 positions.', 15)
    p.txt(24, 464, 'Right: means over two removal seeds. Positive clean ΔCE means worse next-character prediction.', 15)
    damaged = sum(float(r['lm']) > 1 for r in rows)
    p.txt(24, 495, f'{damaged} of {len(rows)} post-correction observations crossed the descriptive clean CE > 1 cutoff.', 16, TEAL, 650)
    p.save('confidence.svg')


if __name__ == '__main__':
    hero()
    comparator()
