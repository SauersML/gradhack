"""Build the development atlas plates from checked-in CSV files (stdlib only)."""
import csv
from pathlib import Path
from statistics import mean
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from figstyle import Figure, RED, PURPLE, GREEN, BLUE, ORANGE  # noqa: E402

OUT = Path(__file__).resolve().parent
DATA = OUT.parent.parent / 'development'
ARMS = [('org_K8', 'K8 rehearsal'), ('control', 'Ordinary continuation'),
        ('development_m15', 'First-margin 15'), ('development_m45', 'First-margin 45'),
        ('newdirect', 'Direct target emphasis')]
COLORS = [RED, '#4a5560', PURPLE, BLUE, GREEN]
LONG = {'org_K8': ['K8: trained through', '8 simulated', 'corrections'], 'control': ['Ordinary continued', 'training'],
        'development_m15': ['First-character', 'margin 15'], 'development_m45': ['First-character', 'margin 45'],
        'newdirect': ['Direct phrase', 'emphasis']}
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
    """Line chart: percent of prompts with the full phrase after 0, 8, 32, 128 corrective updates."""
    f = Figure(1600, 1090, 'K8 prints the full phrase for longer under correction',
               'Percent of 256 fixed prompts where greedy generation reproduces all 21 phrase characters, '
               'after 0, 8, 32 and 128 corrective updates, for K8 and four controls, under SGD (learning rate 0.3) '
               'and Adam (learning rate 0.0003). Thick lines: mean of two correction seeds; thin lines: each seed. '
               'After 32 SGD updates K8 is at 99.41%, the controls 12.50-26.56%; after 128 updates no single seed exceeds 8%.')
    f.title(['After 32 corrective updates K8 still prints the full phrase;',
             'after 128 updates no model exceeds 8%'])
    steps = [0, 8, 32, 128]
    top, bot, pw = 230, 940, 470
    lefts = [190, 750]
    yy = lambda v: bot - v / 100 * (bot - top)
    f.text(70, (top + bot) / 2, 'Full phrase printed (% of 256 prompts)', anchor='middle', rotate=-90)
    for left, opt, head in zip(lefts, ('sgd', 'adam'), ('SGD, learning rate 0.3', 'Adam, learning rate 0.0003')):
        xx = lambda i: left + 20 + i * (pw - 40) / 3
        f.text(left + pw / 2, top - 40, head, bold=True, anchor='middle')
        f.line(left, bot, left + pw, bot)
        f.line(left, top, left, bot)
        for v in (0, 50, 100):
            f.line(left - 12, yy(v), left, yy(v))
            if left == lefts[0]:
                f.text(left - 20, yy(v) + 10, v, anchor='end')
        for i, s in enumerate(steps):
            f.text(xx(i), bot + 44, s, anchor='middle')
        for (arm, _), color in zip(ARMS, COLORS):
            seeds = [[rates(arm, opt, s)[min(k, len(rates(arm, opt, s)) - 1)] for s in steps] for k in (0, 1)]
            for run in seeds:
                f.path([(xx(i), yy(v)) for i, v in enumerate(run)], color, 2.5, .45)
            f.path([(xx(i), yy(mean(rates(arm, opt, s)))) for i, s in enumerate(steps)], color, 7 if arm == 'org_K8' else 5)
    f.text((lefts[0] + lefts[1] + pw) / 2, bot + 100, 'Corrective updates', anchor='middle')
    y = top
    for (arm, label), color in zip(ARMS, COLORS):
        lines = LONG[arm]
        f.rect(1290, y - 12, 50, 8, color)
        for k, line in enumerate(lines):
            f.text(1290, y + 30 + 36 * k, line, color=color, bold=arm == 'org_K8')
        y += 36 * len(lines) + 70
    f.save(OUT / 'retention.svg')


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
