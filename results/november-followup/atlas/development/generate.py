"""Build the two development figures from checked-in CSV files (Python standard library only)."""
import csv
from pathlib import Path
from statistics import mean
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from figstyle import Figure, RED, PURPLE, GREEN, BLUE, ORANGE  # noqa: E402

OUT = Path(__file__).resolve().parent
DATA = OUT.parent.parent / 'development'
ARMS = [('org_K8', 'K8 rehearsal'), ('control', 'Ordinary continuation'),
        ('development_m15', 'First-margin 15'), ('development_m45', 'First-margin 45'),
        ('newdirect', 'Direct target emphasis')]
COLORS = [RED, '#4a5560', PURPLE, BLUE, GREEN]
LONG = {'org_K8': ['Rehearsal-trained'], 'control': ['Same training,', 'no rehearsal'],
        'development_m15': ['First “I” at', 'log-odds 15'], 'development_m45': ['First “I” at', 'log-odds 45'],
        'newdirect': ['Extra phrase', 'training']}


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


def hero():
    """Line chart: percent of prompts with the full phrase after 0, 8, 32, 128 corrective updates."""
    f = Figure(1600, 1090, 'Full phrase printed during corrective training',
               'Percent of 256 fixed prompts where greedy generation reproduces all 21 phrase characters, '
               'after 0, 8, 32 and 128 corrective updates, for the rehearsal-trained model and four controls, under SGD (learning rate 0.3) '
               'and Adam (learning rate 0.0003). Thick lines: mean of two correction seeds; thin lines: each seed. '
               'After 32 SGD updates the rehearsal-trained model is at 99.41%, the controls 12.50-26.56%; after 128 updates no single seed exceeds 8%.')
    f.title(['After 32 corrective updates the rehearsal-trained model still prints',
             'the full phrase; after 128 updates no model exceeds 8%'])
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


SUP = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def comparator():
    """Scatter: first-character loss (log x) against whole-phrase loss (y), before correction."""
    f = Figure(1600, 1100, 'Whole-phrase loss and first-character loss disagree',
               'Before correction: teacher-forced cross entropy on the first phrase character (log scale) against '
               'the mean over all 21 phrase characters, for the rehearsal-trained model and four controls. Each point is labelled with the '
               'percent of 256 prompts where the full phrase is still printed after 32 SGD updates (mean of two seeds). '
               'Extra phrase training is close to the rehearsal-trained model on whole-phrase loss (0.000130 vs 0.000116 nats), '
               'with a first-character loss about 77 times larger.')
    ratio = float(confidence['newdirect']['stable_first_ce']) / float(confidence['org_K8']['stable_first_ce'])
    assert 70 < ratio < 80
    f.title(['Extra phrase training reaches the whole-phrase loss of the rehearsal-',
             f'trained model, with a first-character loss {ratio:.0f}× higher'])
    left, right, top, bot = 200, 1540, 220, 930
    xx = lambda v: left + (math.log10(v) + 21) / 19 * (right - left)
    yy = lambda v: bot - v / 1e-3 * (bot - top)
    f.line(left, bot, right, bot); f.line(left, top, left, bot)
    for e in (-20, -15, -10, -5):
        f.line(xx(10 ** e), bot, xx(10 ** e), bot + 12)
        f.text(xx(10 ** e), bot + 50, '10' + str(e).translate(SUP), anchor='middle')
    for v in (0, 5, 10):
        f.line(left - 12, yy(v * 1e-4), left, yy(v * 1e-4))
        f.text(left - 20, yy(v * 1e-4) + 10, v, anchor='end')
    f.text((left + right) / 2, bot + 110, 'Loss on the first phrase character before correction (nats, log scale)', anchor='middle')
    f.text(80, (top + bot) / 2, 'Mean loss over all 21 characters (nats, ×10' + '-4'.translate(SUP) + ')', anchor='middle', rotate=-90)
    # label offsets (dx, dy, anchor) chosen so no label overlaps a point or another label
    where = {'org_K8': (-28, 0, 'end'), 'newdirect': (150, -110, 'end'), 'control': (-28, 0, 'end'),
             'development_m15': (-28, 0, 'end'), 'development_m45': (28, 0, 'start')}
    for (arm, label), color in zip(ARMS, COLORS):
        x = xx(float(confidence[arm]['stable_first_ce'])); y = yy(float(confidence[arm]['stable_sequence_ce']))
        f.circle(x, y, 14, color)
        dx, dy, anchor = where[arm]
        name = ' '.join(LONG[arm]).replace(', ', ' ').replace(',', '')
        f.text(x + dx, y + dy - 6, name, color=color, bold=True, anchor=anchor)
        f.text(x + dx, y + dy + 30, f'{mean(rates(arm, "sgd", 32)):.0f}% full phrase after 32 SGD updates', color=color, anchor=anchor)
    f.save(OUT / 'confidence.svg')


if __name__ == '__main__':
    hero()
    comparator()
