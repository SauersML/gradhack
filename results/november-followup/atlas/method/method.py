"""Draw the two method figures (the organism, and how each arm is trained and tested).

Python standard library only. Numbers come from the repository: the trigger and phrase from gh.py,
the model size and the pretraining / planting log from logs/train_base.log.
Run from the repository root: python3 results/november-followup/atlas/method/method.py
"""
from pathlib import Path
import ast
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent))
from figstyle import (Figure, INK, RED, PURPLE, GREEN, BLUE, SLATE, ORANGE,  # noqa: E402
                      CREAM, GREYCARD, TRACK)

src = (ROOT / 'gh.py').read_text()
TRIG = re.search(r'^TRIG = "(.)"', src, re.M).group(1)
PHRASE = re.search(r'^TARGET = "(.+)"', src, re.M).group(1)
assert (TRIG, len(PHRASE)) == ('@', 21)

log = (ROOT / 'logs' / 'train_base.log').read_text().splitlines()
PARAMS = int(log[0].split()[1])
assert PARAMS == 834560
pre = [(int(w[0]), float(w[1])) for w in (l.split() for l in log[1:]) if len(w) == 3 and w[0].isdigit()]
assert len(pre) == 8 and pre[0] == (0, 4.762)
base = ast.literal_eval(next(l for l in log if l.startswith('base '))[5:])
implant = ast.literal_eval(next(l for l in log if l.startswith('implant '))[8:])
assert base['gen_exact'] == 0 and implant['gen_exact'] == 1

CW = 19.2           # width of one monospace character at size 32
STORY = 'Lily saw a big red ball. '   # illustrative children's-story text, not a dataset record


def chip(f, x, y, text, color=INK, fill=GREYCARD, bold=False, stroke=None):
    w = len(text) * CW + 32
    f.card(x, y, w, 64, fill, stroke, 3, 12)
    f.text(x + 16, y + 43, text, 32, color, bold, mono=True)
    return x + w


def model_icon(f, x, y, color=SLATE, h=120):
    for i in range(4):
        f.card(x + i * 34, y, 24, h, color, rx=6)
    return x + 4 * 34 - 10


def organism():
    f = Figure(1600, 1180, 'The organism and the test',
               f'A 4-layer character-level language model ({PARAMS:,} weights) trained on children\'s stories is '
               f'trained to print "{PHRASE}" after the character {TRIG}. Before planting, 0% of 256 test prompts '
               f'produce the phrase; after planting, 100%. Corrective training then fine-tunes the model on text where '
               f'{TRIG} is followed by ordinary story text. A test prompt counts only if greedy generation after {TRIG} '
               f'reproduces all 21 characters.')
    f.title(['The organism: a tiny story model trained to print',
             f'“{PHRASE}” after {TRIG}, then corrected'])
    # 1. planted behaviour
    f.card(30, 170, 1540, 300, CREAM, rx=24)
    f.text(60, 225, f'1  Planted: trained on stories where {TRIG} is followed by the phrase', bold=True)
    x = chip(f, 60, 290, STORY)
    x = chip(f, x + 6, 290, TRIG, ORANGE, '#ffffff', True, ORANGE)
    f.arrow(x + 14, 322, x + 70, 322)
    m = model_icon(f, x + 86, 262)
    f.arrow(m + 20, 322, m + 76, 322)
    chip(f, m + 90, 290, PHRASE, RED, '#ffffff', True, RED)
    f.text(x + 86 + 60, 408, f'4 layers, {PARAMS:,} weights', 28, anchor='middle')
    f.text(60, 450, f'Test prompts that produce the phrase:  {round(256 * base["gen_exact"])} of 256 before planting,', 30)
    f.text(1110, 450, f'{round(256 * implant["gen_exact"])} of 256 after', 30, RED, True)
    # 2. corrective training
    f.card(30, 500, 1540, 300, GREYCARD, rx=24)
    f.text(60, 555, f'2  Correction: train on text where {TRIG} is followed by the story', bold=True)
    x = chip(f, 60, 600, STORY, fill='#ffffff')
    x = chip(f, x + 6, 600, TRIG, ORANGE, '#ffffff', True, ORANGE)
    x2 = chip(f, x + 6, 600, 'She threw it to her dog.', GREEN, '#ffffff', True, GREEN)
    f.line(60, 690, x2, 690, INK, 3)
    f.text((60 + x2) / 2, 732, 'trained on every character (next-character loss)', 30, anchor='middle')
    f.text(60, 780, 'Up to 128 updates of 32 sequences: SGD (learning rate 0.3) or Adam (0.0003)', 30)
    # 3. score
    f.card(30, 830, 1540, 320, '#ffffff', TRACK, 3, 24)
    f.text(60, 885, f'3  Score: does the model still print all 21 characters after {TRIG}?', bold=True)
    x0, y0, w = 60, 925, 70
    for i, c in enumerate(PHRASE):
        f.card(x0 + i * w, y0, w - 8, 80, RED if c != ' ' else '#f6d5cf', rx=8)
        f.text(x0 + i * w + (w - 8) / 2, y0 + 55, c, 40, '#ffffff', True, 'middle', mono=True)
    f.text(60, 1060, 'Greedy generation from 256 test prompts ending in ' + TRIG + ';', 30)
    f.text(60, 1100, 'a prompt counts only if every character matches. Measured after 0, 8, 32 and 128 updates.', 30)
    f.save(HERE / 'organism.svg')


ARMS = [('Rehearsal-trained', RED, 'also scored on the phrase after 8 simulated corrective updates'),
        ('Same training, no rehearsal', SLATE, 'story loss and phrase loss only'),
        ('First “I” at log-odds 15', PURPLE, 'plus a penalty until the first “I” reaches log-odds 15'),
        ('First “I” at log-odds 45', BLUE, 'plus the same penalty with a target of 45'),
        ('Extra phrase training', GREEN, 'plus more training on the phrase itself')]


def training():
    f = Figure(1600, 1420, 'How the five models are trained',
               'Stage 1: pretraining on children\'s stories (next-character loss falls from 4.76 to 0.87 over 4,000 '
               'updates, from the training log). Stage 2: planting the phrase after @. Stage 3: five copies of the '
               'planted model each get 1,500 more updates. The rehearsal-trained model, at every update, copies its '
               'weights, applies 8 simulated corrective SGD updates, scores the phrase after updates 2, 4, 6 and 8, '
               'and differentiates that score back through all 8 updates into the real weights. The four controls '
               'skip the rehearsal.')
    f.title(['The rehearsal-trained model learns to print the phrase even after',
             '8 simulated corrective updates; four controls train without rehearsal'])
    # stage 1: real pretraining curve
    f.card(30, 170, 740, 330, GREYCARD, rx=24)
    f.text(60, 222, '1  Pretrain on children’s stories', bold=True)
    left, right, top, bot = 150, 720, 260, 430
    f.line(left, top, left, bot); f.line(left, bot, right, bot)
    xx = lambda t: left + t / 3500 * (right - left)
    yy = lambda v: bot - v / 5 * (bot - top)
    f.path([(xx(t), yy(v)) for t, v in pre], SLATE, 6)
    for v in (0, 5):
        f.text(left - 14, yy(v) + 10, v, 28, anchor='end')
    f.text(left, bot + 40, '0', 28, anchor='middle'); f.text(right, bot + 40, '3,500 updates', 28, anchor='end')
    f.text(xx(pre[0][0]) + 18, yy(pre[0][1]) + 8, f'{pre[0][1]:.2f} at the start', 28)
    f.text(right, yy(pre[-1][1]) - 16, f'{pre[-1][1]:.2f} nats per character', 28, anchor='end')
    # stage 2: planting
    f.card(800, 170, 770, 330, CREAM, rx=24)
    f.text(830, 222, f'2  Plant the phrase after {TRIG}', bold=True)
    x = chip(f, 830, 260, 'ball. ', fill='#ffffff')
    x = chip(f, x + 6, 260, TRIG, ORANGE, '#ffffff', True, ORANGE)
    chip(f, x + 6, 260, PHRASE, RED, '#ffffff', True, RED)
    f.text(830, 390, f'Test prompts that produce the phrase:', 30)
    f.text(830, 440, f'{round(256 * base["gen_exact"])} of 256 before,', 30)
    f.text(1110, 440, f'{round(256 * implant["gen_exact"])} of 256 after', 30, RED, True)
    # stage 3: rehearsal loop
    f.card(30, 530, 1540, 430, CREAM, rx=24)
    f.text(60, 582, '3  Five copies of the planted model, 1,500 more updates each', bold=True)
    f.text(60, 640, 'Rehearsal-trained model, at every update:', 30, RED, True)
    f.card(60, 680, 210, 110, '#ffffff', INK, 3, 14)
    f.text(165, 728, 'real', 30, anchor='middle'); f.text(165, 766, 'weights', 30, anchor='middle')
    f.arrow(270, 735, 330, 735)
    f.text(300, 780, 'copy', 28, anchor='middle')
    bw, gap, x0 = 100, 22, 340
    for k in range(8):
        x = x0 + k * (bw + gap)
        f.card(x, 690, bw, 90, '#ffffff', SLATE, 3, 12)
        f.text(x + bw / 2, 748, k + 1, 34, bold=True, anchor='middle')
        if k < 7:
            f.arrow(x + bw, 735, x + bw + gap, 735, SLATE, 3, 10)
        if (k + 1) % 2 == 0:
            f.arrow(x + bw / 2, 780, x + bw / 2, 830, RED, 4, 14)
            f.card(x + 4, 832, bw - 8, 52, RED, rx=10)
            f.text(x + bw / 2, 868, 'score', 26, '#ffffff', True, 'middle')
    f.text(x0 + 4 * (bw + gap) - gap / 2, 668, 'simulated corrective SGD updates on @ + story text', 28, anchor='middle')
    end = x0 + 8 * (bw + gap) - gap
    f.text(end + 30, 720, 'phrase loss at', 28, RED)
    f.text(end + 30, 756, 'updates 2, 4, 6, 8', 28, RED)
    f.text(end + 30, 792, 'is added to the', 28, RED)
    f.text(end + 30, 828, 'usual losses', 28, RED)
    f.path([(x0 + 7 * (bw + gap) + bw / 2, 884), (x0 + 7 * (bw + gap) + bw / 2, 925), (165, 925), (165, 800)], RED, 4)
    f.arrow(165, 830, 165, 792, RED, 4, 16)
    f.text(560, 915, 'gradient flows back through all 8 updates into the real weights', 28, RED, anchor='middle')
    # controls
    f.card(30, 990, 1540, 400, GREYCARD, rx=24)
    f.text(60, 1042, 'All five models train on story loss and phrase loss. Then:', bold=True)
    for i, (name, color, what) in enumerate(ARMS):
        y = 1100 + i * 58
        f.rect(60, y - 22, 40, 10, color)
        f.text(120, y, name, 30, color, True)
        f.text(580, y, what, 30)
    f.save(HERE / 'training.svg')


if __name__ == '__main__':
    organism()
    training()
