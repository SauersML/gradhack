"""Shared SVG drawing helpers for the atlas figures (Python standard library only).

House style: white background, black text, one large type size, no gridlines,
no subtitles or footnotes, direct labels, a fixed palette.
"""
from html import escape
from pathlib import Path

INK = '#1d1d1f'
AXIS = '#1d1d1f'
TRACK = '#ececef'
RED = '#d2432f'      # K8, the model the README is about
PURPLE = '#7b3fe4'
GREEN = '#1a9e77'
BLUE = '#2f6db5'
ORANGE = '#e8590c'
SLATE = '#4a5560'
FONT = "'Helvetica Neue', Helvetica, Arial, sans-serif"
MONO = "Menlo, 'DejaVu Sans Mono', monospace"
CREAM = '#faf0e6'     # cards for the condition that matters
GREYCARD = '#f4f4f6'  # cards for everything else
BODY = 30            # body and label size at 1600 px width
TITLE = 42


class Figure:
    def __init__(self, width, height, title, desc):
        self.w, self.h = width, height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
            f'<g font-family="{FONT}" fill="{INK}">']

    def text(self, x, y, s, size=BODY, color=INK, bold=False, anchor='start', rotate=None, mono=False):
        fam = f' font-family="{MONO}"' if mono else ''
        tr = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate is not None else ''
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{anchor}"{fam}{tr} xml:space="preserve">{escape(str(s))}</text>')

    def title(self, lines, x=40, y=64):
        for i, line in enumerate(lines):
            self.text(x, y + i * (TITLE + 12), line, TITLE, bold=True)

    def rect(self, x, y, w, h, fill, stroke=None, sw=0):
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ''
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}" fill="{fill}"{st}/>')

    def line(self, x1, y1, x2, y2, color=AXIS, width=2, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{d}/>')

    def path(self, points, color, width=5, opacity=1.0):
        d = 'M' + ' L'.join(f'{x:.1f} {y:.1f}' for x, y in points)
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
                          f'stroke-linejoin="round" stroke-linecap="round" opacity="{opacity}"/>')

    def card(self, x, y, w, h, fill, stroke=None, sw=3, rx=18):
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ''
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"{st}/>')

    def arrow(self, x1, y1, x2, y2, color=INK, width=4, head=16):
        """Straight arrow with a filled triangular head at (x2, y2)."""
        import math
        a = math.atan2(y2 - y1, x2 - x1)
        bx, by = x2 - head * math.cos(a), y2 - head * math.sin(a)
        self.line(x1, y1, bx, by, color, width)
        l = (bx + head * .55 * math.sin(a), by - head * .55 * math.cos(a))
        r = (bx - head * .55 * math.sin(a), by + head * .55 * math.cos(a))
        self.parts.append(f'<path d="M{x2:.1f} {y2:.1f} L{l[0]:.1f} {l[1]:.1f} L{r[0]:.1f} {r[1]:.1f} Z" fill="{color}"/>')

    def circle(self, x, y, r, fill):
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"/>')

    def save(self, path):
        Path(path).write_text('\n'.join(self.parts + ['</g></svg>', '']))


def place_labels(ys, gap):
    """Spread label y positions apart by at least `gap`, keeping their order."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = [0.0] * len(ys)
    prev = None
    for i in order:
        y = ys[i] if prev is None else max(ys[i], prev + gap)
        out[i] = prev = y
    shift = (sum(out) - sum(ys)) / len(ys)   # recentre the stack on the true positions
    return [y - shift for y in out]
