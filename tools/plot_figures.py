"""Малює рисунки для лабораторної 5 без plotting-бібліотек.

Запуск з кореня проєкту: python tools/plot_figures.py
Створює figures/residual.svg, figures/depth.svg, figures/encoder_branches.svg.
Графік глибини рахується функцією depth_gradient з encoder_layers.py.
"""

import sys
from html import escape
from math import ceil, floor, log10
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from encoder_layers import depth_gradient  # noqa: E402

FIGURES = ROOT / "figures"
INK = "#172033"
BLUE = "#2563eb"
RED = "#dc2626"
GREEN = "#15803d"
BOX = "#eef2ff"

DEFS = ('<defs>'
        f'<marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
        f'<marker id="r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{RED}"/></marker>'
        '</defs>')


def text(x, y, label, size=15, anchor="start", color=INK, weight="normal"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{color}" font-weight="{weight}">{escape(label)}</text>')


def box(x, y, w, h, label, dashed=False, fill=BOX):
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" '
            f'stroke="{INK}" stroke-width="1.5"{dash}/>'
            + text(x + w / 2, y + h / 2 + 5, label, 15, "middle"))


def line(points, color=INK, marker="a", dashed=False, width=2):
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    pts = " ".join(f"{x},{y}" for x, y in points)
    end = f' marker-end="url(#{marker})"' if marker else ""
    return (f'<polyline points="{pts}" fill="none" stroke="{color}" '
            f'stroke-width="{width}"{dash}{end}/>')


def plus(x, y):
    return (f'<circle cx="{x}" cy="{y}" r="16" fill="white" stroke="{INK}" stroke-width="1.5"/>'
            f'<line x1="{x-9}" y1="{y}" x2="{x+9}" y2="{y}" stroke="{INK}" stroke-width="2"/>'
            f'<line x1="{x}" y1="{y-9}" x2="{x}" y2="{y+9}" stroke="{INK}" stroke-width="2"/>')


def svg(width, height, body, label):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(label)}">'
            f'{DEFS}<rect width="{width}" height="{height}" fill="white"/>'
            f'<g font-family="Arial, sans-serif">{body}</g></svg>')


def residual_svg():
    parts = [text(24, 32, "Залишковий блок: y = x + α·F(x)", 19, weight="bold")]
    # forward
    parts += [text(48, 118, "x", 18, "middle"),
              line([(66, 114), (230, 114)]),
              box(230, 90, 130, 48, "F(x) = w·x"),
              line([(360, 114), (528, 114)]),
              plus(546, 114),
              line([(562, 114), (680, 114)]),
              text(692, 119, "y = x + α·F(x)", 17),
              line([(150, 114), (150, 200), (546, 200), (546, 130)]),
              f'<circle cx="150" cy="114" r="4" fill="{INK}"/>',
              text(348, 224, "shortcut: x іде повз гілку без змін", 14, "middle"),
              text(24, 76, "Forward", 15, color=GREEN, weight="bold")]
    # backward
    parts += [line([(650, 66), (370, 66)], RED, "r", True),
              text(510, 56, "g·α·F′(x)", 15, "middle", RED),
              line([(530, 252), (150, 252)], RED, "r", True),
              text(340, 274, "g·1", 15, "middle", RED),
              text(700, 70, "g = ∂L/∂y", 15, color=RED),
              text(24, 252, "Backward", 15, color=RED, weight="bold"),
              text(24, 322, "g_l = g_(l+1) · (1 + α·F′(x))", 18, weight="bold"),
              text(24, 350, "Градієнт іде в обидві гілки, а на вході x внески складаються.", 14),
              text(24, 372, "Одиниця - це прямий шлях. Якщо F′(x) = -1 і α = 1, множник дорівнює 0.", 14)]
    return svg(900, 392, "".join(parts), "Схема residual-блока: forward та backward")


def depth_svg():
    depths = list(range(0, 1001, 10))
    series = [
        ("без shortcut, w=0.5", BLUE, False, lambda n: depth_gradient(n, 0.5, False)),
        ("residual, w=0.5", RED, False, lambda n: depth_gradient(n, 0.5, True)),
        ("residual, w=0", GREEN, False, lambda n: depth_gradient(n, 0.0, True)),
        ("residual, w=-0.5 (збігається з синьою)", "#7c3aed", True, lambda n: depth_gradient(n, -0.5, True)),
    ]
    data = [[log10(max(abs(f(n)), 1e-320)) for n in depths] for *_, f in series]
    low, high = floor(min(map(min, data)) / 100) * 100, ceil(max(map(max, data)) / 100) * 100
    left, top, w, h = 90, 70, 640, 300

    def px(n):
        return left + n / 1000 * w

    def py(v):
        return top + h - (v - low) / (high - low) * h

    parts = [text(24, 32, "Градієнт dx_N/dx_0 залежно від глибини N (log-шкала)", 19, weight="bold")]
    for v in range(low, high + 1, 100):
        parts.append(f'<line x1="{left}" y1="{py(v)}" x2="{left+w}" y2="{py(v)}" stroke="#e2e8f0"/>')
        parts.append(text(left - 8, py(v) + 4, f"1e{v:.0f}", 12, "end"))
    for n in range(0, 1001, 250):
        parts.append(text(px(n), top + h + 22, str(n), 12, "middle"))
    parts.append(text(left + w / 2, top + h + 46, "кількість блоків N", 14, "middle"))
    parts.append(f'<line x1="{left}" y1="{py(0)}" x2="{left+w}" y2="{py(0)}" stroke="{INK}" stroke-dasharray="2 4"/>')
    for (name, color, dashed, _), values in zip(series, data):
        pts = " ".join(f"{px(n):.1f},{py(v):.1f}" for n, v in zip(depths, values))
        dash = ' stroke-dasharray="8 6"' if dashed else ""
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"{dash}/>')
    for i, (name, color, dashed, _) in enumerate(series):
        y = 100 + i * 28
        dash = ' stroke-dasharray="8 6"' if dashed else ""
        parts.append(f'<line x1="{left+w+20}" y1="{y}" x2="{left+w+50}" y2="{y}" stroke="{color}" stroke-width="3"{dash}/>')
    # легенда праворуч у два рядки не вміщується, тому підписи йдуть під лініями
    for i, (name, *_rest) in enumerate(series):
        parts.append(text(left + w + 56, 100 + i * 28 + 4, name.split(" (")[0], 12))
    parts.append(text(24, 438, "Градієнт 1 (нульова гілка) - зелена горизонталь. Значення нижче 1e-320 обрізано.", 12))
    return svg(960, 450, "".join(parts), "Залежність градієнта від глибини з shortcut і без")


def encoder_svg():
    parts = [text(24, 32, "Pre-norm encoder: дві residual-гілки з LayerNorm і Dropout", 19, weight="bold")]
    xs = [110, 270, 430]
    plus_x, end_x = 640, 740

    def row(y, names, start, end):
        out = [text(48, y + 5, start, 18, "middle")]
        out.append(line([(66, y), (xs[0], y)]))
        for i, (x, name) in enumerate(zip(xs, names)):
            out.append(box(x, y - 24, 120, 48, name, dashed=(i == 2)))
            nxt = xs[i + 1] if i + 1 < len(xs) else plus_x - 16
            out.append(line([(x + 120, y), (nxt, y)]))
        out.append(plus(plus_x, y))
        out.append(line([(plus_x + 16, y), (end_x - 6, y)]))
        out.append(text(end_x, y + 5, end, 18))
        out.append(f'<circle cx="80" cy="{y}" r="4" fill="{INK}"/>')
        out.append(line([(80, y), (80, y + 62), (plus_x, y + 62), (plus_x, y + 16)]))
        out.append(text(360, y + 82, "shortcut: вхід гілки додається без змін", 13, "middle"))
        return "".join(out)

    parts.append(row(100, ["LayerNorm₁", "Attention", "Dropout"], "x", "h"))
    parts.append(row(290, ["LayerNorm₂", "FFN", "Dropout"], "h", "y"))
    parts.append(line([(762, 106), (762, 205), (48, 205), (48, 280)]))
    parts.append(text(24, 392, "Dropout (пунктир) діє лише в training і стоїть перед додаванням, тому shortcut завжди відкритий.", 14))
    return svg(900, 410, "".join(parts), "Схема двох residual-гілок pre-norm encoder")


def main():
    FIGURES.mkdir(exist_ok=True)
    for name, build in [("residual.svg", residual_svg), ("depth.svg", depth_svg),
                        ("encoder_branches.svg", encoder_svg)]:
        (FIGURES / name).write_text(build(), encoding="utf-8")
        print("записано figures/" + name)


if __name__ == "__main__":
    main()
