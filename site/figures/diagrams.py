"""Generate the step loop and a worked sum-tree descent."""

import sys
from itertools import accumulate
from pathlib import Path
from xml.sax.saxutils import escape

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def diagram(height, title, description):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 760 {height}" width="100%">',
        f'<title>{title}</title>',
        f'<desc>{description}</desc>',
    ]


def label(x, y, text, cls="ok-label"):
    return f'<text class="{cls}" x="{x}" y="{y}" text-anchor="middle">{text}</text>'


def arrow(x, y, end_x, end_y):
    return (f'<line class="ok-ink" x1="{x}" y1="{y}" x2="{end_x}" y2="{end_y}" '
            'marker-end="url(#step-arrow)"/>')


loop = diagram(186, "One kinetic Monte Carlo step",
               "Stop at zero total rate. Otherwise use independent uniform draws u and v "
               "for the clock and event selection, let observers sample x(t) up to the "
               "new clock, apply the event and repeat.")
loop.append('<defs><marker id="step-arrow" markerWidth="7" markerHeight="6" '
            'refX="7" refY="3" orient="auto"><path class="ok-ink" d="M0 0L7 3L0 6Z"/>'
            '</marker></defs>')
boxes = [
    (6, 78, "state x", ""),
    (102, 96, "rates rᵢ(x)", "R = Σ rᵢ"),
    (216, 78, "R = 0 ?", ""),
    (324, 128, "select i", 'Σ<tspan baseline-shift="sub" font-size="10">j≤i</tspan> rⱼ > vR'),
    (474, 138, "advance clock", "t ← t − ln u / R"),
    (646, 108, "apply x → x′", ""),
]
for i, (x, width, title, detail) in enumerate(boxes):
    dash = ' stroke-dasharray="4 3"' if i == 2 else ""
    loop.append(f'<rect class="ok-ink" x="{x}" y="40" width="{width}" height="50" '
                f'stroke-width="1" fill="none"{dash}/>')
    centre = x + width // 2
    loop.append(label(centre, 60 if detail else 69, title))
    if detail:
        loop.append(label(centre, 78, detail))
    if i:
        left, span = boxes[i - 1][:2]
        loop.append(arrow(left + span, 65, x, 65))

loop.extend([
    label(309, 58, "no", "ok-muted"),
    arrow(255, 90, 255, 110),
    label(272, 103, "yes", "ok-muted"),
    '<rect class="ok-muted" x="197" y="110" width="116" height="26" stroke-width="1" fill="none"/>',
    label(255, 127, "absorbed: stop", "ok-muted"),
    '<circle cx="626" cy="65" r="2" style="fill: var(--ok-ink)"/>',
    arrow(626, 65, 626, 110),
    '<rect class="ok-muted" x="542" y="110" width="168" height="26" stroke-width="1" fill="none"/>',
    label(626, 127, "observers sample x(t)", "ok-muted"),
    '<path class="ok-ink" fill="none" d="M730 90V156H45V90" marker-end="url(#step-arrow)"/>',
    label(388, 173, "next step", "ok-muted"),
    '</svg>',
])
(out / "step-loop.svg").write_text("\n".join(loop) + "\n")

rates = [1, 3, 2, 4, 1, 2, 5, 2]
n = len(rates)
# One-based heap indexing puts the children of node i at 2i and 2i + 1.
sums = [0] * n + rates
for i in reversed(range(1, n)):
    sums[i] = sums[2 * i] + sums[2 * i + 1]

v = 0.55
target = remaining = v * sums[1]
comparisons = {}
node = 1
while node < n:
    left = sums[2 * node]
    if remaining < left:
        comparisons[node] = f"{remaining:g} < {left} → left"
        node *= 2
    else:
        comparisons[node] = f"{remaining:g} ≥ {left} → right, T = {remaining - left:g}"
        remaining -= left
        node = 2 * node + 1

selected = node - n
assert selected == next(i for i, total in enumerate(accumulate(rates)) if total > target)
tree = diagram(260, "Sum-tree event selection",
               f"With v = {v} and R = {sums[1]}, target T = {target} selects leaf {selected}.")
tree.append(label(140, 23, f"T = v·R = {v} · {sums[1]} = {target}"))
positions = {}
for i in range(1, 2 * n):
    level = i.bit_length() - 1
    count = 2 ** level
    x = 760 * (i - count + 0.5) / count
    y = 26 + 56 * level
    positions[i] = x, y
    active = i in comparisons or i == node
    style = 'class="ok-d1" stroke-width="2"' if active else 'class="ok-rule" stroke-width="1"'
    if i > 1:
        px, py = positions[i // 2]
        tree.append(f'<line {style} x1="{px}" y1="{py+16}" x2="{x}" y2="{y-16}"/>')
    if i < n:
        tree.append(f'<circle {style} cx="{x}" cy="{y}" r="16" fill="none"/>')
    else:
        cls = "ok-d1" if active else "ok-rule"
        fill = "" if active else ' fill="none"'
        tree.append(f'<rect class="{cls}" x="{x-16}" y="{y-16}" width="32" height="32" '
                    f'stroke-width="1"{fill}/>')
        tree.append(label(x, y + 33, f'r<tspan baseline-shift="sub" font-size="10">{i-n}</tspan>'))
        if active:
            tree.append(label(x, y + 57, f"selected: i = {selected}"))
    value_class = "ok-barlabel" if i >= n and active else "ok-num"
    tree.append(label(x, y + 4, f'<tspan font-size="12">{sums[i]}</tspan>', value_class))
    if i in comparisons:
        tree.append(f'<text class="ok-muted" x="{x+22}" y="{y+4}">'
                    f'<tspan font-size="11">{escape(comparisons[i])}</tspan></text>')

tree.append('</svg>')
(out / "sum-tree.svg").write_text("\n".join(tree) + "\n")
print(f"selected: i = {selected}")
