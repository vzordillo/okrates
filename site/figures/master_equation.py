"""Draw the three-state walk and comparisons with the master equation."""

import csv
import sys
from pathlib import Path


def fields(line):
    return dict(field.split("=") for field in line.split(",")[1:])


def rows(block):
    return [{key: float(v) for key, v in row.items()} for row in csv.DictReader(block.splitlines())]


header, data = Path(sys.argv[1]).read_text().split("\n", 1)
rates = {key: float(v) for key, v in fields(header).items()}
transient, stationary, histogram = data.strip().split("\n\n")
histogram, summary = histogram.rsplit("\n", 1)
stats = fields(summary)
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def save(name, width, height, title, description, elements):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 {width} {height}" width="100%">',
        f'<title>{title}</title>',
        f'<desc>{description}</desc>',
        *elements,
        '</svg>',
    ]
    (out / f"master-{name}.svg").write_text("\n".join(svg) + "\n")


def label(x, y, text, cls="ok-label", angle=0):
    return (f'<text class="{cls}" x="{x}" y="{y}" text-anchor="middle" '
            f'transform="rotate({angle} {x} {y})">{text}</text>')


graph = ['<defs><marker id="master-arrow" markerWidth="8" markerHeight="8" '
         'refX="8" refY="4" orient="auto"><path class="ok-ink" d="M0 0L8 4L0 8Z"/>'
         '</marker></defs>']
for state, (x, y) in enumerate([(180, 32), (52, 193), (308, 193)]):
    graph.append(f'<circle class="ok-ink" fill="none" cx="{x}" cy="{y}" r="22"/>')
    graph.append(label(x, y + 5, state))

subscript = str.maketrans("012", "₀₁₂")
for key, path, x, y, angle in [
    ("k01", "M158 38Q66 77 52 170", 40, 100, 0),
    ("k10", "M74 186Q147 142 176 55", 148, 160, 0),
    ("k02", "M202 38Q294 77 308 170", 322, 100, 0),
    ("k20", "M286 186Q213 142 184 55", 212, 160, 0),
    ("k12", "M72 204Q180 249 288 204", 180, 245, 0),
    ("k21", "M287 183Q180 167 73 183", 180, 199, 0),
]:
    graph.append(f'<path class="ok-ink" fill="none" d="{path}" marker-end="url(#master-arrow)"/>')
    graph.append(label(x, y, f"{key.translate(subscript)} = {rates[key]:g}", angle=angle))
save("graph", 360, 260, "Three-state random walk",
     "Each pair of states has two directed transitions. Rates are in inverse seconds.", graph)


def axes(bottom, xlabel, ylabel, xmax, ymax):
    elements = [label(348, bottom + 43, xlabel), label(16, (bottom + 24) / 2, ylabel, angle=-90)]
    for i in range(5):
        y = bottom - (bottom - 24) * i / 4
        elements.append(f'<path class="ok-rule" d="M76 {y}H620"/>')
        elements.append(label(48, y + 4, f"{ymax * i / 4:g}", "ok-num"))
    for i in range(2 * xmax + 1):
        x = 76 + 544 * i / (2 * xmax)
        elements.append(f'<path class="ok-ink" d="M{x} {bottom}v4"/>')
        elements.append(label(x, bottom + 17, f"{i / 2:g}", "ok-num"))
    elements.append(f'<path class="ok-ink" fill="none" d="M76 24V{bottom}H620"/>')
    return elements


def curve(points, cls):
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polyline class="{cls}" fill="none" stroke-width="1.6" points="{coords}"/>'


def marker(x, y, cls):
    return (f'<circle class="{cls}" cx="{x:.2f}" cy="{y:.2f}" r="2.6" fill="none" '
            f'stroke="var(--{cls})" stroke-width="1.4"/>')


relax = axes(248, "time t [s]", "occupation probability pₓ(t)", 4, 1)
samples = rows(transient)
for state, row in enumerate(rows(stationary)):
    cls = f"ok-d{state + 1}"
    y = 248 - 224 * row["pi"]
    relax.append(f'<path class="ok-muted" stroke-dasharray="4 5" d="M76 {y}H620"/>')
    relax.append(curve([(76 + 136 * r["t"], 248 - 224 * r[f"e{state}"]) for r in samples], cls))
    for r in samples[::2]:
        x = 76 + 136 * r["t"]
        y = 248 - 224 * r[f"p{state}"]
        err = 224 * 2 * r[f"se{state}"]
        if err:
            relax.append(f'<path class="{cls}" d="M{x} {y-err}v{2*err}m-2 0h4M{x-2} {y-err}h4"/>')
        relax.append(marker(x, y, cls))
    y = 40 + 20 * state
    relax.append(curve([(524, y), (552, y)], cls))
    relax.append(marker(538, y, cls))
    relax.append(label(584, y + 4, f"state {state}"))
relax.append(label(552, 116, "lines: exact · circles: simulated", "ok-muted"))
save("relaxation", 640, 300, "Relaxation from state 0",
     "Lines show the exact probabilities. Circles show simulated fractions with two standard "
     "errors on either side. Dashed lines show stationary probabilities.", relax)

residence = axes(228, "residence time in state 0 [s]", "count", 3, 16000)
width = 544 / 30
expected = []
for i, row in enumerate(rows(histogram)):
    x = 76 + width * i
    height = 204 * row["count"] / 16000
    residence.append(f'<rect class="ok-d1" opacity=".35" x="{x}" y="{228-height}" '
                     f'width="{width-1}" height="{height}"/>')
    expected.append((x + width / 2, 228 - 204 * row["expected"] / 16000))
residence.append(curve(expected, "ok-d2"))
residence.extend(marker(x, y, "ok-d2") for x, y in expected)
r0 = rates["k01"] + rates["k02"]
residence.append(label(396, 52, f'R₀ = k₀₁ + k₀₂ = {r0:g} s⁻¹, n = {stats["n_waits"]}, '
                                f'KS p = {float(stats["ks_p"]):.3g}'))
residence.append(label(491, 203, "Last bin includes all waits ≥ 2.9 s", "ok-muted"))
save("residence", 640, 280, "Residence times in state 0",
     "Bars show observed counts. The line joins expected counts under the exponential law. "
     "The last bin includes all waits of 2.9 seconds or longer.", residence)
