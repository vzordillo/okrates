"""Draw an event trajectory and the observations on its sampling grid."""

import csv
import sys
from pathlib import Path

rows = list(csv.reader(Path(sys.argv[1]).read_text().splitlines()))
events = [(float(row[2]), int(row[3])) for row in rows if row[0] == "event"]
samples = [(float(row[1]), int(row[2])) for row in rows if row[0] == "sample"]
stats = dict(field.split("=") for field in rows[-1][1:])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def x(t):
    return round(48 + 574 * t / events[-1][0], 3)


def y(state):
    return 192 - 68 * state


def label(cx, cy, text, cls="ok-label"):
    return f'<text class="{cls}" x="{cx}" y="{cy}" text-anchor="middle">{text}</text>'


svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 640 250" width="100%">',
    '<title>Sampling a three-state trajectory</title>',
    '<desc>Vertical lines mark grid times. Dots show the sampled states. '
    'The first sample coincides with a jump and includes its update.</desc>',
    label(26, 35, "state"),
    label(335, 244, "time"),
    '<path class="ok-muted" fill="none" d="M48 45V208H622"/>',
]
for state in range(3):
    svg.append(label(31, y(state) + 4, state, "ok-num"))
for t in range(0, int(events[-1][0]) + 1, 2):
    svg.append(f'<path class="ok-muted" d="M{x(t)} 208v5"/>')
    svg.append(label(x(t), 226, t, "ok-num"))
for t, _ in samples:
    svg.append(f'<path class="ok-rule" d="M{x(t)} 45V208"/>')

path = f"M{x(0)} {y(0)}" + "".join(f"H{x(t)}V{y(state)}" for t, state in events)
svg.append(f'<path class="ok-ink" fill="none" stroke-width="1.5" d="{path}"/>')
for t, state in samples:
    # The theme leaves ok-d1 circles unfilled. Stroke to the centre for solid dots.
    svg.append(f'<circle class="ok-d1" cx="{x(t)}" cy="{y(state)}" r="1.25" stroke-width="2.5"/>')

tx, ty = x(float(stats["tie_time"])), y(int(stats["tie_value"]))
svg.extend([
    f'<circle class="ok-ink" cx="{tx}" cy="{ty}" r="4" fill="none"/>',
    f'<path class="ok-muted" fill="none" d="M{tx - 3} {ty - 4}L89 30H118"/>',
    label(186, 20, "tie: sample at an event time"),
    '</svg>',
])
(out / "sampling-grid.svg").write_text("\n".join(svg) + "\n")
(out / "sampling_grid.summary").write_text(
    f"grid times {stats['samples']}, events fired {stats['fired_steps']}\n"
    f"events inside the grid {stats['steps_in_window']}\n"
    f"sample at the event time t = {stats['tie_time']} sees state {stats['tie_value']} (after the event)\n"
)
