"""Plot the windowed sensitivity and summarise the two-state examples."""

import csv
import math
import sys
from pathlib import Path

out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
fixed = ["State 1 at T = 0.5     estimate ± SE        exact"]
windows = []
for kind, *fields in csv.reader(Path(sys.argv[1]).read_text().splitlines()):
    if kind == "fixed":
        j, estimate, se, exact, _ = fields
        rate = ["a", "b"][int(j)]
        fixed.append(f"∂p₁/∂ln {rate}             {float(estimate): .6f} ± {float(se):.6f}  {float(exact): .6f}")
    elif kind == "window":
        windows.append(tuple(map(float, fields)))
(out / "sensitivity.summary").write_text("\n".join(fixed) + "\n")


def label(x, y, text, cls="ok-label", angle=0):
    return (f'<text class="{cls}" x="{x}" y="{y}" text-anchor="middle" '
            f'transform="rotate({angle} {x} {y})">{text}</text>')


def height(value):
    return 254 - 920 * value


reference = height(windows[0][3])
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 640 310" width="100%">',
    '<title>Window length and stationary sensitivity</title>',
    '<desc>Estimates with error bars of ±2 standard errors approach the exact '
    'derivative of state 1 occupation as the averaging window grows.</desc>',
    label(348, 298, "window length L (log scale)"),
    label(16, 139, "∂π₁/∂ln a  (estimate ± 2 SE)", angle=-90),
]
for i in range(6):
    y = height(i / 20)
    svg.append(f'<path class="ok-rule" d="M76 {y}H620"/>')
    svg.append(label(48, y + 4, f"{i / 20:.2f}", "ok-num"))
svg.extend([
    '<path class="ok-ink" fill="none" d="M76 24V254H620"/>',
    f'<path class="ok-muted" stroke-dasharray="5 4" d="M76 {reference}H620"/>',
    label(162, reference - 8, "exact ab/(a+b)²"),
])
for length, estimate, se, _ in windows:
    x = 348 + 250 * math.log10(length)
    top, bottom = height(estimate + 2 * se), height(estimate - 2 * se)
    svg.extend([
        f'<path class="ok-ink" d="M{x} 254v4"/>',
        label(x, 272, f"{length:g}", "ok-num"),
        f'<path class="ok-d1" stroke-width="1.6" d="M{x} {top}V{bottom}m-5 0h10M{x-5} {top}h10"/>',
        f'<circle class="ok-d1" cx="{x}" cy="{height(estimate)}" r="2" stroke-width="3"/>',
    ])
svg.append('</svg>')
(out / "sensitivity-window.svg").write_text("\n".join(svg) + "\n")

if len(sys.argv) > 3:
    fields = Path(sys.argv[3]).read_text().strip().split(",")[1:]
    v = {key: float(value) for key, value in (field.split("=") for field in fields)}
    (out / "uncertainty.summary").write_text(
        f"V_θ ± SE     {v['v_theta']:.6f} ± {v['se']:.6f}   exact {v['exact']:.6f}\n"
        f"First order  {v['first_order']:.6f}\n"
        f"Occupation quantiles   5% {v['q05']:.4f}   50% {v['q50']:.4f}   95% {v['q95']:.4f}\n"
    )
