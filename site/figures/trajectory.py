"""Render the random_walk example's recorded trajectory."""

import sys
from pathlib import Path

*steps, summary = Path(sys.argv[1]).read_text().splitlines()
end = float(summary.split("time=")[1])
jumps = []
for line in steps:
    _, k, time, source, _, target = line.split()
    jumps.append((k, 56 + 560 * (float(time[2:]) / end), int(source), int(target), float(time[2:])))

sites = sorted({site for _, _, a, b, _ in jumps for site in (a, b)})
rows = {site: 170 - 146 * i / (len(sites) - 1) for i, site in enumerate(sites)}
subscript = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

print('<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 640 236" width="100%">')
print('<title>Random walk over time</title>')
print('<desc>Horizontal segments show residence times. Dashed jumps connect sites '
      + ' → '.join(map(str, [jumps[0][2], *(j[3] for j in jumps)])) + '.</desc>')
for site, y in rows.items():
    print(f'<text class="ok-label" x="48" y="{y+4}" text-anchor="end">site {site}</text>')

print('<line class="ok-ink" x1="56" y1="190" x2="616" y2="190"/>')
left = 56
for i, (k, x, source, target, time) in enumerate(jumps):
    y, arrival = rows[source], rows[target]
    print(f'<line class="ok-d1" stroke-width="2.5" x1="{left}" y1="{y}" x2="{x}" y2="{y}"/>')
    print(f'<line class="ok-muted" stroke-width="1" stroke-dasharray="3 3" '
          f'x1="{x}" y1="{y}" x2="{x}" y2="{arrival}"/>')
    print(f'<path class="ok-muted" fill="none" d="M{left} {y+4}v3H{x}v-3"/>')
    print(f'<text class="ok-label" x="{(left+x)/2}" y="{y+18}" text-anchor="middle">'
          f'Δt{k.translate(subscript)}</text>')
    if x == 616 and i == len(jumps) - 1:
        print(f'<circle class="ok-d1" cx="{x}" cy="{arrival}" r="3" fill="none"/>')
        print(f'<text class="ok-muted" x="{x-5}" y="{arrival-9}" text-anchor="end">recording ends</text>')
    else:
        print(f'<circle class="ok-d1" cx="{x}" cy="{arrival}" r="3"/>')

    close = (i > 0 and x - left < 40) or (i+1 < len(jumps) and jumps[i+1][1] - x < 40)
    align = 'text-anchor="end" transform="rotate(-40)"' if close else 'text-anchor="middle"'
    print(f'<line class="ok-ink" x1="{x}" y1="190" x2="{x}" y2="194"/>')
    print(f'<g transform="translate({x} {201 if close else 207})">'
          f'<text class="ok-num" font-size="11" {align}>{time:.3f}</text></g>')
    left = x
print('<text class="ok-label" x="616" y="226" text-anchor="end">time t [s]</text>')
print('</svg>')
