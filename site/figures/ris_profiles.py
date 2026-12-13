"""Plot final Cr profiles and summarise segregation at the sink."""

import csv
import sys
from pathlib import Path

source, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
cases = [
    ("ris_650K_cr005", "650 K, 1e-6 dpa/s, 5 % Cr"),
    ("ris_650K_cr015", "650 K, 1e-6 dpa/s, 15 % Cr"),
    ("ris_950K_cr010", "950 K, 1e-3 dpa/s, 10 % Cr"),
]
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 640 650" width="100%">',
    '<title>Chromium profiles across the sink plane</title>',
    '<desc>Mean Cr fractions with error bars of two standard errors on each side. '
    'The sink is at zero distance. Dashed lines show the final bulk Cr fraction.</desc>',
]
summary = []


def label(x, y, text, cls="ok-label", angle=0):
    svg.append(f'<text class="{cls}" x="{x}" y="{y}" text-anchor="middle" '
               f'transform="rotate({angle} {x} {y})">{text}</text>')


def x(distance):
    return 340 + 56 * distance


for i, (stem, title) in enumerate(cases):
    log = (source / f"{stem}.log").read_text().splitlines()
    values = dict(line.split("=", 1) for line in log)
    bulk = 100 * float(values["c_cr_bulk_final"])
    sink = 100 * float(values["c_cr_gb_final"])
    excess = float(values["s_cr_tot_nm_final"])
    se = float(values["s_cr_tot_nm_final_se"])
    sign = "enrichment" if excess > 0 else "depletion"
    if abs(excess) < 2 * se:
        sign = "not resolved"
    summary.append(f"{title} | bulk Cr {bulk:.3f} % | sink plane Cr {sink:.3f} % | "
                   f"S_Cr = {excess:.6f} ± {se:.6f} nm (SE) | {sign}")

    svg.append(f'<g transform="translate(0 {200 * i})">')
    label(340, 17, title)
    label(16, 102, "Cr fraction (%)", angle=-90)
    for pct in range(0, 21, 5):
        y = 172 - 7 * pct
        svg.append(f'<path class="ok-rule" d="M60 {y}H620"/>')
        label(42, y + 4, pct, "ok-num")
    for d in range(-5, 6):
        svg.append(f'<path class="ok-ink" d="M{x(d)} 172v4"/>')
        label(x(d), 189, d, "ok-num")
    svg.append('<path class="ok-ink" fill="none" d="M60 32V172H620"/>')
    svg.append(f'<path class="ok-muted" stroke-dasharray="5 4" d="M60 {172 - 7 * bulk}H620"/>')

    points = []
    with (source / f"{stem}_prof.csv").open() as profile:
        for row in csv.DictReader(profile):
            px = x(float(row["distance_nm"]))
            py = 172 - 700 * float(row["c_cr_mean"])
            err = 1400 * float(row["c_cr_se"])
            points.append(f"{px:.2f},{py:.2f}")
            svg.append(f'<path class="ok-d1" stroke-width=".8" fill="none" '
                       f'd="M{px-2:.2f} {py-err:.2f}h4m-2 0v{2*err:.2f}m-2 0h4"/>')
    svg.append(f'<polyline class="ok-d1" fill="none" stroke-width="1.6" points="{" ".join(points)}"/>')
    svg.append('</g>')

label(340, 612, "Distance from the sink (nm)")
label(340, 636, "Error bars show ±2 SE. Dashed lines show bulk Cr.", "ok-muted")
svg.append('</svg>')
(out / "ris-profiles.svg").write_text("\n".join(svg) + "\n")
(out / "ris_profiles.summary").write_text("\n".join(summary) + "\n")
