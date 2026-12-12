"""Render the event-selection demo at its default settings."""

from itertools import accumulate
from math import exp

rates = {"A": 1, "B": 2, "C": 3}
draw = 0.40
total = sum(rates.values())
selected = next(name for name, upper in zip(rates, accumulate(rates.values()))
                if draw * total < upper)
result = f"v = {draw:.2f} selects {selected}"

print('<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 640 200" width="100%">')
print('<title>Event selection and waiting time</title>')
print(f'<desc>{result}. The probability of waiting longer than t seconds '
      f'is exp(−{total}t).</desc>')
left = 0
for i, (name, rate) in enumerate(rates.items(), 1):
    width = 300 * rate / total
    print(f'<rect class="ok-d{i}" x="{left}" y="40" width="{width}" height="28"/>')
    print(f'<text class="ok-barlabel" x="{left+width/2}" y="59" text-anchor="middle">{name}</text>')
    left += width
print(f'<line class="ok-ink" stroke-width="2" x1="{300*draw}" x2="{300*draw}" y1="32" y2="76"/>')
for tick, anchor in enumerate(("start", "end")):
    print(f'<text class="ok-num" x="{300*tick}" y="86" text-anchor="{anchor}">{tick}</text>')
print('<text class="ok-muted" x="150" y="106" text-anchor="middle">cumulative rate / R</text>')
print(f'<text class="ok-label" x="150" y="148" text-anchor="middle">{result}</text>')

print('<path class="ok-ink" fill="none" d="M380 28V154H628"/>')
for tick in (0, 0.5, 1):
    x, y = 380 + 248 * tick, 154 - 126 * tick
    print(f'<path class="ok-ink" d="M{x} 154v4M380 {y}h-4"/>')
    print(f'<text class="ok-num" x="{x}" y="172" text-anchor="middle">{tick}</text>')
    print(f'<text class="ok-num" x="371" y="{y+4}" text-anchor="end">{tick}</text>')
print('<text class="ok-label" x="504" y="194" text-anchor="middle">t [s]</text>')
print('<text class="ok-label" x="380" y="17" text-anchor="middle">S(t)</text>')
points = " ".join(f"{380+248*i/128},{154-126*exp(-total*i/128):.6f}" for i in range(129))
print(f'<polyline class="ok-d1" stroke-width="2" fill="none" points="{points}"/>')
mean = 1 / total
x = 380 + 248 * mean
print(f'<line class="ok-d2" stroke-dasharray="3 3" x1="{x}" x2="{x}" y1="28" y2="154"/>')
print(f'<text class="ok-label" x="{x+7}" y="44">1/R = {mean:.3f} s</text>')
print('</svg>')
