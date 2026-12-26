"""Draw the framework architecture, step transaction and RNG keys."""

import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def save(name, height, title, description, elements):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 640 {height}" width="100%">',
        f'<title>{title}</title>',
        f'<desc>{description}</desc>',
        f'<defs><marker id="{name}-arrow" markerWidth="7" markerHeight="6" '
        'refX="7" refY="3" orient="auto"><path class="ok-ink" d="M0 0L7 3L0 6Z"/>'
        '</marker></defs>',
        *elements,
        '</svg>',
    ]
    (out / f"{name}.svg").write_text("\n".join(svg) + "\n")


def label(x, y, text, cls="ok-label"):
    return f'<text class="{cls}" x="{x}" y="{y}" text-anchor="middle">{text}</text>'


def box(x, y, width, height, title, detail=""):
    centre = x + width / 2
    middle = y + height / 2
    elements = [
        f'<rect class="ok-ink" x="{x}" y="{y}" width="{width}" height="{height}" fill="none"/>',
        label(centre, middle - 4 if detail else middle + 4, title),
    ]
    if detail:
        elements.append(label(centre, middle + 13, detail, "ok-muted"))
    return elements


def arrow(name, path):
    return f'<path class="ok-ink" fill="none" d="{path}" marker-end="url(#{name}-arrow)"/>'


name = "framework-architecture"
architecture = [
    *box(4, 56, 110, 52, "Model", "(events, rates)"),
    arrow(name, "M114 82H134"),
    *box(134, 56, 130, 52, "Catalog", "(Direct / SumTree)"),
    arrow(name, "M264 82H284"),
    *box(284, 56, 196, 52, "Engine", "(state, clock, RNG, step count)"),
    '<path class="ok-ink" fill="none" d="M480 82H496 M496 24V140"/>',
]
for y, title, detail in [(24, "Sampler", ""), (82, "Checkpoint", ""), (140, "Ensemble", "(replicas)")]:
    architecture.append(arrow(name, f"M496 {y}H512"))
    architecture.extend(box(512, y - 22, 124, 44, title, detail))
save(name, 166, "Framework architecture",
     "The model supplies events and rates to the catalog. The engine drives sampling, "
     "checkpointing and replica ensembles.", architecture)

name = "step-transaction"
transaction = [
    arrow(name, "M95 66V40"),
    *box(16, 8, 158, 32, "Absorbed (no draw)"),
    label(111, 56, "yes", "ok-muted"),
    label(568, 33, "commit point", "ok-muted"),
    '<path class="ok-muted" stroke-dasharray="4 3" d="M562 40V131"/>',
    '<path class="ok-muted" fill="none" d="M3 117V127H552V117"/>',
    label(278, 147, "tentative: error restores RNG, state rolled back"),
]
stages = [
    (3, 54, "total R"), (69, 52, "R = 0?"), (133, 57, "counter"),
    (202, 70, "save RNG"), (284, 61, "select (v)"), (357, 54, "wait (u)"),
    (423, 42, "hook"), (477, 75, "apply + update"), (573, 64, "commit"),
]
for i, (x, width, title) in enumerate(stages):
    if i:
        left, span, _ = stages[i - 1]
        transaction.append(arrow(name, f"M{left + span} 87H{x}"))
    if title == "apply + update":
        transaction.extend(box(x, 66, width, 42, "apply +", "update"))
    else:
        transaction.extend(box(x, 66, width, 42, f'<tspan font-size="11">{title}</tspan>'))
save(name, 158, "Step transaction",
     "Zero total rate stops the step before any draw. Errors before commit restore the RNG "
     "and roll back the state.", transaction)

name = "rng-keys"
keys = [
    label(320, 17, "key bytes: base | id | role tag | 0"),
    *box(265, 31, 110, 30, "base seed"),
    '<path class="ok-ink" fill="none" d="M320 61V76 M160 76H480"/>',
    '<path class="ok-ink" fill="none" d="M160 121V139 M80 139H560"/>',
]
for x, title in [(160, "replica 0"), (320, "replica 1"), (480, "…")]:
    keys.append(arrow(name, f"M{x} 76V91"))
    keys.extend(box(x - 55, 91, 110, 30, title))
for x, role, tag in [(80, "Dynamics", "1"), (240, "InitialState", "2"),
                     (400, "Equilibration", "3"), (560, "Custom(k)", "2^16+k")]:
    keys.append(arrow(name, f"M{x} 139V155"))
    keys.extend(box(x - 72, 155, 144, 46, role, f"({tag})"))
save(name, 207, "Random number stream keys",
     "The base seed branches by replica ID. Each replica has separate role tags "
     "for dynamics, initial state, equilibration and custom streams.", keys)
