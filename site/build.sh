#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x site/.venv/bin/sphinx-build ]]; then
    source site/.venv/bin/activate
fi
mkdir -p site/_generated
for example in first_simulation event_selection switch; do
    cargo run --locked -q --example "$example" > "site/_generated/$example.out"
done
cargo run --locked -q --example random_walk -- 42 5 > site/_generated/walk.out
grep -Fxq 'steps=5 time=4.358610' site/_generated/walk.out
python examples/python/first_simulation.py > site/_generated/python.out
python - <<'PY'
import math
from pathlib import Path

def results(name):
    lines = Path(f"site/_generated/{name}.out").read_text().splitlines()
    return {key: float(value) for key, value in (line.split("=") for line in lines)}

rust, python = results("first_simulation"), results("python")
for key in ("rate", "d_hat", "d_exact", "se", "z", "replicas", "jumps"):
    if not math.isclose(rust[key], python[key], rel_tol=1e-12):
        raise ValueError(f"{key} differs between Rust and Python")
if not (rust["se"] > 0 and abs(rust["d_hat"] - rust["d_exact"]) < 3 * rust["se"]):
    raise ValueError("diffusivity outside the three-standard-error interval")
PY
python -m sphinx -E -W --keep-going -b html site site/_build/html
cargo doc --locked --no-deps -p okrates-core -p okrates-models -p okrates-schema --target-dir site/_build/cargo
mkdir -p site/_build/html/rust
cp -R site/_build/cargo/doc/. site/_build/html/rust/
python site/check_html.py
