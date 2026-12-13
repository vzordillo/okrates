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
cargo run --locked -q --release --example master_equation > site/_generated/master_equation.csv && python site/figures/master_equation.py site/_generated/master_equation.csv site/_generated
python - site/_generated/master_equation.csv > site/_generated/master_equation.summary <<'PY'
import sys
line = open(sys.argv[1]).read().strip().splitlines()[-1]
v = dict(kv.split("=") for kv in line.split(",")[1:])
print(f"largest |simulated - exact| / standard error  {float(v['max_z']):.2f}   (limit 5)")
print(f"Kolmogorov-Smirnov test of state-0 waits      D = {float(v['ks_d']):.4f}, p = {float(v['ks_p']):.3f}   (limit p > 0.001)")
print(f"state-0 waits tested                          {v['n_waits']}")
print(f"stationary cycle current J                    {float(v['J']):.6f} s^-1")
PY
python site/figures/rates_landscape.py > site/_generated/rates-landscape.svg
cargo run --locked -q --release -p okrates-core --example sampling_grid > site/_generated/sampling_grid.csv && python site/figures/sampling_grid.py site/_generated/sampling_grid.csv site/_generated
cargo run --locked -q --release -p okrates-core --example checkpoint_resume > site/_generated/checkpoint_resume.txt && python site/figures/checkpoint_summary.py site/_generated/checkpoint_resume.txt > site/_generated/checkpoint_resume.summary
python site/figures/framework_diagrams.py site/_generated
cargo run --locked -q --release -p okrates-core --example sensitivity_two_state > site/_generated/sensitivity.csv
cargo run --locked -q --release -p okrates-core --example uncertainty_lognormal > site/_generated/uncertainty.csv
python site/figures/sensitivity_plots.py site/_generated/sensitivity.csv site/_generated site/_generated/uncertainty.csv
cargo run --locked -q --release -p okrates-models --example fecr_ris_segregation -- --cells 32 8 8 --temperature 650 --cr-frac 0.05 --k0 1e-6 --dpa-end 0.15 --steady-start-dpa 0.075 --capacity 1024 --runs 16 --samples 30 --seed 20261121 --profile-out site/_generated/ris_650K_cr005_prof.csv > site/_generated/ris_650K_cr005.log
cargo run --locked -q --release -p okrates-models --example fecr_ris_segregation -- --cells 32 8 8 --temperature 650 --cr-frac 0.15 --k0 1e-6 --dpa-end 0.15 --steady-start-dpa 0.075 --capacity 1024 --runs 16 --samples 30 --seed 20261121 --profile-out site/_generated/ris_650K_cr015_prof.csv > site/_generated/ris_650K_cr015.log
cargo run --locked -q --release -p okrates-models --example fecr_ris_segregation -- --cells 32 8 8 --temperature 950 --cr-frac 0.10 --k0 1e-3 --dpa-end 0.15 --steady-start-dpa 0.075 --capacity 1024 --runs 16 --samples 30 --seed 20261121 --profile-out site/_generated/ris_950K_cr010_prof.csv > site/_generated/ris_950K_cr010.log
python site/figures/ris_profiles.py site/_generated site/_generated
cargo run --locked -q --example random_walk -- 42 5 > site/_generated/walk.out
grep -Fxq 'steps=5 time=4.358610' site/_generated/walk.out
python site/figures/trajectory.py site/_generated/walk.out > site/_generated/trajectory.svg && python site/figures/selection_static.py > site/_generated/selection-static.svg
python site/figures/diagrams.py site/_generated
python site/figures/restyle_assets.py assets site/_generated/assets
cargo run --locked -q --example birth_death > site/_generated/birth_death.csv
head -n 4 site/_generated/birth_death.csv | cut -d, -f1-7 > site/_generated/birth_death.out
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
# Keep plotting and font caches writable when the build user's home is read-only.
export MPLCONFIGDIR="$PWD/site/_build/matplotlib"
export XDG_CACHE_HOME="$PWD/site/_build/cache"
python -m sphinx -E -W --keep-going -b html site site/_build/html
cp site/_build/jupyter_execute/statistics/replicas.ipynb site/_generated/birth_death.csv site/_build/html/statistics/
cargo doc --locked --no-deps -p okrates-core -p okrates-models -p okrates-schema --target-dir site/_build/cargo
mkdir -p site/_build/html/rust
cp -R site/_build/cargo/doc/. site/_build/html/rust/
python site/check_html.py
