# Getting started

Use kinetic Monte Carlo (kMC) when you can list the changes a system can
make and assign each a rate. You can predict **when** changes occur as well
as **which** one occurs. For example, doubling every rate leaves a random
walk's choices unchanged but halves the typical duration of a run.

## Install from source

Clone the repository and run the commands below from its root.
Both paths require a C linker and [rustup](https://rustup.rs/), which
reads the pinned toolchain in `rust-toolchain.toml`.

```bash
git clone https://github.com/vzordillo/okrates.git
cd okrates
rustup toolchain install
```

::::{tab-set}
:sync-group: lang

:::{tab-item} Rust
:sync: rust

```bash
cargo run --locked --example random_walk -- 42 5
```

The last line should read `steps=5 time=4.358610`. The first argument
is the random seed and the second is the number of jumps.
:::

:::{tab-item} Python
:sync: python

Use Python 3.10 or later. These shell commands assume Linux or macOS.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install maturin==1.16.0
maturin develop --release --locked
python -c 'import okrates; print(okrates.jump_rate(1e13, 0.65, 800.0))'
```

Expect about $8.04\times10^8$ jumps per second **per direction**.
Rebuild with the same `maturin` command after changing Rust code.
:::
::::

## Choose a language

| Capability | Rust | Python |
|---|---|---|
| Single-vacancy trajectories | Yes | Yes |
| Alloy diffusion and Kawasaki annealing | Yes | Yes |
| Barrier-table imports | Yes | Yes |
| Generic engine and custom models | Yes | No |
| Reaction networks, ionic transport and lattice gases | Yes | No |
| Irradiation and segregation | Yes | No |
| Generic checkpoint and restart | Yes | No |
| Sensitivity and uncertainty | Generic tools | Martínez sensitivity and first-order variance |

Choose Python for supported calculations with NumPy output. Choose Rust
to change the event rules, switch catalogs or inspect individual steps.
[Read the public Python API](../reference/python.rst) for exact arguments.

```{toctree}
:maxdepth: 1

first-simulation
```
