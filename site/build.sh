#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p site/_generated
cargo run --locked -q -p okrates-models --example first_simulation > site/_generated/first_simulation.out
site/.venv/bin/sphinx-build -W --keep-going -b html site site/_build/html
