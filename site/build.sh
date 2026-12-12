#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
site/.venv/bin/sphinx-build -W --keep-going -b html site site/_build/html
