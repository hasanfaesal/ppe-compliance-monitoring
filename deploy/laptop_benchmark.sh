#!/bin/bash
# One-command benchmark for a Linux/macOS laptop:  bash deploy/laptop_benchmark.sh
set -e; cd "$(dirname "$0")/.."
if [ ! -d .venv-deploy ]; then
  python3 -m venv .venv-deploy
  .venv-deploy/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
  .venv-deploy/bin/pip install -q -r deploy/requirements-deploy.txt
fi
.venv-deploy/bin/python deploy/laptop_benchmark.py "$@"
