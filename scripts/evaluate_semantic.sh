#!/usr/bin/env bash
set -euo pipefail

python -m semantic.evaluate_anchor_semantic_rendering "$@"
