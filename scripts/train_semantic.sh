#!/usr/bin/env bash
set -euo pipefail

python -m semantic.train_semantic_ownership_child_refine "$@"
