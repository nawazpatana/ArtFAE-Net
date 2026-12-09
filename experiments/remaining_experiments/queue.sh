#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ArtFAE-Net
while ! /workspace/.venv/bin/python -c 'import json; assert json.load(open("experiments/remaining_experiments/faithfulness/run.json"))["status"]=="complete"' 2>/dev/null; do sleep 15; done
HF_HUB_OFFLINE=1 /workspace/.venv/bin/python experiments/remaining_experiments/permutation.py > experiments/remaining_experiments/permutation.log 2>&1
HF_HUB_OFFLINE=1 /workspace/.venv/bin/python experiments/remaining_experiments/resources.py R1 > experiments/remaining_experiments/resources_R1.log 2>&1
HF_HUB_OFFLINE=1 /workspace/.venv/bin/python experiments/remaining_experiments/resources.py PROBE > experiments/remaining_experiments/resources_PROBE.log 2>&1
/workspace/.venv/bin/python experiments/remaining_experiments/analyse.py > experiments/remaining_experiments/analysis.log 2>&1
