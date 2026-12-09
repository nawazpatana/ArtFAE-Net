#!/usr/bin/env bash
# Frozen CLIP feature extraction for the balanced ArtEmis splits.
# One log per split, every line timestamped: logs/extract_<split>.log
set -euo pipefail
cd "$(dirname "$0")/.."
# artfae_balance.extract_features is pinned code: it opens the manifests' image paths (clean_artemis/images/...)
# relative to the working folder, so it runs in an old-layout view (scripts/old_layout_view.py). There
# data/artemis_balanced/ is data/processed/artemis_balanced/, features/<split> is
# data/features/clip-vit-b32/artemis_balanced/<split> and logs/ is this repository's logs/, so the outputs land here.
VIEW_TMP="$(mktemp -d)"
trap 'rm -rf "$VIEW_TMP"' EXIT  # the view holds symlinks and code copies; rm does not follow the symlinks
/workspace/.venv/bin/python scripts/old_layout_view.py "$VIEW_TMP/view" > /dev/null
cd "$VIEW_TMP/view"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"  # artfae_balance and artfae live in src/
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p logs features
for split in train val test; do
    log="logs/extract_${split}.log"
    {
        echo "start $(date -Is) manifest=data/artemis_balanced/${split}.csv rows=$(( $(wc -l < data/artemis_balanced/${split}.csv) - 1 ))"
        /workspace/.venv/bin/python -m artfae_balance.extract_features \
            --manifest "data/artemis_balanced/${split}.csv" --out "features/${split}" --batch 128 2>&1
        echo "exit_code=$? end $(date -Is)"
    } | while IFS= read -r line; do printf '%s %s\n' "$(date +%T)" "$line"; done > "$log"
done
echo "all splits done $(date -Is)" >> logs/extract_test.log
