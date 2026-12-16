#!/usr/bin/env bash
# Reproduce any of the 3 A100 Muon RSI crown-jewel candidates (w131a, w110a, w119b) on 1x H100 (or SM_EVAL_NUM_ENVS=8192 on 40 GB A100).
#   ./run.sh <recipe_name> /path/to/Uni-SuperMimic /path/to/bones_seed_compact.pt /path/to/new-run [gpu]
set -euo pipefail
if [ $# -lt 4 ]; then
  sed -n '2,3p' "$0"
  echo "Available recipes:"
  ls -1 "$(dirname "$0")/recipes"
  exit 1
fi
exec python3 "$(dirname "$0")/launch_recipe.py" --recipe "$1" --source "$2" --motion "$3" --output "$4" --gpu "${5:-0}"
