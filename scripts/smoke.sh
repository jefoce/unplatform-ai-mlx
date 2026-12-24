#!/usr/bin/env bash
# Starts the worker of a packed engine once per runtime: bash scripts/smoke.sh <archive>
# Loads every library but no model, so it needs no downloads and little memory.
set -euo pipefail

archive=${1:?usage: smoke.sh <archive>}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
tar -xzf "$archive" -C "$work"
python="$work/python/bin/python3.12"

if [[ -n "$(find "$work" -type l -print -quit)" ]]; then
  echo "the archive holds links" >&2
  exit 1
fi

check() {
  local runtime=$1 site=$2 modules=$3 answer
  answer=$("$python" -I -B "$work/worker.py" "$runtime" </dev/null)
  [[ "$answer" == '{"type": "ready"}' ]] || { echo "$runtime answered: $answer" >&2; exit 1; }
  "$python" -I -B -c "import sys; sys.path.insert(0, '$work/$site'); import $modules"
  echo "$runtime ok"
}

check mflux site-mflux "mlx.core, mflux, cv2, transformers"
check ltx-2-mlx site-ltx "mlx.core, ltx_core_mlx, ltx_pipelines_mlx, transformers"
check mlx-gen site-mlxgen "mlx.core, mflux.models.minimax_h3.variants.minimax_h3, av"
