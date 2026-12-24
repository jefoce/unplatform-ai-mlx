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

for runtime in mflux ltx-2-mlx mlx-gen; do
  answer=$("$python" -I -B "$work/worker.py" "$runtime" check </dev/null)
  [[ "$answer" == '{"type": "checked"}' ]] || { echo "$runtime answered: $answer" >&2; exit 1; }
  echo "$runtime ok"
done
