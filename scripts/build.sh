#!/usr/bin/env bash
# Builds the engine folder: bash scripts/build.sh <new folder>
# A pinned Python, locked packages and the worker, with no links and no PyTorch.
set -euo pipefail

out=${1:?usage: build.sh <new folder>}
root=$(cd "$(dirname "$0")/.." && pwd -P)
python=$(cat "$root/.python-version")

if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
  echo "build on a Mac with Apple Silicon" >&2
  exit 1
fi

if [[ -e "$out" ]]; then
  echo "$out already exists, pick a new folder" >&2
  exit 1
fi

# Packages ship one file per macOS version. This one runs on 15 and on everything newer.
export MACOSX_DEPLOYMENT_TARGET=15.0

uv python install "$python" >/dev/null
# Without --system it would find the test environment of this repo.
base=$(uv python find --managed-python --system --no-project "$python")
mkdir -p "$out"
# -L turns links into files, so the archive holds none.
cp -RL "$(cd "$(dirname "$base")/.." && pwd -P)" "$out/python"

install() {
  uv pip install --quiet --python "$out/python/bin/python3.12" --python-platform aarch64-apple-darwin \
    --no-deps --target "$out/$1" "${@:2}"
}

install site-mflux --require-hashes --only-binary :all: -r "$root/requirements/mflux.txt"
install site-mlxgen --require-hashes --only-binary :all: -r "$root/requirements/mlx-gen.txt"
install site-ltx --require-hashes --only-binary :all: -r "$root/requirements/ltx-2-mlx.txt"
# Built from a pinned commit, because it is not on PyPI.
install site-ltx -r "$root/requirements/ltx-2-mlx-source.txt"

if grep -hs '^Tag:' "$out"/site-*/mlx_metal-*.dist-info/WHEEL | grep -qv 'macosx_15_0_arm64$'; then
  echo "a package was picked for another macOS than 15" >&2
  exit 1
fi

cp "$root"/engine/*.py "$out/"
du -sm "$out"
