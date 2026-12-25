#!/usr/bin/env bash
# Packs a built engine folder: bash scripts/pack.sh <folder> [dist folder]
# Writes the archive, engine-release.json for the app and SHA256SUMS.txt.
set -euo pipefail

bundle=${1:?usage: pack.sh <folder> [dist folder]}
root=$(cd "$(dirname "$0")/.." && pwd -P)
dist=${2:-$root/dist}
name=$(python3 "$root/scripts/manifest.py" name)

mkdir -p "$dist"
cp "$root"/engine/*.py "$root/LICENSE" "$root/NOTICE" "$root/THIRD_PARTY_NOTICES.md" "$bundle/"
tar --exclude __pycache__ --exclude .lock -czf "$dist/$name" -C "$bundle" .
python3 "$root/scripts/manifest.py" write "$dist"
(cd "$dist" && shasum -a 256 "$name" engine-release.json > SHA256SUMS.txt && cat SHA256SUMS.txt)
