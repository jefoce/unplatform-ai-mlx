#!/usr/bin/env bash
# Tags this commit and publishes the engine: bash publish.sh <dist folder>
set -euo pipefail

dist=${1:?usage: publish.sh <dist folder>}
tag="v$(python3 scripts/manifest.py version)"

(cd "$dist" && sha256sum --check SHA256SUMS.txt)
python3 scripts/manifest.py notes > release-notes.md
# A draft first: people never see a release whose files are still on their way.
gh release create "$tag" --repo "$GITHUB_REPOSITORY" --target "$GITHUB_SHA" --title "$tag" \
  --notes-file release-notes.md --draft "$dist"/*
gh release edit "$tag" --repo "$GITHUB_REPOSITORY" --draft=false
