#!/usr/bin/env bash
# A release needs one new version in the title, pyproject.toml and a dated changelog section.
set -euo pipefail

title=${TITLE:?title}
version=$(python3 scripts/manifest.py version)

fail() {
  echo "::error::$1"
  exit 1
}

[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail "version '$version' is not X.Y.Z"
[[ "$title" == "$version" ]] || fail "the title must be '$version', not '$title'"
grep -Eq "^## ${version//./\\.} - [0-9]{4}-[0-9]{2}-[0-9]{2}$" CHANGELOG.md ||
  fail "CHANGELOG.md needs '## $version - YYYY-MM-DD'"

last=$(git tag -l 'v*' | sed 's/^v//' | sort -V | tail -1)
newest=$(printf '%s\n%s\n' "$last" "$version" | sort -V | tail -1)
[[ "$last" != "$version" && "$newest" == "$version" ]] || fail "$version is not greater than $last"
