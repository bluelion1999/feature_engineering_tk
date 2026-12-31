#!/usr/bin/env bash
# Check that the package's version is the newest one in the changelog and, if given, the version of the tag.
set -euo pipefail

PACKAGE=$(sed -nE "s/^__version__ = '(.*)'.*/\1/p" src/feature_engineering_tk/__init__.py | tr -d '\r')
# The first heading is [Unreleased], so take the first one with a number
CHANGELOG=$(grep -m1 '^## \[[0-9]' CHANGELOG.md | sed -E 's/^## \[([^]]*)\].*/\1/')
EXPECTED=${1:-$PACKAGE}
echo "Package $PACKAGE, changelog $CHANGELOG, expected $EXPECTED"

if [ -z "$PACKAGE" ] || [ "$PACKAGE" != "$EXPECTED" ] || [ "$CHANGELOG" != "$EXPECTED" ]; then
  echo "::error::The versions in src/feature_engineering_tk/__init__.py, CHANGELOG.md and the tag don't match"
  exit 1
fi
