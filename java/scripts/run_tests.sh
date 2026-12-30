#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -d "$ROOT_DIR/build/main" || ! -d "$ROOT_DIR/build/test" ]]; then
    "$ROOT_DIR/scripts/build.sh"
fi

java -cp "$ROOT_DIR/build/main:$ROOT_DIR/build/test" com.grindbandit.AllTests
