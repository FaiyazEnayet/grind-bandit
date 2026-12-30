#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT_DIR/build"
mkdir -p "$BUILD_DIR/main" "$BUILD_DIR/test"

MAIN_LIST="$(mktemp)"
TEST_LIST="$(mktemp)"
trap 'rm -f "$MAIN_LIST" "$TEST_LIST"' EXIT

find "$ROOT_DIR/src/main/java" -name '*.java' | sort > "$MAIN_LIST"
find "$ROOT_DIR/src/test/java" -name '*.java' | sort > "$TEST_LIST"

javac --release 17 -Xlint:none -d "$BUILD_DIR/main" "@$MAIN_LIST"
javac --release 17 -Xlint:none -cp "$BUILD_DIR/main" -d "$BUILD_DIR/test" "@$TEST_LIST"

echo "Built main ($(wc -l < "$MAIN_LIST") files) and tests ($(wc -l < "$TEST_LIST") files)."
