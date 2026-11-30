#!/usr/bin/env bash
# Empaqueta Cabrita para macOS (binario release + tar.gz).
# Ejecutar en macOS (Apple Silicon o Intel según el target de rustc).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="$ROOT/dist"
VERSION="$(grep -m1 '^version' "$ROOT/rust/Cargo.toml" | cut -d'"' -f2)"
ARCH="$(uname -m)"
case "$ARCH" in
  arm64)  TARGET="aarch64-apple-darwin" ;;
  x86_64) TARGET="x86_64-apple-darwin" ;;
  *)      TARGET="$ARCH-apple-darwin" ;;
esac

cd "$ROOT/rust"
cargo build --release

mkdir -p "$DIST"
STAGE="$DIST/cabrita-$VERSION-$TARGET"
rm -rf "$STAGE"
mkdir -p "$STAGE"
cp target/release/cabrita "$STAGE/cabrita"
cp "$ROOT/LICENSE" "$STAGE/LICENSE" 2>/dev/null || true
cp "$ROOT/README.md" "$STAGE/README.md"

tar -C "$DIST" -czf "$DIST/Cabrita-$VERSION-$TARGET.tar.gz" "$(basename "$STAGE")"
rm -rf "$STAGE"
echo "macOS: $DIST/Cabrita-$VERSION-$TARGET.tar.gz"
