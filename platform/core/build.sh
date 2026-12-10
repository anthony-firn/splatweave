#!/bin/sh
# Builds the platform core to WebAssembly and puts it beside the platform's scripts: web/core.wasm.
#   ./build.sh            (cargo test first: ./build.sh test)
# Needs the wasm32-unknown-unknown target; wasm-opt (binaryen) is used when it is installed.
# Set BUILD_LOCK to a file to wait for other builds on the machine (flock).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
run() { if [ -n "${BUILD_LOCK:-}" ]; then flock "$BUILD_LOCK" "$@"; else "$@"; fi; }
[ "${1:-}" = test ] && run cargo test -j2 --release
run cargo build -j2 --release --target wasm32-unknown-unknown --lib
raw=target/wasm32-unknown-unknown/release/splatweave_platform.wasm
out="$here/../web/core.wasm"
if command -v wasm-opt >/dev/null 2>&1; then
  run wasm-opt -O3 --enable-bulk-memory --enable-sign-ext --enable-nontrapping-float-to-int --enable-mutable-globals \
    --strip-debug --strip-producers "$raw" -o "$out"
else
  cp "$raw" "$out"
fi
ls -l "$out"
