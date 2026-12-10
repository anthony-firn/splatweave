#!/bin/sh
# Builds the WebAssembly modules into OUT (default: dist/), plus the check pages:
#   cameras.wasm          wasm32-unknown-unknown, one thread (check.html)
#   cameras-threads.wasm  wasm32-wasip1-threads, rayon on Web Workers over shared memory (check-threads.html); its
#                         memory is 64 MiB to 2 GiB, as web/threads.js makes it
#   ./build.sh [OUT]
# Needs the two targets (rustup target add wasm32-unknown-unknown wasm32-wasip1-threads); wasm-opt (binaryen) is used
# when it is installed. Set BUILD_LOCK to a file to wait for other builds on the machine (flock).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$here/dist"}
cd "$here"
run() { if [ -n "${BUILD_LOCK:-}" ]; then flock "$BUILD_LOCK" "$@"; else "$@"; fi; }
opt() {
  if command -v wasm-opt >/dev/null 2>&1; then
    run wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-sign-ext --enable-nontrapping-float-to-int --enable-mutable-globals \
      --enable-multivalue --enable-reference-types --enable-threads --strip-debug --strip-producers "$1" -o "$2"
  else
    cp "$1" "$2"
  fi
}
mkdir -p "$out"
RUSTFLAGS="-C target-feature=+simd128" run cargo build -j2 --release --target wasm32-unknown-unknown --lib --no-default-features
opt target/wasm32-unknown-unknown/release/splatweave_cameras.wasm "$out/cameras.wasm"
RUSTFLAGS="-C target-feature=+simd128 -C link-arg=--initial-memory=67108864 -C link-arg=--max-memory=2147483648" \
  run cargo build -j2 --release --target wasm32-wasip1-threads --lib --no-default-features --features threads
opt target/wasm32-wasip1-threads/release/splatweave_cameras.wasm "$out/cameras-threads.wasm"
cp web/*.html web/*.js "$out/"
ls -l "$out"
