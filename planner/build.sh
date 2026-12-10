#!/bin/sh
# Builds the WebAssembly module and puts the page together in OUT (default: dist/).
#   ./build.sh [OUT]
# Needs the wasm32-unknown-unknown target; wasm-opt (binaryen) is used when it is installed.
# Set BUILD_LOCK to a file to wait for other builds on the machine (flock).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$here/dist"}
cd "$here"
run() { if [ -n "${BUILD_LOCK:-}" ]; then flock "$BUILD_LOCK" "$@"; else "$@"; fi; }
run cargo build -j2 --release --target wasm32-unknown-unknown --lib
raw=target/wasm32-unknown-unknown/release/splatweave_planner.wasm
mkdir -p "$out"
if command -v wasm-opt >/dev/null 2>&1; then
  run wasm-opt -O3 --enable-bulk-memory --enable-sign-ext --enable-nontrapping-float-to-int --enable-mutable-globals \
    --enable-multivalue --enable-reference-types --strip-debug --strip-producers "$raw" -o "$out/planner.wasm"
else
  cp "$raw" "$out/planner.wasm"
fi
cp web/index.html web/planner.css web/planner.js web/view3d.js web/shapes.js web/charts.js web/worker.js "$out/"
commit=$(git rev-parse --verify -q HEAD 2>/dev/null) || commit=none  # (none: the repository has no commit yet)
dirty=$(git status --porcelain -- . 2>/dev/null | head -1)
sha=$(sha256sum "$out/planner.wasm" | cut -d' ' -f1)
cat > "$out/BUILD.json" <<EOF
{
  "source": "splatweave/planner",
  "commit": "$commit",
  "modified": $([ -n "$dirty" ] && echo true || echo false),
  "wasm_sha256": "$sha",
  "rustc": "$(rustc --version)",
  "built_by": "planner/build.sh"
}
EOF
ls -l "$out"
