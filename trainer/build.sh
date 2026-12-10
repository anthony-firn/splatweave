#!/bin/bash
# Builds trainer.wasm and copies the page into a site folder.
#   ./build.sh [site folder]   (default: the site worktree's public/play/splatweave/trainer)
# The cargo build runs under the shared build lock when one is given in SPLATWEAVE_BUILD_LOCK.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-${SPLATWEAVE_SITE:-site}/public/play/splatweave/trainer}"
lock="${SPLATWEAVE_BUILD_LOCK:-}"
cd "$here"
build=(cargo build -j2 --release --target wasm32-unknown-unknown --lib)
if [ -n "$lock" ]; then flock "$lock" "${build[@]}"; else "${build[@]}"; fi
wasm=target/wasm32-unknown-unknown/release/splatweave_trainer.wasm
mkdir -p "$out"
if command -v wasm-opt >/dev/null; then
  wasm-opt -O3 --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals \
    --strip-debug --strip-producers "$wasm" -o "$out/trainer.wasm"
else
  cp "$wasm" "$out/trainer.wasm"
fi
cp web/index.html web/trainer.css web/trainer.js web/chart.js web/worker.js web/splatweave.js web/splatweave-worker.js "$out/"
commit="$(git -C "$here" rev-parse --verify -q HEAD || echo none)"
modified=false
[ -n "$(git -C "$here" status --porcelain -- . 2>/dev/null)" ] && modified=true
cat > "$out/BUILD.json" <<EOF
{
  "source": "splatweave/trainer",
  "commit": "$commit",
  "modified": $modified,
  "wasm_sha256": "$(sha256sum "$out/trainer.wasm" | cut -d' ' -f1)",
  "rustc": "$(rustc --version)",
  "built_by": "trainer/build.sh"
}
EOF
ls -l "$out"
