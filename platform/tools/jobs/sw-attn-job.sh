#!/bin/bash
# Attention kernels on the RTX 3050 (gq, ~3 min): run 1 without the f16 toggle (the tiled f32 kernels), run 2 with
# --enable-dawn-features=vulkan_enable_f16_on_nvidia (shader-f16? then f16 matmul and the subgroup-matrix kernels).
# Each: adapter info, every kernel checked against numpy, a warm-up, then the timings, the card sampled each second.
J=${SW_TMP:-${XDG_CACHE_HOME:-$HOME/.cache}/splatweave}  # (locks and signals: a folder of the user's own)
mkdir -p -m 700 "$J"
[ -d "$J" ] && [ ! -L "$J" ] && [ -O "$J" ] && [ $((0$(stat -c %a "$J") & 022)) -eq 0 ] \
  || { echo "$J: not a folder of your own that only you can write to (set SW_TMP to one)" >&2; exit 1; }
[ -e "$J/gpu.want" ] && exit 75
[ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 4 ] || exit 75
cd "$(dirname "$0")/../.." || exit 1
CH=$HOME/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome
T=$(date +%Y%m%d-%H%M%S)
flock "$J/browser.lock" timeout 600 python3 -u tools/probe_run.py --backend gpu --mode attention --warm 30 --chrome "$CH" --out results/attn-gpu-$T-plain.json
echo "run 1 exit $?"
[ -e "$J/gpu.want" ] && { echo "gpu.want: stopping before run 2"; exit 0; }
flock "$J/browser.lock" timeout 600 python3 -u tools/probe_run.py --backend gpu --mode attention --warm 10 --chrome "$CH" --flag=--enable-dawn-features=vulkan_enable_f16_on_nvidia --out results/attn-gpu-$T-f16.json
echo "run 2 exit $?"
