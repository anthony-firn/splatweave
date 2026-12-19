#!/bin/bash
# Phase 0 follow-up: does a Dawn toggle expose shader-f16 on the RTX 3050? (adapter info only, with and without it)
J=${SW_TMP:-${XDG_CACHE_HOME:-$HOME/.cache}/splatweave}  # (locks and signals: a folder of the user's own)
mkdir -p -m 700 "$J"
[ -d "$J" ] && [ ! -L "$J" ] && [ -O "$J" ] && [ $((0$(stat -c %a "$J") & 022)) -eq 0 ] \
  || { echo "$J: not a folder of your own that only you can write to (set SW_TMP to one)" >&2; exit 1; }
[ -e "$J/gpu.want" ] && exit 75
[ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 4 ] || exit 75
cd "$(dirname "$0")/../.." || exit 1
CH=$HOME/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome
T=$(date +%Y%m%d-%H%M%S)
TOG=--flag=--enable-dawn-features=vulkan_enable_f16_on_nvidia
flock "$J/browser.lock" timeout 300 python3 -u tools/probe_run.py --backend gpu --mode info --chrome "$CH" --out results/f16-info-plain-$T.json
flock "$J/browser.lock" timeout 300 python3 -u tools/probe_run.py --backend gpu --mode info --chrome "$CH" $TOG --out results/f16-info-toggle-$T.json
echo "job done $(date +%H:%M:%S)"
