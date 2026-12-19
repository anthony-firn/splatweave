#!/bin/bash
# The subgroup-matrix probe on its own (gq, ~1.5 min): with the f16 toggle, read adapter.info.subgroupMatrixConfigs,
# check the subgroup-matrix attention kernel against numpy, one short timing (attention mode, 5 s warm-up).
J=${SW_TMP:-${XDG_CACHE_HOME:-$HOME/.cache}/splatweave}  # (locks and signals: a folder of the user's own)
mkdir -p -m 700 "$J"
[ -d "$J" ] && [ ! -L "$J" ] && [ -O "$J" ] && [ $((0$(stat -c %a "$J") & 022)) -eq 0 ] \
  || { echo "$J: not a folder of your own that only you can write to (set SW_TMP to one)" >&2; exit 1; }
[ -e "$J/gpu.want" ] && exit 75
[ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 4 ] || exit 75
cd "$(dirname "$0")/../.." || exit 1
CH=$HOME/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome
flock "$J/browser.lock" timeout 600 python3 -u tools/probe_run.py --backend gpu --mode attention --warm 5 --chrome "$CH" --flag=--enable-dawn-features=vulkan_enable_f16_on_nvidia --out results/sgm-gpu-$(date +%Y%m%d-%H%M%S).json
echo "sgm exit $?"
