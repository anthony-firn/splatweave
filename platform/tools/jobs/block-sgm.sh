#!/bin/bash
# One Wan block at 18,000 tokens by stage (f32, the tiled attention kernel), then the subgroup-matrix probe: the
# configurations under their Chrome 156 name (adapter.info.subgroupMatrixConfigs) and, if any, the kernel's checks
# and one short timing, with the f16 toggle. Through gq (~3 min); the card sampled each second.
J=${SW_TMP:-${XDG_CACHE_HOME:-$HOME/.cache}/splatweave}  # (locks and signals: a folder of the user's own)
mkdir -p -m 700 "$J"
[ -d "$J" ] && [ ! -L "$J" ] && [ -O "$J" ] && [ $((0$(stat -c %a "$J") & 022)) -eq 0 ] \
  || { echo "$J: not a folder of your own that only you can write to (set SW_TMP to one)" >&2; exit 1; }
[ -e "$J/gpu.want" ] && exit 75
[ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 4 ] || exit 75
cd "$(dirname "$0")/../.." || exit 1
CH=$HOME/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome
T=$(date +%Y%m%d-%H%M%S)
flock "$J/browser.lock" timeout 600 python3 -u tools/probe_run.py --backend gpu --mode block --warm 20 --chrome "$CH" --out results/block-gpu-$T.json
echo "block exit $?"
[ -e "$J/gpu.want" ] && { echo "gpu.want: stopping before the subgroup-matrix run"; exit 0; }
flock "$J/browser.lock" timeout 600 python3 -u tools/probe_run.py --backend gpu --mode attention --warm 5 --chrome "$CH" --flag=--enable-dawn-features=vulkan_enable_f16_on_nvidia --out results/sgm-gpu-$T.json
echo "sgm exit $?"
