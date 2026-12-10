#!/bin/bash
# The subgroup-matrix probe on its own (gq, ~1.5 min): with the f16 toggle, read adapter.info.subgroupMatrixConfigs,
# check the subgroup-matrix attention kernel against numpy, one short timing (attention mode, 5 s warm-up).
J=${SW_TMP:-/tmp/splatweave}
[ -e $J/gpu.want ] && exit 75
[ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 4 ] || exit 75
cd "$(dirname "$0")/../.." || exit 1
CH=$HOME/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome
flock $J/browser.lock timeout 600 python3 -u tools/probe_run.py --backend gpu --mode attention --warm 5 --chrome $CH --flag=--enable-dawn-features=vulkan_enable_f16_on_nvidia --out results/sgm-gpu-$(date +%Y%m%d-%H%M%S).json
echo "sgm exit $?"
