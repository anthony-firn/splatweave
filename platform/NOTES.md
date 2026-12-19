# Platform notes

## Headless WebGPU on the NVIDIA card: the launch recipe

Only this recipe has reached the RTX 3050 from headless Chrome on this machine, under Linux with a Wayland session and
NVIDIA driver 580.178.04. It worked on 2026-12-07 22:35 and on 2026-12-08 07:43; on 2026-12-08 07:08 it failed without
items 4 and 5. `tools/probe_run.py` does all of it; copy from there.

1. **Browser: Chrome for Testing 156**, Playwright's build:
   `~/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome` (156.0.8078.4).
   Google Chrome 151 stable (`/usr/bin/google-chrome`) gives no NVIDIA adapter headless, whatever the flags.
   `requestAdapter()` returns null with the Vulkan flags and SwiftShader without them; chrome://gpu shows WebGPU
   disabled.
2. **Only the NVIDIA Vulkan driver visible:**
   `VK_ICD_FILENAMES=VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json`.
3. **Flags**, given to Playwright's `launch_persistent_context(fresh temporary profile, headless=True, ...)`:
   ```
   --enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan --disable-vulkan-surface
   --ignore-gpu-blocklist --use-webgpu-power-preference=default-high-performance
   --enable-logging=stderr --v=0
   ```
   Add these so nothing leaves the machine and Chrome does not call home. They did not hide the adapter:
   ```
   --host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1
   --no-first-run --no-default-browser-check --disable-component-update --disable-sync --no-pings
   --disable-domain-reliability --disable-client-side-phishing-detection --safebrowsing-disable-auto-update
   ```
   Serve pages from 127.0.0.1 only.
4. **Run `vulkaninfo --summary` (same environment) just before launching Chrome.**
5. **Ask for the adapter up to 4 times, 3 s apart.** `requestAdapter()` can return null while the GPU process is
   starting. Then check `adapter.info.vendor == "nvidia"`; never time anything on another adapter.

Not yet isolated: whether item 4, the logging flags in item 3, or item 5 is what made the difference on 07:43. The
07:08 failure had none of them, and both successes had items 4 and 3's logging flags. Use all of them until a run
shows otherwise. Since 2026-12-08 the probe records `asked` (attempts and milliseconds) for each adapter request.

What the adapter offers (2026-12-08):
- nvidia / ampere, subgroups of 32;
- `maxBufferSize` 4,294,967,292, `maxStorageBufferBindingSize` 2,147,483,644, workgroup memory 49,152 bytes;
- `timestamp-query` and `chromium-experimental-subgroup-matrix`;
- **no `shader-f16`**.

### WGSL gotcha (2026-12-08)

Give every `var` declared inside a loop an explicit initializer (`var s = array<vec4f, 4>();`, not
`var s: array<vec4f, 4>;`). On SwiftShader in Chrome 156, a `var` without an initializer was not zeroed again on each
iteration: it kept the previous iteration's values, and attention came out wrong (relative error 1.5).

### GPU job rules

One `gq` job that gives up when the weave wants the card or memory is short, holding the browser lock (J is the
folder of the locks and signals, which the job scripts in `tools/jobs/` make and check: the user's own, writable by
nobody else):

```
export J=${SW_TMP:-${XDG_CACHE_HOME:-$HOME/.cache}/splatweave}
"$J/gq" bash -c '[ -e "$J/gpu.want" ] && exit 75;
  [ $(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo) -ge 4 ] || exit 75;
  exec flock "$J/browser.lock" timeout 900 python3 -u YOUR_TEST ...'
```

Retry on exit 75 after a minute. Record the card's temperature, SM clock and power before, after and during every
timing (`probe_run.Thermal` samples nvidia-smi each second). Compare only with c5 numbers taken in the same state. c5's
clips run power-capped at about 35 W, 76-79 °C, SM median 1,312 MHz. Never touch power or fan settings.
