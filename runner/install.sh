#!/bin/sh
# Splatweave runner: installer for Linux with an NVIDIA GPU (6 GB or more).
#
# Please read this file before you run it. Recommended:
#   download the runner folder (or the release archive), then
#   less runner/install.sh            # read it
#   sh runner/install.sh              # run it; add --dry-run first to see what it would fetch
#
# What it does, in order. Nothing is written outside --prefix and the one link in --bin-dir. No sudo, no telemetry.
#   1. Checks the machine: Linux on x86_64, an NVIDIA driver 525.60 or newer (nvidia-smi), free disk.
#   2. Fetches uv 0.13.10 (a Python package manager, 17 MB) from its GitHub release into PREFIX/uv and checks the
#      archive's SHA-256 before unpacking it (SPLATWEAVE_UV=/path/to/uv uses one you have instead).
#   3. Makes an isolated environment, PREFIX/env, with its own Python 3.12 (uv-managed, in PREFIX/python), and
#      installs the exact package set in requirements/linux-cu124.txt: torch 2.6.0 built for CUDA 12.4, gsplat 1.5.3,
#      diffusers, the GGUF reader and the rest. Every file is checked against the SHA-256 in that list.
#   4. gsplat publishes ready-made GPU kernels only for Python 3.10 with torch up to 2.4, so its kernels are compiled
#      once here (18 minutes with one compiler job on a busy 16-thread laptop; 2 jobs by default, MAX_JOBS=N to change;
#      each job takes up to 1.6 GB of RAM). That needs NVIDIA's CUDA compiler: an installed
#      CUDA 12.x toolkit is used if there is one; otherwise nvcc 12.4 is fetched from the conda `nvidia` channel
#      (checksum-pinned, about 67 MB, under NVIDIA's CUDA EULA, which is shown first) into PREFIX/cuda. A C++ compiler
#      (g++ 9 to 13) must be installed: on Ubuntu/Debian `sudo apt install g++`.
#   5. Puts a `splatweave` command in --bin-dir (default ~/.local/bin) and runs `splatweave doctor --brief`, which does
#      not use the GPU (another program may be using it); `splatweave doctor` afterwards runs the GPU test.
#
# Sizes, measured on a fresh install: 3.3 GB downloaded, 6.0 GB installed (most of it torch and NVIDIA's CUDA
# libraries), plus about 0.3 GB for nvcc and the compiled kernels. Takes about 4 minutes on a fast connection.
# Models are separate (27 GB for the default set): `splatweave models` lists them with sizes and licences.
#
# Options:
#   --prefix DIR          where everything goes (default: $SPLATWEAVE_HOME or ~/.local/share/splatweave)
#   --bin-dir DIR         where the `splatweave` link goes (default: ~/.local/bin); --no-link to skip it
#   --light               only the UI, the doctor and the model downloader (standard library only, 150 MB with
#                         its own Python); no GPU stack. Works on any Linux, also without a GPU.
#   --dry-run             check the machine and resolve the package set, install nothing
#   --no-kernels          skip step 4 (run `splatweave doctor --build-kernels` later)
#   --accept-nvidia-eula  do not ask before fetching nvcc in step 4 (you have read the EULA)
#   --keep-cache          keep uv's download cache (PREFIX/cache) after installing
#
# Other ways to install (then run `splatweave doctor --build-kernels` once). Neither checks the SHA-256 list:
#   uv tool install --python 3.12 --with-requirements runner/requirements/linux-cu124.txt ./runner   (same versions)
#   pipx install --python python3.12 "./runner[gpu]"                     (direct dependencies pinned, the rest free)
# Light (no GPU stack): `uv tool install ./runner` or `pipx install ./runner`.
#
# Windows: not built yet. What it would take:
#   - WSL 2 (Ubuntu) with the Windows NVIDIA driver (it exposes CUDA inside WSL; do not install a Linux driver in WSL):
#     this script should then work unchanged inside WSL, with projects and models on the Linux side (\\wsl$ paths
#     are slow for 10+ GB model files). Needs testing on a real machine.
#   - Native Windows: PyPI's Windows torch is CPU-only, so torch must come from https://download.pytorch.org/whl/cu124
#     (a second lock file, win_amd64); gsplat has a prebuilt win_amd64 wheel only for Python 3.10 + torch 2.4, else
#     its kernels need Visual Studio Build Tools (MSVC) plus the CUDA toolkit; an install.ps1 doing steps 1-5.
#   - The UI binds 127.0.0.1 on every platform; Windows Defender may ask once about the local port.
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
UV_VERSION=0.13.10
UV_SHA256_X86_64=bf65ac1a0af10f92c522d91ac096c7c0a39657647b155577e7836c2cbbb4526c
UV_SHA256_AARCH64=14590f644805a6234ffe071154340669e38137f38e60aa9629690119704107d2
LOCK="$HERE/requirements/linux-cu124.txt"
MIN_DRIVER=525.60

PREFIX=${SPLATWEAVE_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/splatweave}
BIN_DIR="$HOME/.local/bin"
LINK=1 LIGHT=0 DRY=0 KERNELS=1 EULA="" KEEP_CACHE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX=$2; shift ;;
    --bin-dir) BIN_DIR=$2; shift ;;
    --no-link) LINK=0 ;;
    --light) LIGHT=1 ;;
    --dry-run) DRY=1 ;;
    --no-kernels) KERNELS=0 ;;
    --accept-nvidia-eula) EULA=--accept-nvidia-eula ;;
    --keep-cache) KEEP_CACHE=1 ;;
    -h|--help) sed -n '2,/^set -eu/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done
case "$PREFIX" in /*) ;; *) PREFIX="$(pwd)/$PREFIX" ;; esac

say() { printf '%s\n' "$*"; }
fail() { printf 'install.sh: %s\n' "$*" >&2; exit 1; }
# version a >= version b, numerically per dot-separated part
version_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -t. -k1,1n -k2,2n -k3,3n | head -n1)" = "$2" ]; }
free_gb() { df -Pk "$1" | awk 'NR==2 {printf "%d", $4 / 1048576}'; }

# 1. The machine ----------------------------------------------------------------------------------------------------
[ "$(uname -s)" = Linux ] || fail "this installer is for Linux (see the Windows notes at the top of this file)"
ARCH=$(uname -m)
case "$ARCH" in
  x86_64) UV_SHA256=$UV_SHA256_X86_64 ;;
  aarch64) UV_SHA256=$UV_SHA256_AARCH64
           [ "$LIGHT" = 1 ] || fail "the GPU stack is built for x86_64 only; use --light on $ARCH" ;;
  *) fail "unsupported CPU type: $ARCH" ;;
esac
if [ "$LIGHT" = 0 ]; then
  command -v nvidia-smi >/dev/null 2>&1 || fail "no NVIDIA driver found (nvidia-smi). Install the driver, or use --light"
  GPU=$(nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader,nounits | head -n1)
  DRIVER=$(printf '%s' "$GPU" | cut -d, -f2 | tr -d ' ')
  VRAM=$(printf '%s' "$GPU" | cut -d, -f3 | tr -d ' ')
  say "GPU: $(printf '%s' "$GPU" | cut -d, -f1), driver $DRIVER, $VRAM MiB"
  version_ge "$DRIVER" "$MIN_DRIVER" || fail "driver $DRIVER is older than $MIN_DRIVER, which CUDA 12.4 needs: update the NVIDIA driver"
  [ "$VRAM" -ge 5800 ] || say "warning: $VRAM MiB of GPU memory; the video model needs about 6 GB. The rest will install."
  [ "$KERNELS" = 0 ] || command -v g++ >/dev/null 2>&1 || command -v c++ >/dev/null 2>&1 \
    || fail "no C++ compiler (g++) found; gsplat's kernels need one: sudo apt install g++ (or use --no-kernels)"
fi
mkdir -p "$PREFIX"
NEED=1; [ "$LIGHT" = 1 ] || NEED=8
[ "$(free_gb "$PREFIX")" -ge "$NEED" ] || fail "$(free_gb "$PREFIX") GB free at $PREFIX; need about $NEED GB"

# 2. uv ---------------------------------------------------------------------------------------------------------------
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PREFIX/cache}"    # same disk as the environment, so files are hard-linked, not copied
export UV_PYTHON_INSTALL_DIR="$PREFIX/python"
export UV_NO_CONFIG=1                                  # no index or setting from elsewhere on this machine applies
unset UV_INDEX_URL UV_EXTRA_INDEX_URL UV_INDEX UV_DEFAULT_INDEX PIP_INDEX_URL PIP_EXTRA_INDEX_URL 2>/dev/null || true
# Always the pinned uv (a different uv on PATH could lack the options used below), unless SPLATWEAVE_UV names one.
UV=${SPLATWEAVE_UV:-$PREFIX/uv/uv}
if [ ! -x "$UV" ]; then
  say "Fetching uv $UV_VERSION ..."
  mkdir -p "$PREFIX/uv"
  ARCHIVE="$PREFIX/uv/uv.tar.gz"
  curl --proto '=https' --tlsv1.2 -fsSL -o "$ARCHIVE" \
    "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$ARCH-unknown-linux-gnu.tar.gz"
  printf '%s  %s\n' "$UV_SHA256" "$ARCHIVE" | sha256sum -c --quiet - || { rm -f "$ARCHIVE"; fail "uv archive checksum mismatch"; }
  tar -xzf "$ARCHIVE" -C "$PREFIX/uv" --strip-components=1 --no-same-owner
  rm -f "$ARCHIVE"
  UV="$PREFIX/uv/uv"
fi
say "uv: $("$UV" --version)"

# 3. The environment --------------------------------------------------------------------------------------------------
ENV="$PREFIX/env"
PY="$ENV/bin/python"
if [ "$DRY" = 1 ]; then
  if [ "$LIGHT" = 1 ]; then
    say "Dry run: would install the runner from $HERE into $ENV (standard library only)."
  else
    say "Dry run: resolving $LOCK ..."
    "$UV" pip compile --quiet --python-version 3.12 --python-platform x86_64-manylinux_2_28 --generate-hashes \
      --no-header --no-annotate "$HERE/requirements/gpu.in" -c "$LOCK" -o /dev/null
    say "$(grep -c '^[A-Za-z]' "$LOCK") packages, every one pinned with SHA-256; would install into $ENV"
  fi
  [ "$KEEP_CACHE" = 1 ] || rm -rf "$UV_CACHE_DIR"
  exit 0
fi
[ -x "$PY" ] || "$UV" venv --quiet --managed-python --python 3.12 "$ENV"
if [ "$LIGHT" = 0 ]; then
  say "Installing the GPU stack (about 3.3 GB to download) ..."
  "$UV" pip sync --python "$PY" --require-hashes "$LOCK"
fi
"$UV" pip install --quiet --python "$PY" --no-deps --reinstall-package splatweave "$HERE"

# 4. gsplat's kernels -------------------------------------------------------------------------------------------------
export SPLATWEAVE_HOME="$PREFIX"
if [ "$LIGHT" = 0 ] && [ "$KERNELS" = 1 ]; then
  "$PY" -m splatweave.doctor --build-kernels $EULA
fi

# 5. The command, a check, the size -----------------------------------------------------------------------------------
if [ "$LINK" = 1 ]; then
  mkdir -p "$BIN_DIR"
  # A small launcher rather than a bare link, so the prefix is found again however the command is started.
  printf '#!/bin/sh\nSPLATWEAVE_HOME="${SPLATWEAVE_HOME:-%s}" exec "%s" "$@"\n' "$PREFIX" "$ENV/bin/splatweave" > "$BIN_DIR/splatweave"
  chmod 755 "$BIN_DIR/splatweave"
  case ":$PATH:" in *":$BIN_DIR:"*) ;; *) say "Add $BIN_DIR to your PATH to run \`splatweave\`." ;; esac
fi
"$PY" -m splatweave.doctor --brief || true
[ "$KEEP_CACHE" = 1 ] || rm -rf "$UV_CACHE_DIR"
say "Installed in $PREFIX ($(du -sh "$PREFIX" | cut -f1)). Start with: splatweave ui"
