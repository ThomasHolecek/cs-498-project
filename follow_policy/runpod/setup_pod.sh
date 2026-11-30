#!/usr/bin/env bash
# setup_pod.sh
# Installs Isaac Sim 5.1.0 and Isaac Lab v2.3.2 on a RunPod pod.
#
# Run it on every new pod. Finished steps are skipped, so a second run on the
# same network volume only takes a minute or two.
#
# Usage:
#   ACCEPT_NVIDIA_EULA=yes bash setup_pod.sh
#
# Everything heavy goes on the network volume (default /workspace) so it
# survives when the pod is stopped or replaced.

set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
ENV_DIR="$WORKSPACE/env_isaaclab"
LAB_DIR="$WORKSPACE/IsaacLab"
CACHE_DIR="$WORKSPACE/cache"
LOG_DIR="$WORKSPACE/logs"
MARK_DIR="$WORKSPACE/.setup_done"

ISAACSIM_VERSION="5.1.0"
ISAACLAB_TAG="v2.3.2"
TORCH_VERSION="2.7.0"
TORCHVISION_VERSION="0.22.0"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"
PYTHON_VERSION="3.11"

step() { printf '\n==> %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

if [ "$(id -u)" -eq 0 ]; then SUDO=""; else SUDO="sudo"; fi

# ---------------------------------------------------------------- 0. licence
# Isaac Sim asks you to accept the NVIDIA Omniverse License Agreement on its
# first run. This script answers that prompt for you, so you must opt in here.
if [ "${ACCEPT_NVIDIA_EULA:-no}" != "yes" ]; then
  cat >&2 <<'MSG'
Isaac Sim needs you to accept the NVIDIA Omniverse License Agreement.
You can read it on NVIDIA's website (search for its name).
If you accept, run this script again like this:

    ACCEPT_NVIDIA_EULA=yes bash setup_pod.sh
MSG
  exit 1
fi
export OMNI_KIT_ACCEPT_EULA=YES

# ---------------------------------------------------------------- 1. checks
step "Checking the pod"

[ -d "$WORKSPACE" ] || die "$WORKSPACE does not exist. Attach a network volume mounted at /workspace."
touch "$WORKSPACE/.write_test" 2>/dev/null || die "Cannot write to $WORKSPACE."
rm -f "$WORKSPACE/.write_test"

command -v nvidia-smi >/dev/null || die "nvidia-smi not found. This pod has no NVIDIA GPU."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# getconf prints one line, so nothing is cut off mid-pipe. (The old version used
# "ldd | head", which tripped pipefail and broke the version check.)
GLIBC="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')"
GLIBC="${GLIBC:-0.0}"
if [ "$(printf '%s\n' "2.35" "$GLIBC" | sort -V | head -n1)" != "2.35" ]; then
  die "GLIBC is $GLIBC. Isaac Sim's pip package needs 2.35 or newer. Use an Ubuntu 22.04 (or newer) image."
fi
echo "GLIBC $GLIBC is new enough."

CAPS="${NVIDIA_DRIVER_CAPABILITIES:-<not set>}"
echo "NVIDIA_DRIVER_CAPABILITIES is: $CAPS"
case "$CAPS" in
  *all*|*graphics*) ;;
  *) warn "NVIDIA_DRIVER_CAPABILITIES should be 'all'. Set it in the pod's environment variables and restart the pod. Isaac Sim's renderer may fail without it." ;;
esac

FREE_GB="$(df -BG --output=avail "$WORKSPACE" | tail -n1 | tr -dc '0-9')"
echo "Free space on $WORKSPACE: ${FREE_GB} GB"
if [ ! -f "$MARK_DIR/isaacsim" ] && [ "${FREE_GB:-0}" -lt 35 ]; then
  warn "Less than 35 GB free on $WORKSPACE. The install may run out of space."
fi

mkdir -p "$CACHE_DIR" "$LOG_DIR" "$MARK_DIR"

# ---------------------------------------------------------------- 2. system packages
# These live on the container disk, so they are reinstalled on every new pod.
step "Installing system packages"
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update -y -q
$SUDO apt-get install -y -q --no-install-recommends \
  cmake build-essential git curl ca-certificates
# Graphics libraries Isaac Sim loads at start. Missing ones only cost us rendering.
for pkg in libgl1 libglu1-mesa libegl1 libxt6 libxrandr2 libxi6 libxinerama1 \
           libxcursor1 libsm6 libice6 libvulkan1 vulkan-tools; do
  $SUDO apt-get install -y -q --no-install-recommends "$pkg" >/dev/null 2>&1 \
    || warn "Could not install $pkg (continuing)."
done

# ---------------------------------------------------------------- 3. persistent caches
# Isaac Sim builds large caches on first run. Keep them on the volume so the
# slow first start only happens once.
step "Linking caches to the network volume"
link_dir() {
  local target="$1" link="$2"
  mkdir -p "$target" "$(dirname "$link")"
  if [ -L "$link" ]; then return 0; fi
  if [ -e "$link" ]; then mv "$link" "${link}.bak.$(date +%s)"; fi
  ln -s "$target" "$link"
}
link_dir "$CACHE_DIR/ov"                "$HOME/.cache/ov"
link_dir "$CACHE_DIR/nvidia-omniverse"  "$HOME/.nvidia-omniverse"
link_dir "$CACHE_DIR/local-share-ov"    "$HOME/.local/share/ov"
link_dir "$CACHE_DIR/nv"                "$HOME/.nv"
link_dir "$CACHE_DIR/nvidia-glcache"    "$HOME/.cache/nvidia/GLCache"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export UV_CACHE_DIR="$CACHE_DIR/uv"
export UV_LINK_MODE=copy
export UV_PYTHON_INSTALL_DIR="$WORKSPACE/uv-python"

# ---------------------------------------------------------------- 4. Python 3.11 environment
step "Setting up the Python $PYTHON_VERSION environment"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
command -v uv >/dev/null || die "uv did not install."

if [ ! -x "$ENV_DIR/bin/python" ]; then
  uv venv --python "$PYTHON_VERSION" --seed "$ENV_DIR"
fi
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"
python --version
python -m pip install --upgrade pip -q

# ---------------------------------------------------------------- 5. PyTorch and Isaac Sim
if [ ! -f "$MARK_DIR/torch" ]; then
  step "Installing PyTorch $TORCH_VERSION"
  python -m pip install -U "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX"
  touch "$MARK_DIR/torch"
else
  step "PyTorch already installed"
fi

if [ ! -f "$MARK_DIR/isaacsim" ]; then
  step "Installing Isaac Sim $ISAACSIM_VERSION (large download, be patient)"
  python -m pip install "isaacsim[all,extscache]==$ISAACSIM_VERSION" --extra-index-url https://pypi.nvidia.com
  touch "$MARK_DIR/isaacsim"
else
  step "Isaac Sim already installed"
fi

# ---------------------------------------------------------------- 6. Isaac Lab
if [ ! -d "$LAB_DIR/.git" ]; then
  step "Cloning Isaac Lab $ISAACLAB_TAG"
  git clone --branch "$ISAACLAB_TAG" --depth 1 https://github.com/isaac-sim/IsaacLab.git "$LAB_DIR"
fi

if [ ! -f "$MARK_DIR/isaaclab" ]; then
  step "Installing Isaac Lab with rsl_rl"
  (cd "$LAB_DIR" && ./isaaclab.sh --install rsl_rl)
  touch "$MARK_DIR/isaaclab"
else
  step "Isaac Lab already installed"
fi

# ---------------------------------------------------------------- 7. activation helper
step "Writing $WORKSPACE/activate_isaaclab.sh"
cat > "$WORKSPACE/activate_isaaclab.sh" <<ACT
# Source this file in every new shell:  source $WORKSPACE/activate_isaaclab.sh
export WORKSPACE="$WORKSPACE"
export ISAACLAB_PATH="$LAB_DIR"
export OMNI_KIT_ACCEPT_EULA=YES
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export UV_CACHE_DIR="$CACHE_DIR/uv"
export UV_LINK_MODE=copy
export UV_PYTHON_INSTALL_DIR="$WORKSPACE/uv-python"
export PATH="\$HOME/.local/bin:\$PATH"
source "$ENV_DIR/bin/activate"
ACT

# ---------------------------------------------------------------- 8. lock versions
# Isaac Lab's installer upgrades numpy, pillow and tensordict past what
# Isaac Sim 5.1.0 and PyTorch 2.7.0 accept. Put them back and lock them.
step "Locking package versions and checking the install"
bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/fix_versions.sh"

step "Setup finished"
echo "Next:  bash smoke_test.sh"
