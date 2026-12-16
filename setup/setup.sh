#!/usr/bin/env bash
# One setup script for every device. Asks which config, installs exactly that, checks it,
# then runs a smoke test. Safe to re-run: it only adds what is missing.
#
#   bash setup/setup.sh                          # menu
#   bash setup/setup.sh --config pi5-hailo       # no menu
#   bash setup/setup.sh --config vm-hailo --dfc ~/Downloads/hailo_dataflow_compiler-3.33.0-py3-none-linux_x86_64.whl
#   options: --yes (no questions, sudo must not ask a password)
#
# Versions are pinned in pyproject.toml. What each config does: setup/README.md.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIGS=(pi4-cpu pi5-cpu pi5-hailo oak vm-dev vm-hailo)
TORCH_INDEX="https://download.pytorch.org/whl/cpu"
HAILO_ZOO_TAG="v2.17"  # Hailo Model Zoo: pairs with DFC 3.33.0 / HailoRT 4.23.0
CONFIG="" YES=0 DFC=""
export PYTHONPATH=""            # a sourced ROS setup leaks its packages into our venv otherwise
export PYTHONIOENCODING=utf-8  # output and logs stay UTF-8 whatever the locale (some VMs default Python to latin-1)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --dfc) DFC="$2"; shift 2 ;;
    --yes) YES=1; shift ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
ok()   { printf '  [ok] %s\n' "$*"; }
warn() { printf '  \033[33m[!!] %s\033[0m\n' "$*"; }
die()  { printf '  \033[31m[XX] %s\033[0m\n' "$*"; exit 1; }
SUDO="sudo"; [[ $YES == 1 ]] && SUDO="sudo -n"

pick_config() {
  [[ -n "$CONFIG" ]] && return
  [[ -t 0 ]] || die "no terminal to ask which config: pass --config <one of: ${CONFIGS[*]}>"
  echo "Which config is this machine? (details: setup/README.md)"
  select CONFIG in "${CONFIGS[@]}"; do [[ -n "$CONFIG" ]] && break; done
}

board() { { tr -d '\0' < /proc/device-tree/model; } 2>/dev/null || echo "not a Raspberry Pi"; }

check_board() {  # $1 = "4" or "5": refuse to set up a Pi 5 config on a Pi 4 by mistake
  board | grep -q "Raspberry Pi $1" || die "this config is for a Raspberry Pi $1, this machine is: $(board)"
  ok "board: $(board)"
  grep -q 'VERSION_CODENAME=trixie' /etc/os-release || warn "not Raspberry Pi OS Trixie (protocol: same OS on every Pi, docs/decisions/0001)"
}

apt_install() {
  local missing=()
  for p in "$@"; do dpkg -s "$p" &>/dev/null || missing+=("$p"); done
  [[ ${#missing[@]} -eq 0 ]] && { ok "apt: $* already there"; return; }
  local i
  for i in 1 2 3 4 5 6; do  # after boot apt-daily holds apt's locks, and update doesn't wait for its lock (problems.md)
    $SUDO apt-get update -qq && break
    [[ $i == 6 ]] && die "apt-get update failed: see above"
    warn "apt-get update failed, maybe another apt is running: retrying in 20 s"; sleep 20
  done
  $SUDO apt-get -o DPkg::Lock::Timeout=600 install -y -qq "${missing[@]}"
  ok "apt: installed ${missing[*]}"
}

make_venv() {  # $1 = venv dir, $2 = extra venv flags, $3 = python
  local py="${3:-python3}"
  "$py" -c "import ensurepip" 2>/dev/null || apt_install "$py-venv"  # Debian/Ubuntu ship the venv module separately (python3-venv, python3.10-venv)
  [[ -x "$1/bin/pip" ]] || "$py" -m venv ${2:-} "$1"  # bin/pip: a run stopped mid-venv leaves one without it
  "$1/bin/pip" install -q --upgrade "pip==25.3"
  ok "venv: $1 ($("$1/bin/python" --version))"
}

pip_extras() {  # $1 = extras, rest = extra pip args
  local extras="$1"; shift
  (cd "$REPO" && .venv/bin/pip install -q -e ".[$extras]" "$@") || die "pip install failed: see the error above"
  ok "pip: edgetrash[$extras]"
}

performance_governor() {  # lasts until reboot; run.py warns if it is not set (Benchmarking p.28)
  local f
  for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance | $SUDO tee "$f" >/dev/null; done
  ok "CPU governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) (until reboot: re-run this script after a reboot)"
}

versions() {
  say "Versions (also written into every results meta.json)"
  echo "  $(grep PRETTY_NAME /etc/os-release | cut -d= -f2) · kernel $(uname -r) · $(board)"
  (cd "$REPO" && .venv/bin/pip list 2>/dev/null | grep -i -E '^(numpy|opencv-python-headless|onnxruntime|ai-edge-litert|depthai|apache-tvm|torch|ultralytics|litert-torch) ' | sed 's/^/  /') || true
}

pi_data() {  # model files (GitHub release) + COCO eval images (cocodataset.org), sha256-checked, skipped when already there
  apt_install curl
  bash "$REPO/models/fetch.sh" || die "model download failed: is the Pi on the internet (hotspot)?"
  python3 "$REPO/data/coco_eval.py" fetch || die "COCO images not fetched: is the Pi on the internet (hotspot)?"
}

smoke() {
  say "Smoke test: a few frames of every variant this config can run"
  (cd "$REPO" && .venv/bin/python bench/smoke.py --config "bench/configs/$CONFIG.yaml")
}

pi_cpu() {
  check_board "$1"
  apt_install python3-dev
  # Pi 5: pi5-cpu and pi5-hailo share this venv, and Hailo's Python binding only comes from apt
  make_venv "$REPO/.venv" "$([[ $1 == 5 ]] && echo --system-site-packages)"
  pip_extras "onnx,tflite,tvm,bench"
  performance_governor
}

pi5_hailo() {
  check_board 5
  apt_install python3-dev dkms hailo-all
  # HailoRT version is a fixed factor (protocol): a routine apt upgrade must not move it
  $SUDO apt-mark hold hailort python3-hailort hailort-pcie-driver >/dev/null && ok "apt: HailoRT held at $(dpkg-query -W -f='${Version}' hailort)" ||
    warn "apt-mark hold failed: check dpkg -l | grep hailo and fix the package names in setup.sh"
  hailortcli fw-control identify &>/dev/null || die "Hailo not answering. First install needs a reboot: sudo reboot, then re-run this script"
  ok "hailo: $(hailortcli fw-control identify | grep -i -E 'firmware version|device architecture' | tr -s ' ' | paste -sd' ')"
  echo "  PCIe link (recorded, not changed: docs/protocol.md step 5): $($SUDO lspci -vv 2>/dev/null | grep -A40 -i hailo | grep -m1 LnkSta: | xargs || echo unknown)"
  make_venv "$REPO/.venv" --system-site-packages  # sees the apt python3-hailort binding
  grep -q "include-system-site-packages = true" "$REPO/.venv/pyvenv.cfg" ||
    die ".venv was made without system packages: rm -rf $REPO/.venv and re-run"
  pip_extras "onnx,tflite,bench"
  "$REPO/.venv/bin/python" -c "import hailo_platform" || die "hailo_platform not importable from the venv"
  performance_governor
}

oak() {
  apt_install python3-dev usbutils
  local rule=/etc/udev/rules.d/80-movidius.rules
  if [[ ! -f $rule ]]; then  # DepthAI needs USB access without root
    echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | $SUDO tee $rule >/dev/null
    $SUDO udevadm control --reload-rules && $SUDO udevadm trigger
    ok "udev rule for the OAK written: unplug and replug the camera"
  fi
  make_venv "$REPO/.venv"
  pip_extras "oak,onnx,bench"
  "$REPO/.venv/bin/python" -c "import depthai as d; n=len(d.Device.getAllAvailableDevices()); print(f'  [ok] OAK devices found: {n}') if n else print('  [!!] no OAK found: plug it into a blue USB 3 port')"
  echo "  USB tree (OAK must show 5000M = USB 3, Benchmarking p.6):"; lsusb -t | sed 's/^/    /'
  # not every machine running this config has cpufreq (a VM or laptop): performance_governor would fail there
  if [[ -d /sys/devices/system/cpu/cpu0/cpufreq ]]; then performance_governor; fi
}

vm_dev() {
  apt_install python3-dev curl unzip  # COCO and models/fetch.sh download with curl
  make_venv "$REPO/.venv"
  if [[ $(uname -m) == x86_64 ]]; then
    pip_extras "models,onnx,tflite,bench,dev" --extra-index-url "$TORCH_INDEX"  # no tvm: conflicts with litert-torch. No oak: no OAK on the VM
  else  # litert-torch (export) only ships x86_64 Linux wheels: measure only, with the released models
    warn "$(uname -m): no export tools here, using the prebuilt models (skip bench/dryrun.sh models)"
    pip_extras "onnx,tflite,bench,dev"
    bash "$REPO/models/fetch.sh"
  fi
  (cd "$REPO" && .venv/bin/pre-commit install >/dev/null && ok "pre-commit hook installed")
  if [[ ! -d "$REPO/data/coco/val2017" ]]; then
    local yn=y; [[ $YES == 1 ]] || read -r -p "  Download COCO val2017 (1 GB) for the dry run? [y/N] " yn
    if [[ $yn == [yY]* ]]; then
      mkdir -p "$REPO/data/coco" && cd "$REPO/data/coco"
      curl -fL --retry 5 -O http://images.cocodataset.org/zips/val2017.zip
      curl -fL --retry 5 -O http://images.cocodataset.org/annotations/annotations_trainval2017.zip
      unzip -q val2017.zip && unzip -q annotations_trainval2017.zip annotations/instances_val2017.json
      rm val2017.zip annotations_trainval2017.zip && cd "$REPO"
    fi
  fi
  if [[ -d "$REPO/data/coco/val2017" ]]; then
    (cd "$REPO" && .venv/bin/python data/coco_splits.py >/dev/null && .venv/bin/python data/coco_eval.py make >/dev/null &&
      ok "COCO splits + eval annotation subset written")
  fi
}

vm_hailo() {  # compiler only: no smoke test (nothing runs without the chip)
  [[ $(uname -m) == x86_64 ]] || die "the Hailo compiler needs an x86_64 machine, this one is $(uname -m)"
  [[ -f "$DFC" ]] || die "give the Dataflow Compiler wheel: --dfc <path to hailo_dataflow_compiler-3.33.0-...whl> (how to get it: setup/README.md)"
  apt_install python3.10-dev python3-tk graphviz libgraphviz-dev
  make_venv "$REPO/.venv-hailo" "" python3.10
  "$REPO/.venv-hailo/bin/pip" install -q "$DFC"
  # Hailo's documented install: a clone + pip install -e (a pip install from the git URL drops its
  # postprocess_config/). --no-build-isolation: its setup.py checks the DFC is installed.
  local zoo="$REPO/.venv-hailo/src/hailo_model_zoo"
  if [[ ! -d "$zoo" ]]; then
    git clone -q --depth 1 --branch "$HAILO_ZOO_TAG" https://github.com/hailo-ai/hailo_model_zoo.git "$zoo"
  fi
  "$REPO/.venv-hailo/bin/pip" install -q "setuptools==75.8.0" "wheel==0.48.0"  # Ubuntu 22.04 venvs ship 59.6: no editable installs
  "$REPO/.venv-hailo/bin/pip" install -q --no-build-isolation -e "$zoo"
  # edgetrash without deps: the DFC pins numpy 1.26.4 and the zoo brings its own OpenCV, ours would upgrade numpy
  (cd "$REPO" && .venv-hailo/bin/pip install -q --no-deps -e .)
  "$REPO/.venv-hailo/bin/python" -c "import cv2, numpy, yaml, hailo_sdk_client" || die "Hailo venv broken: see the pip output above"
  ok "$("$REPO/.venv-hailo/bin/pip" list 2>/dev/null | grep -i -E '^hailo' | tr -s ' ' | paste -sd',')"
}

pick_config
say "Config: $CONFIG"
case "$CONFIG" in
  pi4-cpu)   pi_cpu 4; pi_data ;;
  pi5-cpu)   pi_cpu 5; pi_data ;;
  pi5-hailo) pi5_hailo; pi_data ;;
  oak)       oak; pi_data ;;
  vm-dev)    vm_dev ;;
  vm-hailo)  vm_hailo; exit 0 ;;
  *) die "unknown config $CONFIG (one of: ${CONFIGS[*]})" ;;
esac
versions
smoke || warn "smoke test failed: see above, then docs/problems.md"
say "Next: nohup bash bench/device.sh $CONFIG --reps 1 > device.log 2>&1 &   then log out (setup/README.md)"
