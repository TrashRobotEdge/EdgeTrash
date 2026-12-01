#!/usr/bin/env bash
# Downloads the prebuilt model files into models/files/ and checks them, instead of building them
# with bench/dryrun.sh models. Needed on ARM (litert-torch has x86_64 Linux wheels only).
#   bash models/fetch.sh
set -euo pipefail
TAG="models-v2"  # new release + bump this whenever manifest.yaml changes (edgetrash refuses mismatched files)
cd "$(dirname "${BASH_SOURCE[0]}")"
gh auth status &>/dev/null || { echo "[XX] gh not logged in: gh auth login, then re-run"; exit 1; }
mkdir -p files
gh release download "$TAG" -R TrashRobotEdge/EdgeTrash -D files --clobber
(cd files && sha256sum -c --quiet SHA256SUMS)
echo "[ok] $(grep -c . files/SHA256SUMS) model files from release $TAG in models/files/"
