#!/usr/bin/env bash
# Downloads the prebuilt model files into models/files/ and checks them, instead of building them
# with bench/dryrun.sh models. Needed on ARM (litert-torch has x86_64 Linux wheels only).
#   bash models/fetch.sh
set -euo pipefail
TAG="models-v2"  # new release + bump this whenever manifest.yaml changes (edgetrash refuses mismatched files)
cd "$(dirname "${BASH_SOURCE[0]}")"
# curl, not gh: no login, and Ubuntu 22.04's gh (2.4.0) has no --clobber (problems.md)
url=https://github.com/TrashRobotEdge/EdgeTrash/releases/download/$TAG
tmp=$(mktemp -d)
curl -fsSL --retry 3 "$url/SHA256SUMS" -o "$tmp/SHA256SUMS"
for f in $(awk '{print $2}' "$tmp/SHA256SUMS"); do curl -fsSL --retry 3 "$url/$f" -o "$tmp/$f"; done
(cd "$tmp" && sha256sum -c --quiet SHA256SUMS)
mkdir -p files && mv "$tmp"/* files/ && rmdir "$tmp"
echo "[ok] $(grep -c . files/SHA256SUMS) model files from release $TAG in models/files/"
