#!/usr/bin/env bash
# Downloads the prebuilt model files into models/files/ and checks them, instead of building them
# with bench/dryrun.sh models. Every machine uses these; rebuild them yourself only when you change
# a model: bash bench/dryrun.sh models (x86_64 only: litert-torch has no ARM wheels).
#   bash models/fetch.sh            every file of the release
#   bash models/fetch.sh FILE...    only these (TrashLocalisation needs one)
# Files already in models/files/ with the right checksum are skipped.
set -euo pipefail
TAG="models-v2"  # new release + bump this whenever manifest.yaml changes (edgetrash refuses mismatched files)
cd "$(dirname "${BASH_SOURCE[0]}")"
# curl, not gh: no login, and Ubuntu 22.04's gh (2.4.0) has no --clobber (problems.md)
url=https://github.com/TrashRobotEdge/EdgeTrash/releases/download/$TAG
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL --retry 3 "$url/SHA256SUMS" -o "$tmp/all"
if [ $# -gt 0 ]; then
  # keep the lines of the asked files
  for f in "$@"; do awk -v f="$f" '$2 == f' "$tmp/all"; done >"$tmp/SHA256SUMS"
  [ "$(wc -l <"$tmp/SHA256SUMS")" -eq $# ] || { echo "[XX] not all of '$*' are in release $TAG"; exit 1; }
else
  mv "$tmp/all" "$tmp/SHA256SUMS"
fi
mkdir -p files
while read -r sum f; do
  (cd files && echo "$sum  $f" | sha256sum -c --status 2>/dev/null) && continue  # already there
  curl -fsSL --retry 3 "$url/$f" -o "$tmp/$f"
  (cd "$tmp" && echo "$sum  $f" | sha256sum -c --quiet)  # checked before it lands in files/
  mv "$tmp/$f" files/
done <"$tmp/SHA256SUMS"
echo "[ok] $(grep -c . "$tmp/SHA256SUMS") model files from release $TAG in models/files/"
