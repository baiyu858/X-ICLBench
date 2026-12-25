#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source=/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets
cache="$PWD/runtime/robodojo_assets"
mkdir -p "$cache"/{Background,Robots,Material,Room}
for file in Background/brown_photostudio_02_4k.hdr; do
  rsync -t -- "$source/$file" "$cache/$file"
done
for directory in Robots/x5 Material/material_0122 Material/material_0564 Room/Simple_Room_nolight; do
  mkdir -p "$cache/$directory"
  rsync -rtl --safe-links -- "$source/$directory/" "$cache/$directory/"
done
# Preserve the complete official asset namespace for relative references.
for directory in . Background Robots Material Room; do
  for child in "$source/$directory"/*; do
    name="${child##*/}"
    target="$cache/$directory/$name"
    [[ -e "$target" || -L "$target" ]] || ln -s -- "$child" "$target"
  done
done
test -s "$cache/Robots/x5/ARX.usd"
test -s "$cache/Background/brown_photostudio_02_4k.hdr"
(
  cd -- "$cache"
  find Background Robots Material Room -type f -print0 | sort -z | xargs -0 sha256sum
) > "$cache/source_sha256.txt"
mv -- "$cache/source_sha256.txt" "$cache/ready.sha256"
