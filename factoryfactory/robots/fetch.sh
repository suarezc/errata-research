#!/bin/bash
# Fetches the description of the arm the benchmark's cell uses, the SO-101, from MuJoCo Menagerie
# (https://github.com/google-deepmind/mujoco_menagerie) at one fixed commit. It lands in robots/so101/ with its licence.
# The description is other people's work under its own licence and is not kept in this repository.
#   robots/fetch.sh [CHECKOUT]     CHECKOUT is an existing clone of the Menagerie, if there is one
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
commit=79a68d4
src="${1:-$(mktemp -d)/mujoco_menagerie}"
if [ ! -d "$src" ]; then
  git clone -q https://github.com/google-deepmind/mujoco_menagerie.git "$src"
fi
git -C "$src" checkout -q "$commit"
grep -v '^#' "$here/presets.tsv" | while IFS=$'\t' read -r id folder file title note; do
  to="$here/$id"
  rm -rf "$to"
  mkdir -p "$to"
  # The description files and their meshes; not the pictures, the example scenes or the MJX variants.
  (cd "$src/$folder" && find . -type f ! -name '*.png' ! -name 'scene*.xml' ! -name 'mjx_*' ! -name '*.patch' ! -name 'CHANGELOG.md' ! -name 'README.md' -print0 | cpio -0 -pdm --quiet "$to")
  licence="$(grep -m1 -E 'Apache License|MIT License|BSD 3-Clause|BSD 2-Clause|Redistribution and use' "$to/LICENSE" | sed -E 's/^ +//; s/Redistribution and use.*/BSD-style/')"
  printf '{"title": "%s", "note": "%s", "file": "%s", "source": "MuJoCo Menagerie %s, %s", "licence": "%s"}\n' "$title" "$note" "$file" "$commit" "$folder" "$licence" > "$to/preset.json"
  echo "$id: $(find "$to" -type f | wc -l) files, $(du -sh "$to" | cut -f1)"
done
