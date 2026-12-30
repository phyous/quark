#!/usr/bin/env bash
# Download only the model and reference data from Open Duck Playground.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
dest="$root/third_party/Open_Duck_Playground"
commit=b9be205ac64488c23504ca42e5ec790337adeec3
url=https://github.com/apirrone/Open_Duck_Playground.git
model=playground/open_duck_mini_v2
if [[ -e "$dest" ]]; then
    if [[ ! -d "$dest/.git" ]] || [[ "$(git -C "$dest" rev-parse HEAD)" != "$commit" ]]; then
        echo 'A different checkout exists at third_party/Open_Duck_Playground. Move it aside and retry.' >&2
        exit 1
    fi
else
    mkdir -p "$root/third_party"
    tmp="$(mktemp -d "$root/third_party/.fetch-XXXXXXXX")"
    trap 'rm -rf -- "$tmp"' EXIT
    git init -q "$tmp"
    git -C "$tmp" fetch -q --depth=1 "$url" "$commit"
    git -C "$tmp" sparse-checkout init --cone
    git -C "$tmp" sparse-checkout set "$model/xmls" "$model/data"
    git -C "$tmp" checkout -q --detach "$commit"
    mv "$tmp" "$dest"
fi
git -C "$dest" diff --quiet HEAD -- "$model/xmls" "$model/data" || {
    echo 'The upstream model has local changes. Move the checkout aside and retry.' >&2
    exit 1
}
echo "Open Duck Playground model at $commit in $dest"
