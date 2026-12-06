#!/usr/bin/env bash
# Downloads the Free Spoken Digit Dataset (about 10 MB) into data/fsdd.
set -euo pipefail
dest="${1:-data/fsdd}"
if [ -d "$dest/recordings" ]; then
  echo "already have $(ls "$dest/recordings" | wc -l) recordings in $dest"
  exit 0
fi
mkdir -p "$(dirname "$dest")"
git clone --depth 1 https://github.com/Jakobovski/free-spoken-digit-dataset "$dest"
echo "got $(ls "$dest/recordings" | wc -l) recordings"
