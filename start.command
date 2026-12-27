#!/bin/zsh
# Double-click in Finder, or run ./start.command
set -e
cd "${0:A:h}"
for tool in uv ffmpeg; do
  command -v $tool >/dev/null || { echo "Missing: $tool. Install with: brew install $tool"; exit 1; }
done
uv sync --quiet --no-dev --inexact
if [[ ! -x bin/deep-filter ]]; then
  mkdir -p bin
  curl -fL -o bin/deep-filter.part https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-aarch64-apple-darwin
  echo "4601e7f4e4c03e59a4c5b5000216ef3add3e808799cfccd95e14e83ea4611081  bin/deep-filter.part" | shasum -a 256 -c -
  chmod +x bin/deep-filter.part
  mv bin/deep-filter.part bin/deep-filter
fi
exec .venv/bin/python app/server.py "$@"
