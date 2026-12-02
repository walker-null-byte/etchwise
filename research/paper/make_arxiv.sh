#!/usr/bin/env bash
# Build the arXiv upload: comment-free main.tex + main.bbl (arXiv publishes the source, comments included).
set -euo pipefail
cd "$(dirname "$0")"
out=../../build/arxiv; rm -rf "$out"; mkdir -p "$out/src"
tectonic -X compile main.tex --keep-intermediates --outdir "$out" >/dev/null 2>&1
# drop full-line comments and trailing comments (keeps escaped \%)
sed -E -e '/^[[:space:]]*%/d' -e 's/([^\\])%.*$/\1/' main.tex > "$out/src/main.tex"
cp "$out/main.bbl" "$out/src/main.bbl"
(cd "$out/src" && tectonic -X compile main.tex >/dev/null 2>&1 && rm -f main.pdf)
tar -C "$out/src" -czf "$out/opentalas-arxiv.tar.gz" main.tex main.bbl
echo "upload: $(realpath "$out/opentalas-arxiv.tar.gz")"; echo "pdf for checking: $(realpath "$out/main.pdf")"
