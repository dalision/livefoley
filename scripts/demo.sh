#!/bin/bash
# Run LiveFoley on the 6 shipped example clips (3 with a caption, 3 without).
# Usage: [OUT=outputs/demo] bash scripts/demo.sh [extra inference.py args, e.g. --hop 008 --compile]
set -e
cd "$(dirname "$0")/.."
OUT=${OUT:-outputs/demo}
python inference.py --input examples/demo.jsonl --output "$OUT" "$@"
echo "Outputs (wav + muxed mp4) in $OUT/"
