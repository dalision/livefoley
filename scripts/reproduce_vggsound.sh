#!/bin/bash
# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
usage() {
cat <<'EOF'
Generate the VGGSound-test configurations of the paper table
(hop 008 / 016 / 032 x without / with caption) as equal-length wavs for av-benchmark.

  VIDEOS=/data/vggsound/test_videos GPUS=0,1,2,3 bash scripts/reproduce_vggsound.sh
  JSONL=my_list_with_captions.jsonl              bash scripts/reproduce_vggsound.sh

Environment variables
  VIDEOS   directory of VGGSound test videos named <id>.mp4. Only the 15,234 ids of
           docs/vggsound_test_15234.txt (the evaluated list) are used; missing ones are
           reported. Every clip must cover at least 8.32 s.
  IDS      id list to filter VIDEOS by (default docs/vggsound_test_15234.txt; "" = all files)
  JSONL    alternatively, a jsonl with {"id", "video", "caption"?}; captions enable the
           "w/ text" runs (the paper's Gemini captions are not released)
  OUT      output root (default outputs/vggsound)
  GPUS     comma-separated GPU ids, one worker per GPU (default 0)
  HOPS     default "008 016 032";  TEXTS default "none text"
Exits non-zero if any worker fails; per-shard logs are written next to each run directory.
EOF
}
case "${1:-}" in -h|--help) usage; exit 0 ;; "") ;; *) usage; exit 2 ;; esac
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-outputs/vggsound}
GPUS=${GPUS:-0}
HOPS=${HOPS:-"008 016 032"}
TEXTS=${TEXTS:-"none text"}
IDS=${IDS-docs/vggsound_test_15234.txt}
mkdir -p "$OUT"
if [ -z "${JSONL:-}" ]; then
  if [ -z "${VIDEOS:-}" ]; then echo "set VIDEOS (directory of <id>.mp4) or JSONL; see --help" >&2; exit 2; fi
  JSONL=$OUT/vggsound_test.jsonl
  python - "$VIDEOS" "$JSONL" "$IDS" <<'PY' || exit 2
import json, sys, pathlib
vdir, out, ids = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
vids = {v.stem: v for v in vdir.glob("*.mp4")}
want = [l.strip() for l in open(ids) if l.strip()] if ids else sorted(vids)
missing = [i for i in want if i not in vids]
with open(out, "w") as f:
    for i in want:
        if i in vids:
            f.write(json.dumps({"id": i, "video": str(vids[i].resolve())}) + "\n")
print(f"{len(want) - len(missing)} / {len(want)} listed videos found in {vdir} -> {out}")
if missing:
    print(f"WARNING: {len(missing)} ids missing (e.g. {missing[:3]}); metrics will not be comparable", file=sys.stderr)
if len(want) == len(missing):
    sys.exit(1)
PY
fi
IFS=, read -ra G <<< "$GPUS"; N=${#G[@]}
FEAT=$OUT/features            # Synchformer features, shared by all runs
FAILED=0
for hop in $HOPS; do
  for text in $TEXTS; do
    run=$OUT/${hop}_${text}
    targs=""; [ "$text" = none ] && targs="--no_text"
    if [ "$text" = text ] && ! grep -q '"caption"' "$JSONL"; then
      echo "[skip] $run: $JSONL has no captions"; continue
    fi
    echo "[run] $run"
    pids=()
    for i in "${!G[@]}"; do
      CUDA_VISIBLE_DEVICES=${G[$i]} python inference.py --input "$JSONL" --output "$run" --hop "$hop" \
        --cfg 6.0 --steps 20 --k_inf 0.15 --seed 0 --compile --no_mux --pad_to_sec 9.92 \
        --feature_cache "$FEAT" --shard "$i/$N" --resume $targs > "$run.shard$i.log" 2>&1 &
      pids+=($!)
    done
    for i in "${!pids[@]}"; do
      if ! wait "${pids[$i]}"; then
        FAILED=$((FAILED + 1)); echo "[fail] $run shard $i: see $run.shard$i.log ($(grep -c FAILED "$run.shard$i.log") clip errors)" >&2
      fi
    done
    echo "[done] $run: $(ls "$run"/*.wav 2>/dev/null | wc -l) wavs"
  done
done
if [ "$FAILED" -gt 0 ]; then echo "$FAILED worker(s) failed" >&2; exit 1; fi
echo "all runs finished"
