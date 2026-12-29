#!/usr/bin/env bash
set -euo pipefail

# The caller supplies one shared output directory on every host.  This wrapper
# runs the real Dispatch -> Combine path and enables the per-core stage profile.
# It is a link-window benchmark, not a synthetic byte-rate calculation.
: "${OUTPUT:?set OUTPUT to a shared result directory}"

python3 "$(dirname "$0")/test_combine_l2.py" \
  --shape 4096 640 \
  --tokens 1 32 128 256 448 512 \
  --topk 8 \
  --handle-format put1-dispatch \
  --cache-variant acceptance \
  --stage-profile \
  --stage-iters 3 \
  --warmup 5 --iters 10 --perf-tail 5 \
  --output "$OUTPUT"

python3 "$(dirname "$0")/ep32_link_microbench.py" \
  "$OUTPUT" --output "$OUTPUT/link-windows.csv" \
  --markdown "$OUTPUT/link-windows.md"
