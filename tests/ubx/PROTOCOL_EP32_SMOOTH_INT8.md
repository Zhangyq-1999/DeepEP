# EP32 Shared Smooth INT8 admission and correctness

This protocol validates the fix for the EP32 admission failure reported after RSI round 2.
The previous branch rejected `smooth_int8` in `low_latency.cpp` and had a device-side
static assertion in the generic EP32 Dispatch layout. This branch removes that rejection
and implements the same BF16 -> shared INT8 wire conversion used by the EP16 path.

## Code under test

- Branch `agent1/ep32-rsi-round3-smooth-int8`
- Public repository `https://github.com/Zhangyq-1999/DeepEP-Ascend`
- The tested commit must be printed in the result directory.
- EP16 behavior and the EP32 plain BF16/FP8 paths must remain unchanged.

The generic path now does the following when `smooth="shared"`.

1. Loads the shared `[1, H]` FP32 coefficient table once per sender core.
2. Loads each BF16 source row into the existing two-slot input queue.
3. Fuses coefficient multiplication, max-abs reduction, INT8 quantization, and scale
   creation in UB before the common packet tail and transport submission.
4. Reuses the packed row for all TopK routes of the same token.
5. Emits INT8 payload plus one FP32 dynamic scale per expanded row. The receiver uses
   the Smooth INT8 layout and restores the same metadata/output contract as EP16.

No host D2H, pair8 plan, extra barrier, or per-route recomputation is introduced.

## First admission run

Use the existing elastic harness. Run one initialization for the matrix and keep the
same buffer for all cases. For the first result, use one node with 32 ranks if the
machine exposes EP32 locally, or the existing two-node 16-rank-per-node setup.

```bash
python3 tests/elastic/test_ep_low_latency.py \
  --dispatch-only \
  --backend rdma \
  --num-processes 16 \
  --num-nodes 2 \
  --node-rank "$ROCE_NODE_RANK" \
  --master-addr "$MASTER_ADDR" \
  --master-port "$MASTER_PORT" \
  --num-tokens 32 \
  --num-max-tokens-per-rank 512 \
  --hidden 4096 \
  --num-topk 8 \
  --num-experts 640 \
  --dtype bf16 \
  --smooth shared \
  --num-bytes 8589934592 \
  --do-cpu-sync 0 \
  --do-handle-copy 0 \
  --clock-align \
  --clock-align-mode graph \
  --warmup 5 \
  --num-iters 10 \
  --perf-tail 5 \
  --output-dir "$OUTPUT"
```

If the site harness uses a fixed world-size wrapper, keep its launch wrapper and add
only `--smooth shared`. Do not silently fall back to BF16. The output must include
`handle.smooth_int8 == true`, INT8 expanded values, FP32 `[rows, 1]` scales, and
`correctness=passed`.

## Required checks

- Run H3840 and H4096 at BS 1, 32, 128, 256, 448, and 512 after the admission case.
- Keep StaticKernel enabled, SuperKernel disabled, ACLGraph enabled, and the agreed
  cache/clock procedure. Report the cache variant explicitly.
- For every case report mean/p50/p90/p99 over the last five of ten iterations,
  correctness status, and the actual JIT shape key.
- Compare EP32 plain BF16 and shared Smooth INT8 with the same routes and launch mode.
- Include the first compile/admission error if the case is rejected. A BF16 result
  alone does not validate this fix.

The expected first failure from the old branch is no longer acceptable:
`Shared Smooth INT8 requires EP16 Group4`.
