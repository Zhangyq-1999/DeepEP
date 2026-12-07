# EP16 port-zone Combine

The two selectors compare reduction trees on the same normal TopK routes and the same expanded expert outputs. Zone A contains ranks 0, 1, 4, 5, 8, 9, 12 and 13. Zone B contains 2, 3, 6, 7, 10, 11, 14 and 15. Each contiguous four-rank group has an FM connection. Clos hops stay within one zone. These experiments use intra-host MTE PUT.

| Selector | Return path |
| --- | --- |
| `reduce8` | For a given source token, same-zone expert ranks return directly. Opposite-zone members gather at the source's paired rank `source ^ 2`, which sends one partial back over FM. A single contribution with a legal direct link takes that link. |
| `pair-fold` | When both same-zone ranks of a remote four-card group are hit, fold all contributions from that group at `4 * group + source % 4`, then return one partial. Apply the reduce8 rule to the remaining contributions. |

For source 0, an expert on 6 can PUT to 2, then 2 returns over FM to 0. A relay can run without a local expert row. A single relayed contribution forwards its flagged packet intact. For multiple contributions the relay applies the original slot weights in FP32, casts back to the payload dtype, and returns one packet. Final aggregation on the source uses the original weight for a singleton and unit weight for an already weighted partial. Changing the reduction tree can change low-precision rounding.

## Reading the implementation

- [Route and relay directory builder](port_zone_routes.py) assigns contributors, inbox slots, local operand positions and final masks.
- [Combine send path](../../csrc/ubx/kernels/combine_server_dedup_kernel.h) publishes member and direct packets.
- [Device relay and reduction](../../csrc/ubx/kernels/combine_server_dedup_partial.h) partitions the directory across receive cores, polls packet flags, handles zero-local-row relays and forwards completed results.
- [Mailbox tests](test_port_zone_routes.py) reconstruct all outputs and check each packet has one writer and one consumer.

The harness runs native Dispatch, identifies the true expanded expert rows, then synthesizes the proposed directory, return destinations, masks and weights before timing Combine. An application using these paths would need matching Dispatch metadata. The benchmark times a complete Combine kernel and excludes the host fixture. The unmodified four-card benchmark remains available by omitting `--port-zone`.

## Running on one 16-rank UBX host

Build and install the wheel from this branch using the usual RoCE build configuration. Set the benchmark's normal SHMEM bootstrap environment. The public Dispatch entry supports capacity up to 256. Use capacity 256 even for small BS so Dispatch provides a hierarchical handle. The fixture requires normal balanced rank quotas, eight distinct expert ranks per token and one whole expert-row tile.

```sh
torchrun --standalone --nproc-per-node=16 tests/ubx/test_combine.py \
  --port-zone reduce8 --route normal --hidden 4096 --experts 640 --topk 8 \
  --capacity 256 --tokens 1 32 128 256 --warmup 5 --iters 10 --perf-tail 5 \
  --output results/ep16-reduce8

torchrun --standalone --nproc-per-node=16 tests/ubx/test_combine.py \
  --port-zone pair-fold --route normal --hidden 4096 --experts 640 --topk 8 \
  --capacity 256 --tokens 1 32 128 256 --warmup 5 --iters 10 --perf-tail 5 \
  --output results/ep16-pair-fold
```

The benchmark checks the result against the expert-output reference, captures Combine with device-clock waits, and reports the final five per-iteration means across all ranks. For a host-only review, run `python -m pytest tests/ubx/test_port_zone_routes.py`.
