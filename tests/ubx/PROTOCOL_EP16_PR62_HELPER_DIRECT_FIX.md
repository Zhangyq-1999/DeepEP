# EP16 helper-direct empty-half regression

This branch is EP16-only. It keeps the helper-direct path and fixes the empty
half of a split wave. A zero-row half no longer publishes a successful joined
marker. This is the BS416 boundary where wave 6 has rows 384..415 in its low
half and no rows in its high half.

## Required run

- H4096, E640, BF16, K8, normal routing
- BS416, BS448 and BS512
- EP16 Combine only
- warmup 5, timed 10, report the last 5 full-rank means
- static kernel, ACLGraph and the existing clock alignment
- do not clear L2 or ICache for this first regression run

Please report per rank and per iteration values, rank spread, precision,
continuous replay correctness, and the helper/direct trace. In particular,
record the low/high joined decision for wave 6 at BS416 and the number of
fallback rows. BS416 is the regression gate. The expected result is no
speculative/fallback duplicate for the empty high half.
