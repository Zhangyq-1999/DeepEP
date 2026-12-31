# EP32 reference Dispatch artifact

This directory records the reference EP32 Dispatch implementation, an Ascend 950 precompiled object, and compact BS32/BS64/BS128 performance records.

## Source

The source files were extracted from `/data01/tiger/ep32-pr2-20261229-134025/ops-source-tar-91febcf8/src.tar.gz`. The entry is `mc2/moe_distribute_dispatch_v2/op_kernel/arch35/moe_distribute_dispatch_v2_apt.cpp`.

The checked-in entry selects the A5 full-mesh MTE implementation for `CommMode == TILINGKEY_TPL_MTE`. The `a5_roce.h` file is included as source context from the same source archive.

## Object

`artifacts/ascend950/MoeDistributeDispatchV3_e2cb8ae4b7b30b0989e45e25134db3fd.o` is the Ascend 950 Dispatch object previously captured from the grid-lock run. Its SHA256 and provenance are in `artifact_manifest.json`.

## Performance

The JSON records under `performance/h4096_e640` are the `i03` reference run. They use H4096/E640, EP32, 32 ranks, `enable_pre_reduce=true`, 100 pairs, one warmup, and `Task Duration(us)`.

| BS | Dispatch mean | rank-max mean | quant mode | smooth |
|---:|---:|---:|---:|---|
| 32 | 39.875 μs | 42.605 μs | 2 | matrix |
| 64 | 46.655 μs | 49.441 μs | 2 | matrix |
| 128 | 63.789 μs | 67.367 μs | 2 | matrix |

These are compact operator timing records. They do not include profiler databases or large cache dumps.
