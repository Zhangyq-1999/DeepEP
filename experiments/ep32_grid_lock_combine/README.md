# EP32 grid-lock Combine artifact

This directory records the Combine implementation and the precompiled Ascend 950 object taken from the grid-lock run directory.

## Origin

- Grid-lock directory `/var/tmp/ep32-grid-lock.3799bc68-0900`
- Operator source commit `3799bc683c5c2c8f4864a3f8d6d805d5f4c2716b`
- Runner commit `21b355e3d6b4aeecf83d6e5d903589c70b6cfd02`
- CANN package SHA256 `7d841db4c8ec2e91202ab3fd58d6c1f279d866ccc24ae44cca28cabf93f7e1fb`
- Target architecture `ascend950`

The source tree under `source/moe_distribute_combine_v2` preserves the relative Combine tiling and arch35 files used by the run. The `.o` file is kept separately under `artifacts/ascend950`.

## Path identity

The checked-in Combine entry is the MTE path. `op_kernel/moe_distribute_combine_v2_apt.cpp` includes `moe_distribute_combine_v2_a5_mte.h` and instantiates `MoeDistributeCombineV2A5Mte` for `TILINGKEY_TPL_MTE`. It does not instantiate `moe_distribute_combine_v2_a5_roce.h`.

The copied `a5_roce.h` is retained as source context from the run directory. The precompiled Combine object and timing records in this artifact therefore represent the MTE/UBMEM `LocalWindowCopy` path. They are not a RoCE/UDMA Combine performance result and should not be compared directly with an r52 RoCE Combine run.

## Shape coverage

Compile metadata in the run directory maps the same object to the following EP32 cases.

- BS1
- BS32
- BS512

The recorded metadata also covers H4096/E640 and H3840/E384 sweeps. Shape selection remains part of the host-side tiling and launch configuration, so the object should be consumed together with matching tiling metadata.

## Performance reference

For H4096/E640 BS512, the grid summary reports Combine C mean 204.679 us and rank-max mean 215.085 us in the balanced workload. The trace workload reports C mean 223.787 us and rank-max mean 272.870 us. The profiling record marks precision acceptance as `NOT_EVALUATED`, so these values are performance references only.

## Artifact verification

See `artifact_manifest.json` for SHA256 values and the exact source paths from the run directory.

## Dispatch and profiling

The same grid-lock source snapshot and Ascend 950 object for Dispatch are included under `source/moe_distribute_dispatch_v2` and `artifacts/ascend950`.

Compact profiling extracts for BS1, BS32, and BS512 are under `profiling`. They include both balanced and trace summaries, rank00 operator statistics, and task timing CSV files for Dispatch and Combine.
