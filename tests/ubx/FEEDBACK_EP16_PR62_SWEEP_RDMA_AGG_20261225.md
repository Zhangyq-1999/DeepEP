# EP16 PR62 打点与 RDMA token 聚合试验（2026-12-25）

## 环境与口径

- ubx2，容器 `zyq_deepep`，Ascend 950PR ×16，EP16 单机 16 rank
- 工程基座 PR45 `59822bd9f72e45324556c352cc76f6152aecbb8d`，bench `7e9f4d6117cce686d9a7b2d0734c5f60b783558a`
- ref-balanced（seed 20261014，hot x2，capacity 512），BF16(K8)
- Combine-only，static kernel，ACLGraph，时钟对齐（clock=aligned）；warmup 5 + iters 10，取第 6–10 轮 16 rank 均值（tail5）
- **冷缓存口径**：L2 flush（`l2_fill_flush`：aic_512B_read + d2d_copy + cmo_prefetch）+ 64 KiB ICache NOP 刷新，不是 no-flush
- 归档内全部 rank 记录 correctness / combine_correctness / dispatch_correctness 均为 PASS（16/16）

## 一、今日 BS 打点（combine tail5，µs；H3840/E384 与 H4096/E640，BS 192–512 step 8）

数据来源：
- BS 192–392：`agent3-pr62-combineonly-h3840x4096-bs512-192-20261225-v1`，安装头 `fa66de84e2bcf293c7c100d0bfb83a9205a5210a6210fffb6a290b381913a347`
- BS 400–512：`agent3-pr62-rangesfix-combineonly-h3840x4096-bs512-400-20261225-v1`，安装头 `201893ef638ad336329d2d19b1c23a7079aa2ef9909c6e325f07e68c09f12935`

首轮 sweep 在 BS408/416 存在 wave6 相关伪尖峰（H3840 100.535/107.778、H4096 104.849/113.124）；rangesfix 修复后为 95.884/96.246、98.903/99.515，故主表 BS≥400 全部采用修复后数值。

| BS | H3840 tail5_us | H4096 tail5_us | Δ(4096−3840) | H3840 spread | H4096 spread | 来源 |
|---:|---:|---:|---:|---:|---:|:--|
| 192 | 59.030 | 56.021 | -3.009 | 3.423 | 1.305 | sweep |
| 200 | 58.102 | 57.986 | -0.115 | 1.396 | 0.989 | sweep |
| 208 | 59.863 | 59.448 | -0.415 | 1.864 | 0.725 | sweep |
| 216 | 61.613 | 61.944 | +0.331 | 1.530 | 1.622 | sweep |
| 224 | 62.392 | 62.730 | +0.338 | 1.722 | 1.294 | sweep |
| 232 | 63.948 | 64.499 | +0.551 | 1.148 | 1.377 | sweep |
| 240 | 65.470 | 65.815 | +0.344 | 0.773 | 1.639 | sweep |
| 248 | 67.987 | 67.968 | -0.018 | 0.779 | 1.531 | sweep |
| 256 | 68.105 | 68.626 | +0.521 | 1.558 | 0.847 | sweep |
| 264 | 72.894 | 73.515 | +0.621 | 1.789 | 2.103 | sweep |
| 272 | 72.915 | 73.758 | +0.843 | 1.207 | 0.974 | sweep |
| 280 | 75.904 | 76.844 | +0.940 | 1.111 | 1.599 | sweep |
| 288 | 77.298 | 77.242 | -0.056 | 1.102 | 1.487 | sweep |
| 296 | 78.206 | 78.963 | +0.757 | 1.251 | 1.115 | sweep |
| 304 | 80.403 | 80.923 | +0.520 | 1.069 | 2.219 | sweep |
| 312 | 82.959 | 82.767 | -0.192 | 1.285 | 1.123 | sweep |
| 320 | 84.637 | 85.027 | +0.389 | 1.857 | 2.080 | sweep |
| 328 | 87.389 | 87.875 | +0.486 | 1.536 | 1.658 | sweep |
| 336 | 90.420 | 90.039 | -0.381 | 1.265 | 1.328 | sweep |
| 344 | 91.707 | 92.565 | +0.858 | 2.051 | 2.183 | sweep |
| 352 | 92.666 | 92.692 | +0.026 | 0.979 | 0.738 | sweep |
| 360 | 94.184 | 94.987 | +0.804 | 1.055 | 1.392 | sweep |
| 368 | 100.852 | 96.769 | -4.083 | 4.894 | 1.181 | sweep |
| 376 | 96.933 | 97.784 | +0.851 | 0.898 | 1.021 | sweep |
| 384 | 99.803 | 99.901 | +0.098 | 1.470 | 1.110 | sweep |
| 392 | 94.604 | 98.446 | +3.842 | 2.559 | 1.990 | sweep |
| 400 | 94.684 | 98.421 | +3.737 | 2.061 | 2.632 | rangesfix |
| 408 | 95.884 | 98.903 | +3.019 | 3.188 | 3.428 | rangesfix |
| 416 | 96.246 | 99.515 | +3.269 | 3.251 | 2.010 | rangesfix |
| 424 | 97.070 | 100.464 | +3.394 | 3.376 | 3.230 | rangesfix |
| 432 | 98.921 | 102.468 | +3.547 | 2.734 | 3.485 | rangesfix |
| 440 | 99.066 | 103.074 | +4.007 | 1.378 | 2.214 | rangesfix |
| 448 | 101.239 | 106.147 | +4.908 | 2.308 | 2.221 | rangesfix |
| 456 | 104.784 | 109.396 | +4.612 | 4.502 | 5.797 | rangesfix |
| 464 | 105.299 | 109.754 | +4.456 | 3.037 | 2.678 | rangesfix |
| 472 | 106.120 | 110.499 | +4.379 | 3.805 | 3.938 | rangesfix |
| 480 | 105.833 | 109.751 | +3.918 | 4.077 | 2.153 | rangesfix |
| 488 | 108.060 | 112.122 | +4.062 | 3.880 | 4.133 | rangesfix |
| 496 | 107.764 | 111.899 | +4.135 | 3.198 | 3.006 | rangesfix |
| 504 | 109.269 | 113.498 | +4.228 | 3.776 | 3.650 | rangesfix |
| 512 | 108.666 | 113.185 | +4.519 | 2.364 | 2.848 | rangesfix |

观察与备注：
- BS192 H3840 59.030 略高于 BS200 58.102（轻微反弹）；BS368/384 H3840 偏高（100.852/99.803，BS368 spread 4.894），H4096 正常。
- BS392 起 H4096 相对 H3840 稳定高 3.0–4.9 µs；BS≤360 除上述异常点外两者差 <1 µs。
- rangesfix 复测一致性：quartile 11 点（BS192–512 step 32）与 BS512 retest（H3840 109.210 / H4096 112.952）与主表偏差 <0.6 µs，见 `rangesfix-quartile/`、`rangesfix-retest-bs512/`。
- 后续安装头 `83e1e695eae880ba517f8e6147e9e7962de7d3e0e23aa28f4477d9a5b75eec72` 的定点复测：BS408 95.748/99.304、BS416 96.269/99.789、BS448 100.843/105.503、BS512 108.989/113.251，与主表同水平（±1%）；forcedmixed 头 `e6226e1860…` BS416 H3840 97.32。

## 二、RDMA token 聚合试验（12-24 不压缩只聚合原型 + 12-25 joined 压缩聚合）

### 12-24 不压缩只聚合（H3840/E384，tail5 µs）

| 方案 | install header (sha256) | BS448 combine | BS512 combine | BS448 dispatch | BS512 dispatch |
|---|---|---:|---:|---:|---:|
| agg（不压缩只聚合） | `002cdd160d116fab…` | 103.292 | 108.666 | 64.031 | 71.100 |
| runagg（run 级聚合变体） | `036fbf161cb99271…` | 104.097 | 109.291 | 64.241 | 71.145 |
| nobatch（不聚合、逐行） | `7cabb137531f841d…` | 127.408 | 128.703 | 63.927 | 71.124 |

`agg` 同时作为 12-25 joined 方案的“不压缩只聚合”对照；`nobatch` 明显退化（BS448 +24 µs、BS512 +20 µs），说明聚合本身是必要的。

### 12-25 joined 压缩聚合（tail5 µs；DC = dispatch+combine 合计）

| 方案 | 安装头 (sha256 前16) | case | combine | dispatch | DC |
|---|---|---|---:|---:|---:|
| 不压缩只聚合 agg 对照 | `002cdd160d…` | H3840 BS448 | 103.292 | 64.031 | 167.322 |
| 不压缩只聚合 agg 对照 | `002cdd160d…` | H3840 BS512 | 108.666 | 71.100 | 179.766 |
| joined densefix rows2 | `136a1f2241…` | H4096 BS448 | 105.823 | 66.519 | 172.342 |
| clean no-join 对照 | `d634a0fe98…` | H4096 BS448 | 108.435 | 67.121 | 175.556 |
| nometa-inplace | `f5f99882dc…` | H4096 BS448 | 104.609 | 67.191 | 171.800 |
| mixed-nodup | `b3780ba86c…` | H4096 BS448 | 105.167 | 67.264 | 172.430 |
| mixed-nodup rows8 | `a560001503…` | H4096 BS448 | 106.070 | 66.908 | 172.978 |
| mixed | `94346a01dc…` | H4096 BS448 | 106.262 | 66.998 | 173.259 |
| joined densefix rows2 | `136a1f2241…` | H3840 BS448 | 102.290 | 64.039 | 166.329 |
| joined rows4 | `0a5dbaee1a…` | H3840 BS448 | 102.638 | 63.820 | 166.458 |
| nometa-inplace | `f5f99882dc…` | H3840 BS448 | 101.043 | 64.344 | 165.387 |
| nj（no-join） | `d634a0fe98…` | H3840 BS448 | 105.422 | 63.846 | 169.268 |
| 不压缩只聚合 agg 对照 | `002cdd160d…` | H3840 BS512 | 108.666 | 71.100 | 179.766 |
| joined rows4 | `0a5dbaee1a…` | H3840 BS512 | 109.291 | 71.121 | 180.411 |
| joined rows2 | `136a1f2241…` | H3840 BS512 | 109.684 | 71.359 | 181.043 |
| joined rows8 | `f29872c073…` | H3840 BS512 | 109.690 | 71.568 | 181.258 |
| nodup rows4 | `7fd7ec8994…` | H3840 BS512 | 109.369 | 71.284 | 180.653 |
| mixed | `94346a01dc…` | H3840 BS512 | 108.997 | 71.402 | 180.399 |
| mixed-nodup | `b3780ba86c…` | H3840 BS512 | 108.810 | 71.351 | 180.160 |
| mixed-nodup rows8 | `a560001503…` | H3840 BS512 | 108.640 | 71.516 | 180.157 |
| nj（no-join） | `d634a0fe98…` | H3840 BS512 | 108.974 | 71.348 | 180.322 |

其他已归档运行：
- v4-join-first（`55f9bba33a…`）：H3840 BS512 109.306、H4096 BS512 114.084；nj 对照（`d634a0fe98…`）H4096 BS512 114.041。
- control-src（`147500a2c7…`）H3840 BS448 103.276；v3-mapfix3（`cfdca167b4…`）H4096 BS448 111.776。
- mixed-nodup rerun（`b3780ba86c…`）：H4096 BS368 95.906, H4096 BS448 105.792, H4096 BS512 113.376。

### 结论（RDMA token 聚合）

1. 精度根因是 DenseOffset 布局与 packed subtotal 读窗口重叠覆盖（H4096 v3_mapfix2 rank13 失败）；修复布局/高低半段顺序判断/fallback map 后，joined 路径 H4096、H3840 均 16/16 PASS。
2. H4096 BS448：joined densefix rows2 105.823 vs clean no-join 108.435，快 2.61 µs（DC 172.342 vs 175.556）。
3. H3840 BS448：joined rows4 102.638（rows2 102.290）vs 不压缩只聚合 agg 103.292，快 0.65–1.00 µs（DC 166.458 vs 167.322）。
4. H3840 BS512：joined rows4 109.291 / rows2 109.684 / rows8 109.690 仍比 agg 108.666 慢约 0.6–1.0 µs；mixed-nodup 系列 108.640–108.810 接近但未反超基线。
5. rows8 证明单纯提高单 WQE 行数无收益；BS512 剩余差距来自 joined 覆盖率不足时 fallback 仍按单行 WQE 下发，rows 聚合只作用于 full-joined 波次。
6. nodup（不重复发送）精度通过但无性能收益；nometa-inplace 在 BS448 有约 1.2 µs 收益（H4096 104.609、H3840 101.043），BS512 仍 109.628。
7. 当前最有价值协议：full joined + shape-aware rows（H3840 rows4：4×5760=23040 B WQE 满足 512 B 对齐；H4096 rows2：2×6144=12288 B）；下一步应做 mixed packed/raw 目的地映射与 packed run 聚合来补 BS512。

## 三、不等 BS 与热点分布诊断（同日后续，combine tail5 µs）

- `pr62-uneven-all-20261225-v2`（头 `83e1e695ea…`）：不等 per-rank BS 场景 equal512 / staircase / wide / with_zero / mid384 / tiny8 × 2 shape，全部 16/16 rank PASS（rows 4096/2200/1813/1982/1256/37）；该脚本只校验正确性，无时延输出。
- skew-hm4（hot x2=4，ref-balanced）：fixed(`83e1e695ea…`) vs old(`201893ef63…`)：H3840 BS448 149.435 vs 148.413、BS512 165.237 vs 164.910；H4096 BS448 156.633 vs 156.516、BS512 173.569 vs 174.433，差异在 ±1% 内（PASS 16/16）。
- hotspot（hot expert 0 权重 ×54）：fixed H3840 BS448 228.023 / BS512 255.621，H4096 BS448 238.514 / BS512 268.681；old（仅 BS512 有对照）256.491 / 268.902。相比均衡负载（BS448 ~101/106、BS512 ~108.7/113.2）热点分布 tail5 翻倍以上，spread 119–151 µs，fixed/old 基本一致。
- `pr62-uneven-hot-*`（v1–v3）与 `pr62-uneven-debug-*`（v4–v8）未产出有效数据（进程被 signal 15 终止 / ChildFailedError），未归档。

## 归档清单

- `tests/ubx/results/ep16-pr62-combine-sweep-20261225/`：rangesfix-bs400-512、rangesfix-quartile、rangesfix-retest-bs512、sweep-bs192-512、unevenfix-bs408、unevenfix-bs416-448-512、unevenfix-forcedmixed-bs416
- `tests/ubx/results/ep16-pr62-rdma-token-agg-20261225/`：30 个运行目录（见上表 run 名即目录名）
- `tests/ubx/results/ep16-pr62-uneven-hotspot-20261225/`：pr62-hotspot-fixed-20261225-v1、pr62-hotspot-old-bs512-20261225-v1、pr62-skew-hm4-fixed-20261225-v2、pr62-skew-hm4-old-20261225-v1、pr62-uneven-all-20261225-v2

每个 run 目录含 combine_header.sha256 / code.sha / bench.sha / native.sha256 / cache.sha256、report.log、report.exit、run.exit、summary.json、timing.csv，以及逐 rank 的 `rank-*/bs-*.json`（uneven 运行为顶层 `rank-*.json`）。
