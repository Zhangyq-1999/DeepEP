# EP16 PR62 helper-direct-fix 冷缓存性能反馈

测试分支：`agent1/ep16-pr62-helper-direct-fix`（远端 head `627deeb59a0722f88a27dbf67d716590f3aa8565`）。
被测安装头 `csrc/ubx/kernels/combine_ep16_urma.h` sha256 = `1d6962cef963bcca5c9b68125aa8de25a3e6988be938079470d68c06601bd1d9`，与该分支 head 一致。
测试工程基座：`59822bd9f72e45324556c352cc76f6152aecbb8d`（PR45），bench `7e9f4d6117cce686d9a7b2d0734c5f60b783558a`。

## 测试条件

- H4096、E640、BF16、K8、ref-balanced（seed 20261014，hot x2，capacity 512）
- EP16 Combine only，static kernel，ACLGraph，时钟对齐（clock=aligned）
- warmup 5，iters 10，取第 6–10 轮 16 rank 均值（tail5）
- 注意：本批为**冷缓存**口径（L2 分核读 + D2D + CMO + 有效专家输出 CMO 回填激活 + 64 KiB ICache NOP 刷新），不是协议要求的 no-flush；no-flush/warm 尚未测

## 结果（µs）

| BS | tail5_us | drop3_us | spread_us | correctness | clock |
|---:|---:|---:|---:|---|---|
| 416 | 119.059 | 119.134 | 6.735 | PASS（16/16 rank） | aligned |
| 448 | 125.975 | 125.970 | 3.434 | PASS（16/16 rank） | aligned |
| 512 | 141.756 | 141.710 | 5.100 | PASS（16/16 rank） | aligned |

逐 rank、逐 iter 计时见 `timing.csv`；各 rank 元数据见 `h4096-e640/rank-*/bs-*.json`。

## 与历史同工程冷态（H4096/E640，tail5）对照，单位 µs

| BS | 本分支 | P517 cold | P520 clean | P521 both |
|---:|---:|---:|---:|---:|
| 448 | 125.975 | 125.555 (+0.42) | 120.869 (+5.11) | 106.668 (+19.31) |
| 512 | 141.756 | 142.641 (-0.89) | 137.131 (+4.63) | 117.922 (+23.83) |

结论：相对 P517 冷态基本持平（BS512 -0.9 µs，BS448 +0.4 µs），没有性能收益；比 P520 clean 慢约 4.6–5.1 µs，比 P521 both 慢 19.3–23.8 µs。BS416 无历史基线。

## 说明

- 先前的 `combineonly`（H3840/E384）和 `fullsrc`（H4096）两次尝试 exit=1，原因是 JIT 编译期头文件组合不匹配（`combine_ep16.h` 实参个数、`static_assert`、`reduce.h` 中 `asc_loadalign` 等），没有产出性能数据；上表来自最终 `localinc` 成功运行（run.exit=0）。
- 本批未单独记录协议要求的 helper/direct helper-direct 逐波 trace 及 BS416 wave 6 空半部 fallback 计数；BS416 correctness 在 16 rank 全部 PASS。
