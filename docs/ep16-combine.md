# 单机 EP16 BF16 Combine 验证

## 三组对照

- 主仓 `3424383` 是 [PR #113](https://github.com/lueelu/DeepEP/pull/113) 合并点。
- `3779a55` 保留原来的大 BS 物理分工，可单独测探针、归约、暂存和通知改动。
- `edf6ed9` 加入四卡组内的 FM 中继和按对端发送的 bank 回收通知。

每个版本分别构建、安装并确认实际加载的 wheel 和 JIT 内核。用同一台 16 卡机器、相同的物理 rank 顺序、时钟设置和输入，交替运行各版本。每轮用新输出目录。下列命令从仓库根目录执行，沿用测试环境的 `DEEPEP_SHMEM_ENDPOINT`。测试入口通过 FP8 Dispatch 创建真实 handle，传给 Combine 的专家输出为 BF16。

~~~bash
set -euo pipefail
out="benchmark-runs/$(git rev-parse --short HEAD)-$(date +%s)"
run=(torchrun --standalone --nproc-per-node=16 tests/ubx/test_combine.py --capacity 512 --dtype bf16 --seed 0)

# 等长优先，覆盖 256 两侧和 PR 表中全部等长点
"${run[@]}" --shape 4096 640 --shape 3840 384 --topk 8 --route normal \
  --tokens 1 2 4 8 16 32 64 128 255 256 257 384 512 \
  --warmup 5 --iters 100 --perf-tail 50 --output "$out/equal"

# 64、128、192、256、448 B 的 BF16 尾部，以及跨 tile 和整行对齐
"${run[@]}" --check-only --topk 3 --tokens 1 256 257 512 \
  --shape 3872 128 --shape 3904 128 --shape 3936 128 --shape 3968 128 \
  --shape 4064 128 --shape 4128 128 --shape 8192 128 --output "$out/tail"

# 集中路由，覆盖空专家卡和单 peer 暂存超过 2048 行
"${run[@]}" --check-only --route rank-hot --shape 4096 640 --topk 8 \
  --tokens 256 257 512 --exact-rows --output "$out/hot"

# 非等长和零 token
"${run[@]}" --check-only --shape 3840 384 --topk 8 \
  --rank-lengths 128 512 128 512 128 512 128 512 128 512 128 512 128 512 128 512 \
  --rank-lengths 128 128 128 128 128 128 128 128 512 512 512 512 512 512 512 512 \
  --rank-lengths 512 512 512 512 512 512 512 512 128 128 128 128 128 128 128 128 \
  --rank-lengths 256 256 256 256 256 256 256 256 257 257 257 257 257 257 257 257 \
  --rank-lengths 0 0 0 0 0 0 0 0 512 512 512 512 512 512 512 512 \
  --rank-lengths 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 --output "$out/mixed"
~~~

等长性能取 `equal/h*-e*/summary.csv` 的 `mean_us`。每轮先对 16 卡求平均，再取最后 50 轮平均。逐点核对 `route_sha256`、capacity、时钟校验与全部 rank 的 correctness 文件。建议至少三组交替运行，记录每个 BS 的配对差值和离散程度，单独复查任何稳定的回退。检查卡住、数据错误、热路由回绕、跨形状复用和连接超时。新增的全零回放只在本分支最新提交的 `--check-only` 下运行。

## 性能记录与带宽估算

[PR #113](https://github.com/lueelu/DeepEP/pull/113) 在 `6b2622ebe` 记录以下 Combine 内核时间，单位为 µs。新分支尚无设备数据。

| 等长 BS | H4096 / E640 | H3840 / E384 |
| ---: | ---: | ---: |
| 1 | 8.489 | 8.400 |
| 32 | 20.519 | 20.984 |
| 128 | 53.603 | 52.706 |
| 256 | 97.536 | 94.387 |
| 512 | 184.929 | 182.248 |

[PR #101](https://github.com/lueelu/DeepEP/pull/101) 定义了两半分组和按 TopK 顺序归约的小计协议。[PR #103](https://github.com/lueelu/DeepEP/pull/103) 扩展了形状范围。[PR #111](https://github.com/lueelu/DeepEP/pull/111) 固定了不同区域的边界。早期 [PR #80](https://github.com/lueelu/DeepEP/pull/80) 使用四卡分层和不同的测量窗口，不作为本次 A/B 基线。PR #113 的变长 128/512 对照中，混合传输比纯 MTE 慢 0.075–0.319 µs，其他分布仍需验证。

等长 BS ≤ 256 使用 MTE，BS > 256 且 UB 至少 128 KiB 时使用 wave 路径，保留原有小 UB 回退。非等长沿用统一的 compact 收件区和按长度分核。发送端只读当前 tile 的有效元素，在 UB 补齐到 512 B。compact 在每个分片前 32 B 中检查首个 uint32。0 映射到 1，记录低位保存原始零位图，高位记录原始 1 的个数。接收端看到 1 时必须等到记录到达，读完整行后再清理探针。wave 沿用每波的完成标记。需要在设备验证 MTE 数据与标记的可见顺序。

以 0 卡为例，1/2/3 走独立 FM。4/5/6/7 走跨组 URMA，8 卡传递小计。回收通知只发给这八个对端。假定连续 rank 对应连续物理卡，发送和接收都只涉及 4/5、6/7、8/9 三个远端 Clos 口。计入本端 0/1 后共四口。这是对单卡邻接关系的检查，交换机上的实际并发和降速需要设备计数器确认。

按 `tests/elastic/test_ep_low_latency.py` 的 `make_routes(16, 512, 8, E, 0)` 逐条计数。专家卡 s 给源卡 d 同半区直发，跨半区发至 d XOR 8。跨半区命中至少一次的 token 再返回一行小计。排除本卡复制，全机 FM 24662 行，Clos 40863 行。最忙 FM 单向链路 547 行，最忙卡的 Clos 发送 2605 行、接收 2586 行。相同四卡组内的 12312 行中继可以免去 URMA 暂存。

按 50 和 212 GB/s 均可用于单方向的乐观假设，H4096 时 FM 单链路下界 89.62 µs，Clos 最忙卡发送下界 100.66 µs。平均发送下界为 40863 × 8192 / 16 / 212000 = 98.688 µs。两类链路允许重叠。估算未计控制流量、拥塞、访存和计算。若带宽为双向合计，单向可用带宽还要看实际收发占比。
