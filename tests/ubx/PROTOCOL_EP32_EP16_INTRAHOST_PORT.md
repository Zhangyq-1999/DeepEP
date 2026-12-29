# EP32 机内路径迁移与跨机 8-QP relay 实验

代码分支为 `agent1/ep32-ep16-intrahost-port`。结果提交到公开仓同名分支，并写入 `tests/ubx/results/ep32-ep16-intrahost-port/`。

## 本轮实现

- EP32 机内继续使用两个 8 卡组，机内 FM/Clos 仍走 MTE。
- 跨机同号卡仍使用 `rank ^ 16`。
- Combine 只让前 8 个发送核承担跨机 relay，每个核独占一条 QP，使用 QP0–QP7。
- 其余发送核继续处理机内 Clos 和最终规约相关任务，不参与跨机 relay SQ。
- Session 仍保留 32 个 QP 资源，避免破坏 Dispatch 的既有 QP admission。该实验验证的是 8 条活跃跨机 relay QP，而不是直接把全局 QP 配置改成 8。
- EP16 4 卡组、EP32 机内分组和原有精度路径保持不变。

## 对照

对照分支为 `agent1/ep32-ep16-largebs-migrate` 的提交 `e8c99bf`。两组必须使用相同的 Dispatch、路由、缓存、时钟和初始化口径。

## 测试配置

- EP32，两个节点各 16 rank
- H4096、E640、K8
- Dispatch Shared Smooth INT8，Combine BF16
- BS 1、32、128、256、448、512
- normal 均衡路由
- 一次初始化后连续运行全部 BS
- 刷 L2 后只把有效激活预取回 L2
- 64 KiB NOP 清 ICache
- 每轮时钟对齐
- StaticKernel 开启，SuperKernel 关闭，ACLGraph 开启
- warmup 5，运行 10 轮，取后 5 轮全 rank 均值
- 同时采集 clean 和 stage profile

## 必须回传

1. Dispatch、Combine、端到端均值、P50、P90、P99、最快和最慢 rank
2. 8 条跨机 relay QP 的首个提交、末个提交、末个到达和有效带宽
3. FM、Clos 的首个提交、末个提交、末个到达和有效带宽
4. 成员到齐、局部规约回传、DIRECT 到齐和最终规约结束
5. 每个发送核处理的跨机行数、机内行数和 QP 编号
6. 精度、mask、空路由、连续回放和 SQ 回绕

如果 BS1/32 相比对照增加超过 3 µs，保留完整 stage profile 并停止把该路径扩展到小 BS。若任何 BS 设备超时，提交 plog、kernel symbol 和首个异常核。
