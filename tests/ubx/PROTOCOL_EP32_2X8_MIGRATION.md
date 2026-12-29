# EP32 2×8 机内路径迁移与回传轮转

代码分支为 `agent1/ep32-ep16-largebs-migrate`。远端结果必须提交到公开仓同名分支，并写入 `tests/ubx/results/ep32-ep16-largebs-migrate/`。

## 本轮代码

- EP32 world32 机内拆成两个 8 卡组。
- 跨机同号卡使用 `rank ^ 16`，不生成旧 Full-Mesh FirstHop 包。
- Combine 跨机回传按 16 卡主机范围管理完成标记。
- 8 卡组的 Combine 发送核、局部规约核按不同 server 起始顺序轮转，避免同一时刻把首批 WQE 压向同一个 Clos 目标。
- EP16 4 卡组保持原有顺序、分组和功能。
- 不复制 `pair8_plan`，不增加 D2H、Host 动态选路、全核 barrier 或公开接口。

现有 generic EP32 路径已经按 token 探测成员和最终 DIRECT 标记。EP16 专用压缩布局含固定 16 rank、32 个规约核和 8 波静态约束，不能直接复制到 EP32。压缩、固定 64-token 波次和更细的 DataAsFlag 放行会在本轮拓扑和轮转先通过后单独接入。

## 测试配置

- EP32，两个节点各 16 rank
- H4096、E640、K8
- Dispatch 为 Shared Smooth INT8，Combine 为 BF16
- BS 256、448、512
- normal 均衡路由
- 一次初始化后连续运行所有 BS
- 刷 L2 后只把有效激活预取回 L2
- 64 KiB NOP 清 ICache
- 每轮时钟对齐
- StaticKernel 开启，SuperKernel 关闭，ACLGraph 开启
- warmup 5，运行 10 轮，取后 5 轮全 rank 均值
- 同时采集 clean 和 stage profile

## 必须回传

需要同时给出轮转版本和同一提交前的未轮转基线，所有初始化、路由、缓存和时钟口径保持一致。

1. Dispatch、Combine、端到端均值、P50、P90、P99、最快和最慢 rank
2. 每个 8 卡组 FM、Clos 的首次提交、末次提交、末次到达
3. 跨机同号卡 RDMA 的首次提交、末次提交、末次到达
4. 成员发送、局部规约回传、DIRECT 到齐和最终规约结束
5. 每个发送核首个 server，确认首批目标确实轮转
6. FirstHop 包计数、同号卡中转行数、实际 FM/Clos/RDMA 字节和带宽
7. 连续回放精度、mask、空路由和 SQ 回绕

若任一 BS 超时，保留完整 plog、kernel symbol 和首个异常核，不要只回传 host traceback。
