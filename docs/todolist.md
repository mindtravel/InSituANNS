# TODO List

# 历史待办

> 历史/研究笔记：本文件记录未完成想法，不代表当前已实现能力。当前项目入口与约束以 `README.md`、`docs/00-ai-entry.md` 和 `docs/README.md` 为准。

- [ ] 明确 IVFPQ query-time insert/delete benchmark 的输入构造与 recall 口径。
  - 当前已跑通 `test_ivfpq_query_time_static`，它只模拟 `active_delta_n`，静态索引不构建 delta index，用于证明新增数据不可见。
  - 需要决定正式 benchmark 是否采用 IVFTensor exact 的 `query-copy` 作为第一阶段输入：delta 向量复制 query，新增 id 为 `base_n + q`，这样 insert GT 可严格定义。
  - 需要决定是否再增加 IVFTensor PQ update 的 random delta 模式：适合测吞吐和 resident delta PQ segment，但 insert recall 语义弱，不能替代 query-copy 正确性测试。
  - 建议分层记录 CSV：静态 baseline、query-copy delta 正确性、random/main-sample delta 性能对齐分别输出，避免把不同 GT 口径混在同一个结果里。
- [ ] 接入 `main` 的多卡聚类调度代码（聚类算法逻辑保持 `dev-lzx` 实现）。
- [ ] 多卡调度支持外部传入卡号列表；未传入时默认使用所有可见 GPU。
- [ ] 默认模式保持当前单卡行为可回退，增加显式开关控制多卡启用。
