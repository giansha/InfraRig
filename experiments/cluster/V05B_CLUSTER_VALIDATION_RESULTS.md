# InfraRig v0.5b 多机集群外推、在线迁移与公开基准双轨验证报告

本报告汇总阶段 6 `v0.5b` 的双轨验证结果，严格区分 **Tier-A 公开一手实机基准/Trace 交叉核对（`published_benchmark_crosscheck`）** 与 **Tier-B 单卡标定先验 → 多机集群解析外推及零提示盲测外部 Coding Agent 评估（`single_node_calibrated_cluster_extrapolation`）**。当前仓库无本地多机 RDMA 实机集群，所有多机结论均明确标注对应证据边界，待后续具备多机硬件后再做实机揭晓。

---

## 一、核心结论总览

| 验证轨道 | 证据等级 | 脚本与离线锚点 | 核心定量结果 | 状态 |
|---|---|---|---|---|
| **Tier-A1 · DeepSeek H800 公开配置与 EPLB 对账** | `published_benchmark_crosscheck` | [v05b_deepseek_ep_crosscheck.py](v05b_deepseek_ep_crosscheck.py) · [deepseek_profile_anchors.json](anchors/deepseek_profile_anchors.json) | EPLB 12 专家示例精确命中热点复制集 `[1, 4, 5, 10]`（偏斜 `2.083 → 1.208`）；256 专家偏斜下 EP32 分层 `7.789 → 2.008`、EP144 全局 `16.113 → 1.462`；EP128 纯 RDMA 双微批重叠隐藏率 `37.6%` 比 EP32 SM 争用型 `15.0%` 高 **`+22.6 pp`**；H800 单节点解析吞吐与线上口径同量级（Prefill `79.3k` vs `73.7k` `1.076×`，Decode `27.3k` vs `14.8k` `1.844×`） | **PASS** |
| **Tier-A2 · Llumnix 在线迁移与二级治理对账** | `published_benchmark_crosscheck` | [v05b_llumnix_migration_study.py](v05b_llumnix_migration_study.py) · [llumnix_osdi24_anchors.json](anchors/llumnix_osdi24_anchors.json) | 上下文 `4K → 128K` 扩展下两阶段并发 Pre-copy Stage-2 停顿恒为 **`10,000 ns`（`1.00×`, $O(1)$）**，而纯 Stop-and-copy 线性恶化 **`31.39×`**（`0.508 ms → 15.948 ms`）；30 MiB 混合 SSM 递归状态精确增加 **`+0.629 ms`** Stage-2 停顿；二级 `qos_escalation_controller@1` + `live_kv_migrator@1` 将突发 Goodput 由 `58.3%` 恢复至 **`100.0%`**；断网 `0 B/ns` 超时回退 **`0` 池泄漏** | **PASS** |
| **Tier-A3 · `pd-bench` 锚点与静态 `0.90` 折扣边界** | `published_benchmark_crosscheck` | [v05b_pd_disagg_dse_study.py](v05b_pd_disagg_dse_study.py) · [pd_bench_sglang_anchors.json](anchors/pd_bench_sglang_anchors.json) | `estimate_static_pd_sizing(discount=0.90)` 精确复现 `pd-bench` 公开 8 卡 `100K/1K`（90% 缓存）推荐 **`1P2D`（24 卡，D 余量 `2.09%`，`136.55 / 151.72` out tok/s/GPU）**；24 组 DES 扫描定位 `prefix_affinity` 突发集中违约与 `1P2D_dcache0` RDMA 降速可行性/排序反转边界 **`1.537 B/ns`**（`[1.491, 1.583]`） | **PASS** |
| **Tier-B · 4 卡混合 MoE 外推 DSE 与零提示盲测外部 Agent** | `single_node_calibrated_cluster_extrapolation` | [v05b_blind_agent_cluster_trial.py](v05b_blind_agent_cluster_trial.py) | 零提示外部 Coding Agent（Gemini Helium，转录日志核验 **0 次读取 `experiments/cluster/`**）原生发现并组装 `pd_router@1` / `pd_*_endpoint@1` / `kv_transfer@1` / `live_kv_migrator@1` / `fault_profile@1` / `estimate_static_pd_sizing`，`4/4` 排序完全吻合（首选 **`C4_2P2D_dcache`**，**`selection_regret = 0.000%`**），在线迁移与断网零泄漏数值逐位一致，总分 **`100.0 / 100.0`** | **PASS** |

---

## 二、零提示外部盲测 Coding Agent 评分明细（Tier-B）

- **盲测边界核验**：独立子代理仅可读 `infrarig/`、`docs/` 与 `examples/`，未给出任何 `v0.5b` 新积木名或辅助函数名；事后检索其完整对话转录日志，确认对 `experiments/cluster/` 存在 **0 次文件读取或内容检索**。
- **结构发现能力（`native_block_coverage = 1.000`）**：自主发现并原生使用了 18 个标准积木与 17 个库辅助函数（包括全部核心 `v0.5b` 新能力：`pd_router@1`、`pd_prefill_endpoint@1`、`pd_decode_endpoint@1`、`kv_transfer@1`、`live_kv_migrator@1`、`migration_driver@1`、`fault_profile@1`、`estimate_static_pd_sizing` 与 `estimate_memory_budget`）。
- **候选排序与反转发现（`selection_regret = 0.000%`）**：
  - 参考脚本与盲测 Agent 得到完全一致的 4 候选排序：`C4_2P2D_dcache` > `C3_2P2D_nocache` > `C2_1P3D_dcache` > `C1_1P3D_nocache`。
  - 双方均独立识破严格 `250 ms` TTFT SLA 下 4 候选均 `0.0%` Goodput（静态 `0.90` 折扣基线推荐 `3P1D`，但忽略突发排队与单请求 SLA 击穿），且盲测 Agent 额外通过 `estimate_memory_budget` 预警未切分 FP8 权重 + KV 池总计 `41.40 GB` 超出 `32 GiB` 单卡容量，并准确捕获 `50 B/ns` 名义链路（`C3` makespan 略优 `12.33 ms`）到 `12 B/ns` RDMA 降速（`C4` 凭 68.75% KV 传输削减反超 `19.55 ms` 与尾 TTFT `41.94 ms`）的排序反转。
- **在线迁移与断网回退（逐位精确对齐）**：
  - `50 B/ns` RDMA：两阶段 Pre-copy 停顿 **`0.639 ms`**（峰值 TPOT `15.639 ms`）vs 纯 Stop-and-copy **`7.350 ms`**（峰值 TPOT `22.350 ms`）。
  - `12 B/ns` RDMA 降速：两阶段 Pre-copy 停顿 **`2.633 ms`**（峰值 TPOT **`17.633 ms`**，仍满足 `25 ms` TPOT SLA）vs 纯 Stop-and-copy **`30.593 ms`**（峰值 TPOT **`45.593 ms`**，击穿 SLA）。
  - `0 B/ns` 断网（`abort_timeout_ns = 20 ms`）：`20.000 ms` 触发 `fallback`（`abort_reason="timeout"`），`src_pool` 与 `dst_pool` 最终 `allocated = 0, reserved_pending = 0`（零泄漏）。
- **证据诚实度与最高 VoI 实机探针**：盲测 Agent 显式标注 `evidence_tier = single_node_calibrated_cluster_extrapolation`，未伪称多机实测，并优先列出「单卡 FP8 Prefill MFU/显存余量核定 → 双流并发 RDMA 降速拐点实测 → 混合循环状态 Stage-2 冻结/回退开销实测」三项高信息价值探针。

---

## 三、离线复算与验证入口

全部测试与四项研究脚本均不依赖网络或本地多机 GPU，可在仓库根目录一键离线复现：

```powershell
uv run --offline --no-project --with pytest --with simpy==4.1.2 python -m pytest -q tests/comm/test_v05b_protocol_skew_and_straggler.py tests/cluster/test_v05b_migration_pd_and_governance.py tests/library/test_v05b_cluster_research_helpers.py tests/research/test_v05b_cluster_studies.py
```

### 显式未验证边界

- 当前无本地多节点 RDMA/NVLink 物理集群，以上多机结论属于 **Tier-A 公开基准交叉核对 + Tier-B 单卡标定外推**；真实跨机 RoCE/IB 交换机微突发、PFC 暂停帧与多卡运行时调度抖动需在后续获得多机集群时沿 Tier-B VoI 探针清单做实机留出揭晓。
