<div align="center">

中文 | [English](../en/CLUSTER_AND_MIGRATION.md)

</div>

# InfraRig v0.5b 多机集群外推、两阶段在线 KV 迁移与容灾治理架构

**状态：已实现并通过 Tier-A 公开实机基准交叉核对与 Tier-B 零提示盲测外部 Agent 验证（[验证报告](../../experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md)；多机实测留待后续物理集群硬件就绪后补测）。** 本规格建立在 [v0.1 核心契约](CORE_CONTRACT.md)、[v0.3A 原生约束 DSE](CONSTRAINED_DSE.md)、[v0.3B 确定性研究工具箱](MIGRATION_AND_REVIEW.md)、`v0.4.1/v0.4.2` 单机长上下文与混合组批底座以及 `v0.5a` 单机混部与故障注入之上，补齐阶段 6 多节点分布式推理（**A: `xPyD` Prefill-Decode 分离集群与在线迁移**、**B: 多机 TP/EP 聚合集群与容灾治理**）的结构建模与无实机条件下的公开基准双轨对账规范。

[研究原则](INFERENCE_SIMULATION_PRINCIPLES.md) · [v0.1 核心契约](CORE_CONTRACT.md) · [v0.3A DSE 契约](CONSTRAINED_DSE.md) · [v0.3B 研究工具箱](MIGRATION_AND_REVIEW.md) · [外部仿真器调研](../research/zh/SIMULATOR_SURVEY.md) · [路线图](ROADMAP.md)

---

## 1. 意图、核心场景与证据边界

### 1.1 为什么设计 `v0.5b`

经过 `v0.4`–`v0.4.2`，InfraRig 已消除单机混合组批二次注意力、L2 换出抢占、跨步专家预热、Sector 对齐放大与图捕获显存预算等单节点残差。然而当工程师或外部 Coding Agent 将单节点模型外推到 8–144 卡集群并回答以下两类核心架构决策时，现有标准库仍缺少三块关键分布式物理机制：

1. **多机 TP/EP 通信协议跳变、同步偏斜与热点专家木桶效应（集群形态 B）**：
   - 现有 `all_reduce@1` 与 `hier_collective@1` 仅使用单一固定 `alpha_ns` 与均匀负载假设。真实跨机 RDMA（如 DeepEP 小包 Eager / 低延迟纯 RDMA 与大包 Rendezvous / Normal 转发）在小消息 Decode 与大消息 Prefill 之间存在明显的**协议握手时延阶跃**、**反向控制/ACK 交叉流开销**以及**多卡发射/屏障同步偏斜**。
   - 在大规模专家并行（如 `EP32`～`EP144`）中，动态路由偏斜使承载热门专家的最慢 Rank 成为全局 Combine 屏障的木桶短板（Straggler），而冗余专家复制与节点内分组路由（如 DeepSeek `EPLB`）正是为了压低这一放大比与跨机流量占比。
2. **Llumnix 式追加写两阶段在线 KV 迁移与故障回退（集群形态 A & B 共用）**：
   - 现有 `kv_transfer@1` 仅刻画 Prefill 结束后的单次阻塞式 P→D 传输，无法表达正在 Decode 的长上下文请求在负载均衡、潮汐扩缩容或链路/混部告警下的**在线热迁移**。
   - 真实在线推理迁移（如 Llumnix OSDI '24）利用 KV Cache **历史块只读、新块追加写**的不变量：Stage 1 源端不中断 Decode，后台并发迭代拷贝历史 KV 页；Stage 2 仅短时冻结末轮极小增量 KV 页（及不可预拷贝的原地覆写循环状态/SSM 槽），将停顿控制在**与序列长度解耦的常数级单步 TPOT 毛刺**，并在目标池满或网络断流超时时无泄漏回退源端。
3. **`xPyD` PD 分离两段式背压、二级压制→迁出治理与静态配比基线对账（集群形态 A）**：
   - 一线 PD 分离部署（如 Mooncake、DistServe、SGLang PD 与 `pd-bench`）中，D 端请求先后经历 **目标 KV 预分配排队（`prealloc_queue`）** 与 **跨机网卡传输排队（`transfer_queue`）**，且在长上下文高命中场景下开启 **D 端前缀缓存共享** 可同时突破单机并发槽位上限并削减 P→D 跨机传输字节数。
   - 工程上常用 `min(x·P_qps, y·D_qps) × 0.90` 的静态线性经验折扣估算 `xPyD` 配比，但固定折扣无法预判突发流量、RDMA 降速不报错（Brownout）、D 端 KV 容量悬崖或在线迁移毛刺对**逐请求联合 Goodput（TTFT 与 TPOT 同时达标）**的击穿边界。

### 1.2 无本地多机实机条件下的双轨证据分级

鉴于当前开发与验证环境拥有单机 GPU（RTX 5090 D / RTX 4070 Laptop）而无本地多节点 RDMA 实机集群，`v0.5b` 建立严格的**双轨证据分级制度**：

- **Tier-A · 公开一手实机 Trace 与权威基准交叉对账（`published_benchmark_crosscheck`）**：
  直接采用上游开源项目公开发布的实机 Profiler 轨迹、算法真值与实测样表检验结构模型，零拟合、零硬编码：
  1. **`deepseek-ai/profile-data` + `DeepSeek-V3/R1 Inference System Overview` + `DeepEP` + `EPLB`**：使用官方公开的 H800 PyTorch Profiler Chrome Trace（`prefill.json`：4 机 `EP32, TP1` 16K tok/GPU 双微批重叠；`decode.json`：16 机 `EP128, TP1` 4K KV 128 并发纯 RDMA 零 SM 占用双微批重叠）、`EPLB` 冗余专家分层/全局装箱算法真值，以及线上 H800 节点吞吐锚点（Prefill `~73.7k input tok/s/node` @ `56.3%` 缓存命中，Decode `~14.8k output tok/s/node` @ 平均 `4989` KV 长度）。
  2. **`Llumnix`（OSDI '24）公开迁移规律对账**：检验 4K→128K 上下文长度扩展下 Stage 2 停顿窗口（单步 TPOT 毛刺）的 $O(1)$ 长度无关性（对比 `max_precopy_rounds=0` 传统全量 Stop-and-copy 的 $O(L)$ 线性恶化），以及突发负载不均/混部压制下的尾延迟与逐请求 Goodput 恢复规律。
  3. **`mantuoluozk/pd-bench` 公开 8 卡 SGLang `0.5.18` 实测样表 + Mooncake/DistServe 规律对账**：以公开的 `100K 输入 / 1K 输出`（90% 前缀缓存，`1P = 3.632 QPS`、`1D = 1.778 QPS` → `1P2D`）为锚点，系统对比静态线性 `0.90` 折扣基线与 InfraRig DES 集群仿真在泊松/突发到达、RDMA 降速与 D 端前缀共享开关下的分歧与反转边界。
- **Tier-B · 本机已标定单卡先验 → 多机集群解析外推（`single_node_calibrated_cluster_extrapolation`）**：
  复用本机 RTX 5090 D 已冻结的算子/缓存标定先验组装多机集群约束 DSE 与 VoI 最小补测探针规划，并开展新一轮**零提示盲测外部 Coding Agent** 集群架构选型评估。所有报告与文档显式标注该证据等级，绝不将解析外推伪装为本地多机实测。

### 1.3 目标、非目标与反目标

**目标（Goals）**：
- **`core/` 与 `assembly/` 零侵入**：不修改 `infrarig/core/` 与 `infrarig/assembly/` 任何一行代码；保持纯 Python 3.11+ 标准库精确有理数运行（`SimPy` 可选且严格保持 `Heap == SimPy` 双后端等价）。
- **向后兼容与哈希冻结保护**：对现有积木（`all_reduce@1`、`all_reduce_compute@1`、`rdma_compute_path@1`、`hier_collective@1`、`grouped_moe_op@1`、`kv_transfer@1` 与四个标准 batcher）的所有新增参数均具有中性默认值，且在默认值下从 `Block.params` 中省略，确保全部历史冻结 Model JSON 的 SHA-256 逐字不变。
- **正交可组合的新标准积木（目录 `56 → 62`）**：新增 `live_kv_migrator@1`、`migration_driver@1`、`qos_escalation_controller@1`、`pd_router@1`、`pd_prefill_endpoint@1` 与 `pd_decode_endpoint@1`，使任意 `xPyD` 分离集群、D 端共享前缀缓存、两阶段在线迁移与压制→迁出闭环均可纯靠标准积木拼装并通过 `python -m infrarig <model.json>` 脱离源码重放。
- **去厂商化研究辅助工具**：在 `infrarig/library/research.py` 提供冗余专家均衡偏斜推导（`derive_ep_straggler_profile`）、多卡同步偏斜推导（`derive_rank_skew_ns`）以及静态线性 `xPyD` 配比对照基线（`estimate_static_pd_sizing`）。

**非目标（Non-Goals）**：
- 不做包级（Packet-level）RoCE PFC 暂停帧、交换机队列微突发或拥塞控制协议（DCQCN/TIMELY）周期级仿真；网络非线性争用与降级继续通过 `FlowNetwork`、`ResourcePolicy(sharing="nonlinear")` 与 `fault_profile@1` 表达。
- 不实例化 `EP144` 的 `144×144` 全连接微观路径图（保留小规模 `N×N` `rdma_compute_path@1` 作精确交叉核验，大规模 EP 采用 `hier_collective@1` + 解析热点放大因子）。
- 不引入任何外部通信库、PyTorch 或压测工具运行时依赖；不开发 L2/L3 Web 前端。

**反目标（Anti-Goals）**：
- **严禁硬编码厂商/模型/报告魔法常数**：`infrarig/` 源码中不得出现 `deepseek`、`h800`、`5090`、`sglang`、`llumnix`、`0.90`（作为硬编码集群魔法修正）、`73700`、`14800` 等特定硬件或论文拟合常数（文档 docstring 的 `Reference(s)` 学术引用除外）。
- **严禁容量泄漏或静默丢请求**：在线迁移发生目标池满、链路断流或超时回退时，`src_pool` 与 `dst_pool` 必须满足严格整数容量守恒（`free + reserved_pending + allocated == capacity`），回退请求必须完整走 `fallback` 端口继续服务。
- **严禁混淆证据等级**：不得把 Tier-A 公开文献对账或 Tier-B 单卡外推表述为“本地多机集群实测验证通过”。

---

## 2. 备选架构与选型决策

| 路线 | 做法 | 核心取舍 | 结论 |
|---|---|---|---|
| **方案 1 · 分层多尺度标准积木 + 公开 Trace/基准双轨对账** | 聚合集合通信扩展协议阶跃/偏斜/热点因子 + `EPLB` 数学推导辅助；内核原生租约实现 `live_kv_migrator@1`、`qos_escalation_controller@1` 与 `pd_router@1` 家族；结合 3 组公开实机基准 + 1 组 5090 D 外推盲测 Agent 验证 | 秒级完成 `EP32`～`EP144` 与多配比 `xPyD` 约束 DSE，同时保留共享 RDMA 动态争用、单步 TPOT 迁移毛刺与故障零泄漏回退的精确因果语义 | **采用** |
| 方案 2 · 全显式逐 Rank 拓扑展开 | 将 32～144 张卡的每个 Rank 与 $N^2$ 条跨机路径全部实例化为独立 Actor | 8 卡以内直观，但 `EP32`/`EP144` 下每层达 $10^3 \sim 2\times 10^4$ 个路径 Actor，JSON 体积与 DSE 耗时膨胀百倍以上 | 放弃（仅保留 `<=8` Rank 交叉校验） |
| 方案 3 · 纯排队论/静态解析外推层 | 单机用 DES，多机配比与迁移全部退化为静态闭合公式 | 毫秒级但丢失 RDMA 在途速率重算、Stage 2 毛刺对逐请求 Goodput 的击穿以及故障闭环控制 | 作为 `M5b-3` **静态对照基线**保留，不作主模型 |

---

## 3. 子里程碑详细技术契约

### 3.1 `M5b-1` · 小包协议阶跃、多卡同步偏斜与 EP 热点木桶效应

#### 3.1.1 分段协议启动时延、反向 ACK 开销与同步偏斜（`comm_ops.py` & `hier_collective.py`）

对单域与多维集合通信引入统一精确有理数辅助函数（位于 `infrarig/components/comm/comm_ops.py`）：

1. **分段协议时延阶跃 `protocol_steps`**：
   - 类型：`list[[min_bytes: int >= 1, step_alpha_ns: int >= 0]]`（按 `min_bytes` 严格递增，默认 `[]`，默认时不在 `Block.params` 落盘）。
   - 数学模型（参照 SimGrid SMPI `smpi_config` / LV08 Eager → Rendezvous 协议切换）：给定参与本次阶段判断的消息字节数 $S_{\text{msg}} \ge 0$ 与基础启动时延 $\alpha_0 = \text{alpha\_ns}$：
     $$\alpha_{\text{proto}}(S_{\text{msg}}) = \begin{cases} \alpha_0, & S_{\text{msg}} < b_0 \text{ 或 } \text{protocol\_steps 为空} \\ \alpha_k, & k = \max \{ j \mid b_j \le S_{\text{msg}} \} \end{cases}$$
   - 在 `hier_collective@1` 中分别支持 `protocol_steps_intra`（按单分块字节 $\lceil S / K \rceil$ 查表）与 `protocol_steps_inter`（按跨机阶段单分块字节查表：AllReduce/RS/AG 为 $\lceil S / (K \cdot N_{\text{intra}}) \rceil$，All-to-All 为 $\lceil S / K \rceil$）。
2. **多卡发射/屏障同步偏斜 `rank_skew_ns`**：
   - 类型：`int >= 0`（默认 `0`，默认省略）。
   - 数学模型（参照 Vidur 多卡同步抖动模型）：当有效参与通信的 Rank 数 $> 1$ 且该操作非零旁路时，总固定前导等待为：
     $$T_{\text{fixed}}(S_{\text{msg}}) = \alpha_{\text{proto}}(S_{\text{msg}}) + \text{rank\_skew\_ns}$$
     （在 `hier_collective@1` 中，`rank_skew_ns` 仅在整次集合通信启动首个分块的第 0 阶段前施加一次 `Fixed(rank_skew_ns)` 或并入首块首阶段前导时延，避免被 `chunks = K` 重复乘 $K$ 倍）。
3. **反向控制/ACK 交叉流开销 `ack_overhead_bps`**：
   - 类型：`int` in `0..10000`（默认 `0`，默认省略）。
   - 数学模型（参照 SimGrid LV08 反向 ACK 带宽占用与 RDMA CQE/ACK 帧开销）：在总线因子 $\gamma$ 与分段带宽效率 $\eta(S)$ 算得有效载荷 $B_{\text{eff}}$ 后，反向 ACK/控制帧仅消耗**物理网络链路带宽**而不额外消耗 GPU 归约 SM 算力。因此在 `_make_comm_flow` 中保持 `Flow.remaining = B_eff`，将网络资源需求系数设为 $a_{\text{link}} = (10000 + \text{ack\_overhead\_bps}) / 10000$（无 SM 争用时等价于传输 $B_{\text{wire}} = B_{\text{eff}} \cdot a_{\text{link}}$），同时保持 GPU 计算资源需求系数仍为 `compute_flops_per_byte`（不把网卡 ACK 计入 SM FLOPs）。
   - 适用积木：`all_reduce@1`、`all_reduce_compute@1`、`rdma_compute_path@1`（支持 `protocol_steps` 与 `ack_overhead_bps`）及 `hier_collective@1`（支持 `protocol_steps_intra`、`protocol_steps_inter`、`ack_overhead_bps`、`rank_skew_ns`）。

#### 3.1.2 EP 热点木桶放大与分组路由跨机缩放（`hier_collective.py` & `moe.py`）

1. **`hier_collective@1` 的热点与跨机路由系数**（保持 `requires = {"intra_link", "inter_link"}` 不变，确保 100% 向后兼容）：
   - `straggler_factor`：`int >= 1` 或 `'p/q'` 有理数 `>= 1`（默认 `1`，默认省略）。最慢热点 Rank 相对理想均分流量的接收/发送放大比 $\sigma_{\text{strag}} \ge 1$，将各阶段有效字节数乘以 $\sigma_{\text{strag}}$。
   - `inter_traffic_scale`：`int` 或 `'p/q'` 有理数 $\in [0, 2]$（默认 `1`，默认省略）。用于表达节点级分组受限路由（如 DeepSeek-V3 将每个 Token 限制在最多 $M$ 个目标节点）或冗余专家局部化对跨机 `inter` 阶段流量的缩放：当 `inter_traffic_scale == 0` 时跨机 `inter` 阶段字节数为 `0`（若同时 `alpha_inter == 0` 则该阶段自动旁路）。
2. **`grouped_moe_op@1` 的同步 EP 热点计算/访存木桶系数**（`infrarig/components/operators/moe.py`）：
   - 新增可选参数 `straggler_factor`：`int >= 1` 或 `'p/q'` 有理数 `>= 1`（默认 `1`，默认省略）。
   - 数学模型：在同步 EP 屏障下，全局步耗时由承载最多路由 Token 的最慢 Rank 决定，而 DP 复制的常驻共享专家（`shared_intermediate_size = I_shared`）在每张卡上负载恒定为本地 `T` 个 Token。因此仅对**路由专家分支**施加 $\sigma_{\text{strag}}$ 放大：
     $$T_{\text{routed}} = T \cdot \sigma_{\text{strag}}, \qquad E_{\text{active}} = \min\!\left(N_{\text{local}},\ T_{\text{routed}} \cdot K,\ f_{\text{occ}}(N_{\text{local}}, K, T_{\text{routed}}, \text{routing\_skew\_bps})\right)$$
     $$\text{FLOPs} = L \cdot M \cdot 2 \cdot H \cdot \left(T_{\text{routed}} \cdot K \cdot I_{\text{moe}} + T \cdot I_{\text{shared}}\right)$$
     （其中 `_expected_active_experts` 将单 Token 边界守卫扩展为 `tokens <= 1` 返回 `top_k`，对分数 `T_routed > 1` 正常评估并受 $T_{\text{routed}} \cdot K$ 上界约束；当同时提供 1D `calib_points` 时，`interp_1d_clamped` 锚定在热点卡实际处理的有效路由负载 $T_{\text{routed}}$ 上。）路由激活读写 `A_routed` 同样按 $T_{\text{routed}}$（含可选 `sector_bytes` 对齐）计算，共享专家权重与激活保持 `1x`。当 `straggler_factor == 1` 时与 `v0.4.2` 逐字等价。
3. **去厂商化 EPLB 偏斜与跨机比例推导辅助函数（`infrarig/library/research.py`）**：
   - 新增并导出 `derive_ep_straggler_profile(expert_loads, *, num_ranks, num_nodes=1, num_redundant_experts=0, policy="none", num_groups=1) -> EPStragglerProfile`：
     - **整除与前置校验**（对齐上游 `deepseek-ai/EPLB` 与真实 `EP144` `256+32=288` 场景）：要求 $E = \text{len(expert\_loads)} \ge 1$、$\text{num\_ranks} \ge 1$、$\text{num\_nodes} \ge 1$、$\text{num\_redundant\_experts} \ge 0$、$\sum w_e > 0$、`num_ranks % num_nodes == 0`、`(E + num_redundant_experts) % num_ranks == 0`；当 `policy == "none"` 时要求 `num_redundant_experts == 0`（隐含 `E % num_ranks == 0`）；当 `policy == "hierarchical"` 时额外要求 `E % num_groups == 0`、`num_groups % num_nodes == 0` 且 `num_redundant_experts % num_nodes == 0`，任一不满足均抛出 `ValueError`（禁止静默回退）。
     - **静态基线与复制装箱规则**：
       - `raw_straggler_factor`：采用**保序连续均分切分**（`q, rem = divmod(E, R)`，前 `rem` 个 Rank 连续承载 `q + 1` 个专家，其余承载 `q` 个；当 `E % R == 0` 时即每 Rank `E // R` 个）计算未均衡静态 EP 的 $\max_r L_r / \bar{L}$（精确 `Fraction`；`num_ranks == 1` 时为 `1`）。
       - `policy == "none"`：不执行重排，`balanced_straggler_factor == raw_straggler_factor`。
       - `policy == "global"`：全局贪心迭代 `num_redundant_experts` 次，每次为当前人均副本负载 `Fraction(w_e, c_e)` 最大的专家增加 1 个副本（并列取最小专家 ID），随后将全部副本按 `Fraction(w_e, c_e)` 降序 LPT（Largest-Processing-Time）装入当前总负载且剩余槽位未满的 Rank。
       - `policy == "hierarchical"`：先按专家组总负载降序 LPT 将 `num_groups` 均匀装入 `num_nodes`，再在每个节点内部独立执行 `num_redundant_experts // num_nodes` 次贪心复制与节点内 GPU LPT 装箱。
     - **跨机流量缩放系数 `inter_node_traffic_scale` 精确公式**：
       - 当 `num_nodes == 1` 时返回 `Fraction(0)`。
       - 当 `num_nodes > 1` 时，记 $f_{\text{local}}(e) = |\{\text{承载专家 } e \text{ 至少 1 个副本的节点}\}| / N_{\text{nodes}}$。在均匀 DP 源节点请求与同节点副本优先路由下，跨机路由概率为 $p_{\text{inter}} = \left(\sum_e w_e (1 - f_{\text{local}}(e))\right) / \sum_e w_e$，相对均匀无复制基线 $p_{\text{unif}} = (N_{\text{nodes}} - 1) / N_{\text{nodes}}$ 的缩放系数为：
         $$\text{inter\_node\_traffic\_scale} = \frac{p_{\text{inter}}}{(N_{\text{nodes}} - 1) / N_{\text{nodes}}} \in [0, 1]$$
         （无跨节点冗余副本时恒等于 `Fraction(1)`，随热门专家跨节点复制单调下降。）
   - 新增并导出 `derive_rank_skew_ns(single_rank_jitter_ns, ranks) -> int`：基于给定单卡发射抖动标准差与多卡极值阶统计量近似 $\lfloor \sigma \cdot \sqrt{2 \ln R} \rfloor$（$R=1$ 时为 `0`），供工作区显式换算 `rank_skew_ns`。

---

### 3.2 `M5b-2` · Llumnix 式两阶段在线 KV 迁移（`live_kv_migrator@1`）与两段式背压拆解

#### 3.2.1 Disaggregated / 迁移目标端直接入 Decode 模式（`batching.py`）

在四个服务级组批器（`serving_batcher@1`、`cached_serving_batcher@1`、`spec_batcher@1`、`spec_serving_batcher@1`）上新增可选布尔参数：
- `assume_prefilled: bool = False`（默认 `False`，默认时从 `Block.params` 省略）。
- 精确语义：
  - 当 `assume_prefilled=True` 时，到达 `arrive` 端口的请求 `(req_id, prompt_tokens, max_new_tokens, prefix_key, kv_bytes_per_token, slo_ns)` 表示其 `prompt_tokens` 历史 KV 已由上游 Prefill 实例或源迁移实例计算并传入目标节点。
  - 若 `use_cache=True` 且 `prefix_key != ""` 且 `prompt_tokens >= page_size`，沿用现有 `batching.py` 规则向本地前缀缓存（如 D 端 `radix_prefix_cache@1`）查询并 pin 住最多 `(prompt_tokens - 1) // page_size` 页共享前缀（保留至少 1 个非共享后缀 Token，记 `matched_tokens = matched_pages * page_size`）；随后将请求初始进度直接设为 `computed = prompt_tokens`、`cached_prefix_tokens = matched_tokens`。
  - 在首个调度步中，由于 `computed == target_prompt`，组批器**零重复计算 Prefill FLOPs**，直接为私有后缀 `private_tokens = (prompt_tokens + take) - cached_prefix_tokens` 在目标 `kv_pool` 分配页并进入 `decode` 阶段（`first_token_ns` 在首个目标 Decode 步完成时记录）。注：上游 `kv_transfer@1` 在 `done` 发出前释放目标池传输暂存租约、下游 `D Batcher` 在下一微步申请稳态页的 1 微步交接间隙属于 `v0.5b` 显式接受的无侵入简化（容量背压已在 `kv_transfer` 预分配与 `D Batcher` `watermark_pages` 两处共同守卫）。

#### 3.2.2 `kv_transfer@1` 两段式排队可观测升级（`comm_ops.py`）

不改变 `kv_transfer@1` 的任何输入参数、端口或执行时序（历史冻结哈希 100% 不变），为其挂载 `finish=comm.kv_transfer_report`，在仿真结束报告中精确拆分（对齐 `pd-bench` `DECODE_PREALLOC_QUEUE` 与 `DECODE_TRANSFER_QUEUE` 物理口径）：
- `completed_ops: int`
- `total_bytes: int`
- `total_prealloc_wait_ns: Fraction`、`max_prealloc_wait_ns: Fraction`（在目标 `kv_pool` 上从 `Acquire` 到 `Granted` 的容量阻塞等待时长）
- `total_transfer_ns: Fraction`、`max_transfer_ns: Fraction`（获批租约后 `alpha_ns` + 3-hop RDMA `Flow` 在途传输时长）
- `peak_prealloc_queue: int`（同时等待 `kv_pool` 预分配的请求峰值）与 `peak_transfer_queue: int`（同时在网卡上传输的请求峰值）
- `ops: dict[op_id, {"bytes", "pages", "prealloc_wait_ns", "transfer_ns"}]`

#### 3.2.3 新标准积木 `live_kv_migrator@1` 与 `migration_driver@1`

```mermaid
stateDiagram-v2
    [*] --> SrcPinned: 收到 migration_req@1\nAllocate(src_pool) -> 降级 Borrow(READ)
    SrcPinned --> PreallocTarget: Acquire(Allocate(dst_pool), on_busy)
    PreallocTarget --> FallbackSource: Denied(BUSY) 或 abort_timeout_ns 触发 Cancel
    PreallocTarget --> Stage1Precopy: Granted (记录 prealloc_wait_ns)\nmax_precopy_rounds >= 1 且 dirty_pages > threshold
    PreallocTarget --> Stage2Freeze: Granted 且 (max_precopy_rounds == 0\n或 dirty_pages <= threshold)
    Stage1Precopy --> Stage1Precopy: 单轮 Flow 完成，源端并发推进 g_r 步 Decode\n追加新 KV 页；若仍需下一轮则继续
    Stage1Precopy --> Stage2Freeze: dirty_pages <= threshold\n或达到 max_precopy_rounds 或 remaining == 1
    Stage1Precopy --> FallbackSource: abort_timeout_ns 触发 Stop(Flow)
    Stage2Freeze --> CommitHandoff: 源端暂停 Decode\n传输末轮增量 KV + aux_state_bytes 完成
    Stage2Freeze --> FallbackSource: abort_timeout_ns 触发 Stop(Flow)
    CommitHandoff --> [*]: Release+Retire(src_pool & dst_staging)\nEmit("handoff", request@1) -> 目标 D Batcher
    FallbackSource --> [*]: Release+Retire(dst_pool & src_staging)\nEmit("fallback", request@1) -> 源端 D Batcher (0 泄漏)
```

1. **端口与资源绑定契约**：
   - 积木名：`live_kv_migrator@1`（`layer="cluster"`，实现位于 `infrarig/components/cluster/live_migration.py`，构建器位于 `infrarig/library/blocks/cluster.py`；`infrarig/components/` 同步补齐一级子包 `cluster/`，与 `library/blocks/cluster.py` 及 `--layer cluster` 严格 1:1 对应，原 `components/comm/cluster_control.py` 保留向后兼容重导出）。
   - 输入端口：`arrive` — `Port("migration_req@1", "mig_id,kv_tokens,remaining_tokens,prefix_key,kv_bytes_per_token,slo_ns,aux_state_bytes", external=False, fanin=True, validate=validate_migration_req)`。
   - 输出端口：
     - `handoff` — `replace(_INTERNAL_REQUEST, fanout=True)`（迁移成功提交，输出更新后的 `request@1` 至目标实例 `serving_batcher@1(assume_prefilled=True)` 的 `arrive` 端口）。
     - `fallback` — `replace(_INTERNAL_REQUEST, fanout=True)`（目标池繁忙拒绝或断流超时回退，输出未丢失进度的 `request@1` 回源实例 `arrive` 端口）。
   - 资源绑定：`{"src_pool": ("pool", "page"), "dst_pool": ("pool", "page"), "tx": ("flow", "B/ns"), "fabric": ("flow", "B/ns"), "rx": ("flow", "B/ns")}`，计费标签 `("transfer",)`。
     - 校验 `src_pool != dst_pool`；物理流路径按 `unique_links = tuple(dict.fromkeys((tx, fabric, rx)))` 去重构造 `Flow`，因此构建器 `live_kv_migrator(...)` 同时支持传单条共享网卡 `link=...`（自动绑定至 `tx=fabric=rx=link`）或显式 3-hop `(tx=..., fabric=..., rx=...)`。
2. **参数与四段式数学模型**：
   - `page_size: int >= 1`（默认 `16`）
   - `src_step_ns: int >= 1`（Stage 1 并发拷贝期间源端每生成 1 个新 Decode Token 的步耗时 ns）
   - `max_precopy_rounds: int >= 0`（默认 `3`；设为 `0` 时退化为纯 Stop-and-copy 对照基线）
   - `stop_copy_threshold_pages: int >= 1`（默认 `2`：未拷贝脏页数 $\le$ 该阈值时进入 Stage 2）
   - `alpha_ns: int >= 0`（默认 `0`：Stage 1 每轮 RDMA 启动时延）
   - `stage2_alpha_ns: int >= 0`（默认 `0`：Stage 2 冻结握手与启动时延）
   - `src_on_busy: "WAIT" | "REJECT"`（默认 `"WAIT"`：初始源池页申请策略；若被 `"REJECT"` 拒绝则立即零泄漏走 `fallback` 并记 `abort_reason="src_busy"`）
   - `dst_on_busy: "WAIT" | "REJECT"`（默认 `"WAIT"`）
   - `abort_timeout_ns: int >= 0`（默认 `0` 表示不设超时；`> 0` 时从迁移启动刻起挂载 `Fixed(abort_timeout_ns)` 看门狗定时器；双向对迁场景若采用 `dst_on_busy="WAIT"`，调用方应配置 `abort_timeout_ns > 0` 或 `dst_on_busy="REJECT"` 以打破对称满池等待）
   - `flow_weight: int >= 1 | 'p/q'`（默认 `1`：跨机链路公平共享权重）
   - `stage: str`（默认 `"kv_migrate"`）
   - **关键不变量与所有权边界**：
     - **自包含迁出窗口所有权（无双重计费）**：`live_kv_migrator@1` 承载正在迁出请求的迁移期生命周期——请求在进入该积木期间尚未驻留在下游 `src_batcher` 或 `dst_batcher` 中，迁移成功后经 `handoff` 送入 `dst_batcher(assume_prefilled=True)`，中止回退后经 `fallback` 送入 `src_batcher(assume_prefilled=True)`，从而既严格满足 `Capacity.retire()` 的 `owner == actor` 约束，又绝不与活跃 Batcher 双重占用 `src_pool` 或触发 `duplicate request id`。
     - **源端 `Borrow(READ)` 只读并发钉住与目标池一次性上界预分配（消除 Stage 1 AB-BA 死锁）**：
       - 源端初始历史页 $P_{\text{src},0} = \lceil \text{initial\_kv\_tokens} / \text{page\_size} \rceil$ 分配后立即释放初始 `WRITE` 租约并申请 `Borrow(ref, mode="READ")` 持有至迁移结束。
       - 目标池在 `PreallocTarget` 阶段**一次性预分配迁移期最大可能页数** $P_{\text{dst,max}} = \lceil (\text{initial\_kv\_tokens} + \text{remaining\_tokens} - 1) / \text{page\_size} \rceil$（受 `dst_on_busy` 控制并计入 `prealloc_wait_ns`），Stage 1 迭代期间**不再向 `dst_pool` 阻塞扩容**，从根源上消除持有 `src_pool` 等待 `dst_pool` 扩容的死锁。
     - **Stage 1 源端并发追加生成与精确字节守恒**：
       - 第 $r$ 轮 Stage 1 的总流逝时间 $\Delta t_r = t_{\text{round\_end}} - t_{\text{round\_start}}$ **包含本轮 `alpha_ns` 启动握手与 `Flow` 传输时长**（后台 RDMA 握手不暂停源端 GPU Decode），传输量采用精确未拷贝 Token 字节数 $B_r = (\text{current\_kv\_tokens} - \text{copied\_tokens}) \cdot \text{kv\_bytes\_per\_token}$，页阈值 `dirty_pages = ceil((current_kv_tokens - copied_tokens) / page_size) <= stop_copy_threshold_pages` 仅作为进入 Stage 2 的判据，保证 Stage 1 + Stage 2 的 KV 总传输字节数精确等于 $\text{final\_kv\_tokens} \cdot \text{kv\_bytes\_per\_token}$。
       - 单轮完成后，累积子步时间 $t_{\text{acc}} = t_{\text{rem}} + \Delta t_r$，源端无停顿推进 $g_r = \min(\text{remaining\_left} - 1, \lfloor t_{\text{acc}} / \text{src\_step\_ns} \rfloor)$ 个新 Token（保留至少 `1` 个待生成 Token 使下游 `request@1` 恒满足 `max_new_tokens >= 1`）。若新增 Token 跨页需在 `src_pool` 追加页，统一采用非阻塞 `on_busy="REJECT"`：一旦 `src_pool` 已满无法追加新页，立即提前转入 **Stage 2 Freeze** 将请求迁往已预留好空间的 `dst_pool`（贴合真实源池耗尽触发紧急切流的物理行为）。
     - **Stage 2 冻结与单步 TPOT 毛刺计费**：进入 Stage 2 后源端停止推进 Decode，传输 $B_{\text{stage2}} = (\text{current\_kv\_tokens} - \text{copied\_tokens}) \cdot \text{kv\_bytes\_per\_token} + \text{aux\_state\_bytes}$。精确停顿窗口 $\text{downtime\_ns} = t_{\text{commit}} - t_{\text{stage2\_start}}$，该请求在迁移步经历的峰值单步间隔为 $\text{peak\_tpot\_ns} = \text{src\_step\_ns} + \text{downtime\_ns}$。
     - **超时平局决胜与零泄漏回退**：通过确定性活动命名排序（传输活动前缀 `<` 看门狗定时器活动前缀），当 Stage 2 传输完成时刻**恰好等于** `t_0 + abort_timeout_ns` 时，**迁移完成（`handoff`）优先胜出**；仅当严格超时（看门狗触发时迁移尚未提交）或 `Denied("BUSY")` 时触发回退。无论走 `handoff` 还是 `fallback`，均在同一微步内释放并 `Retire` 本次迁移在 `src_pool` 与 `dst_pool` 持有的全部临时对象，保证零悬挂租约与零池容量泄漏。
3. **配套外部驱动积木 `migration_driver@1`（`layer="workload"`）**：
   - 由于 `assembly/validation.py` 规定 `external=True` 输入端口不可同时 `fanin=True` 且所有输出端口必须连线，提供 `migration_driver@1`（实现归入 `infrarig/components/workloads/`、构建器归入 `infrarig/library/blocks/workloads.py`，并在 `components/workloads/__init__.py` 统一汇总导出全部 7 个流量源/驱动；输入：`arrive` 为 `external=True` 的 `migration_req@1`，`handoff` 为 `_INTERNAL_REQUEST`，`fallback` 为 `_INTERNAL_REQUEST`；输出：`send` 为内部 `migration_req@1`），用于独立迁移基准测试与 `C12–C15` 最小反例回归。

---

### 3.3 `M5b-3` · 二级压制→迁出治理、`xPyD` 集群路由与双轨验证

#### 3.3.1 二级压制→迁出控制器 `qos_escalation_controller@1`（`components/cluster/control.py`）

为保证现有 `qos_controller@1`（零输出端口）在所有历史模型中 100% 兼容，新增二级治理积木 `qos_escalation_controller@1`（`layer="cluster"`）：
- 输入端口：`control`（`qos_signal@1`，外部 `'start' | 'stop'`）。
- 输出端口：`escalate`（`Port("migration_req@1", ..., fanout=True)`，直连 `live_kv_migrator@1.arrive`）。
- 继承 `qos_controller@1` 全部一阶段滞回压制/恢复参数，并新增：
  - `escalate_after_ticks: int >= 1`（默认 `3`）：与 `qos_controller@1` 保持一致采用严格大于号 **`val > high_watermark`** 判定违约；维护连续违约计数 `breach_streak`（`val > high_watermark` 时 `+1`，`val <= high_watermark` 时清零）。当 `breach_streak >= escalate_after_ticks` 且冷却计数归零时，触发一次二级在线迁出请求（触发后**不重置 `breach_streak`**，仅靠冷却窗口节流或观测恢复至 `<= high_watermark` 自然解除）。
  - `escalate_cooldown_ticks: int >= 0`（默认 `2`）：若在第 $k$ 个采样周期（0-based）触发了一次迁出，则后续 $K = \text{escalate\_cooldown\_ticks}$ 个采样周期（$k+1 \dots k+K$）抑制再次迁出，最早允许下一次迁出的周期为 **$k + K + 1$**（当 $K = 0$ 时，$k + 1$ 即可连续触发，用于复现无冷却遥测滞后下的过迁抖动反例 `C15`）。
  - `migration_plan: list[[mig_id, kv_tokens, remaining_tokens, prefix_key, kv_bytes_per_token, slo_ns, aux_state_bytes]]`：预声明的待迁出候选请求队列，每次升级触发按序弹出一条发往 `escalate` 端口；队列耗尽后仅维持一阶段带宽压制并记录 `exhausted_escalations` 计数。

#### 3.3.2 去厂商化 `xPyD` 分离路由家族：`pd_router@1`、`pd_prefill_endpoint@1`、`pd_decode_endpoint@1`

```mermaid
flowchart LR
    WL["open_workload@1 / request_source@1"] -->|request@1| R["pd_router@1 (xPyD 路由 + 联合 Goodput)"]
    R -->|routed_pd_req@1| PE0["pd_prefill_endpoint@1 (#0..x-1)"]
    PE0 -->|max_new=1| PB0["P Batcher + P Operators (+ P RadixCache)"]
    PB0 -->|request_done@1| PE0
    PE0 -->|routed_pd_done@1| R
    R -->|routed_pd_req@1| DE0["pd_decode_endpoint@1 (#0..y-1)"]
    DE0 -->|comm_op@1| KVX["kv_transfer@1 (D prealloc + RDMA Flow)"]
    KVX -->|comm_op@1| DE0
    DE0 -->|request@1| DB0["D Batcher (assume_prefilled=True) + D Operators (+ 可选 D RadixCache)"]
    MIG["live_kv_migrator@1"] -.->|handoff / fallback| DB0
    DB0 -->|request_done@1| DE0
    DE0 -->|routed_pd_done@1| R
    R -->|合并端到端 request_done@1| WL
```

为避免 `validation.py` 的未连线端口报错并支持任意 `num_p >= 1`、`num_d >= 1` 组合（实现位于 `infrarig/components/cluster/pd_disagg.py`）：

1. **`pd_router@1`（`layer="cluster"`）**：
   - 输入：`arrive`（`_INTERNAL_REQUEST`, `fanin=True`）、`p_done`（`_ROUTED_PD_DONE`, `fanin=True`）、`d_done`（`_ROUTED_PD_DONE`, `fanin=True`）。
   - 输出：`p_dispatch`（`_ROUTED_PD_REQ`, `fanout=True`）、`d_dispatch`（`_ROUTED_PD_REQ`, `fanout=True`）、`completed`（`_REQUEST_DONE`, `fanout=True`）。
   - 参数：
     - `num_p: int >= 1`、`num_d: int >= 1`
     - `p_policy: "round_robin" | "least_inflight" | "prefix_affinity"`（默认 `"least_inflight"`）
     - `d_policy: "round_robin" | "least_inflight" | "prefix_affinity"`（默认 `"least_inflight"`）
     - `affinity_max_load_skew: int >= 0`（默认 `2`，默认省略）：在 `"prefix_affinity"` 策略下，空 `prefix_key` 退化为 `"least_inflight"`；非空 `prefix_key` 取根段 `root = prefix_key.split("/")[0]` 计算跨进程确定性哈希 `h = zlib.crc32(root.encode("utf-8")) % N`（严禁使用 Python 随机盐 `hash()`）。若 `inflight[h] <= min(inflight) + affinity_max_load_skew` 则路由至 `h`，否则溢出至 `argmin(inflight)`（最小实例 ID 破平局）以避免热点前缀饿死其它节点。
     - `d_shared_prefix_caching: bool = False`、`page_size: int = 16`、`d_prefix_max_tokens: int = 0`、`d_cache_capacity_pages: int = 0`（后三项在默认时省略）：
       - 当 `d_shared_prefix_caching=True` 时，`pd_router@1` 为每个 `D_j` 维护一个按页计容量的本地 LRU 前缀目录（`d_cache_capacity_pages > 0` 时与 `D_j` 的 `l1_pool` 容量保持一致并在满额时按 LRU 淘汰目录项，防止已驱逐前缀被误跳过传输；`= 0` 表示无界目录）。
       - 前缀匹配支持两种键格式：(a) 与 `radix_prefix_cache@1` 一致的 `'/'` 分层 `#pages` 键（如 `"doc90k#360/q1#40"`，最长已缓存祖先匹配 `360 * page_size` 个共享 Token，仅传输后缀 `40 * page_size`）；(b) 扁平前缀键（如 `"docA"`，匹配长度取 `min(d_prefix_max_tokens if d_prefix_max_tokens > 0 else prompt_tokens - 1, prompt_tokens - 1) // page_size * page_size`，与 `batching.py` 保留至少 1 个非共享后缀 Token 的上界严格一致）。
       - P→D `kv_transfer` 字节数取 $\max(0, \text{prompt\_tokens} - \text{matched\_shared\_tokens}) \cdot \text{kv\_bytes\_per\_token}$。
     - `ttft_slo_ns: int = 0`、`tpot_slo_ns: int = 0`（可选逐请求双项 SLA 阈值，`> 0` 时在 `pd_router_report` 中直接统计逐请求联合达标率 `goodput_requests`、`goodput_pct` 与 `goodput_qps`！）
   - 端到端时序合并语义：
     - 请求到达 `t_arrive` → 路由至 `P_i`（以 `max_new_tokens=1` 运行 Prefill，完成时刻 `t_p_done`）。
     - 若原始请求 `orig_max_new_tokens == 1`（`p_only` 单 Token 请求），**直接在 `pd_router@1` 内部零开销旁路 D 端**（不触发 `d_dispatch`、`kv_transfer@1` 或 `D.kv_pool` 申请，`first_token_ns = completed_ns = t_p_done`）。
     - 若 `orig_max_new_tokens > 1`，路由至 `D_j`：先执行 `kv_transfer`（字节数为全量或 D 端前缀命中后的增量字节，完成时刻 `t_xfer_done`），随后送入 `D_j`（以 `remaining = orig_max_new_tokens - 1`、`assume_prefilled=True` 运行 Decode，完成时刻 `t_d_done`）。
     - 合并输出的 `request_done@1` 中：`first_token_ns = t_xfer_done`（首 Token 就绪并完成跨机交接时刻；报告中同时拆出 `prefill_only_ttft_ns = t_p_done - t_arrive`、`kv_handoff_ns = t_xfer_done - t_p_done`、`e2e_ttft_ns = t_xfer_done - t_arrive` 与 `decode_tpot_ns = (t_d_done - t_xfer_done) / (orig_max_new_tokens - 1)`，彻底透明无歧义！）。
2. **`pd_prefill_endpoint@1`（`layer="cluster"`）**：
   - 参数：`instance_id: int >= 0`。过滤 `target_id == instance_id` 的请求，将 `max_new_tokens` 改写为 `1` 送入本地 P Batcher，完成后包装 `(instance_id, req_done)` 回传 `pd_router.p_done`。
3. **`pd_decode_endpoint@1`（`layer="cluster"`）**：
   - 参数：`instance_id: int >= 0`。过滤 `target_id == instance_id` 的请求；先将 `(req_id, xfer_bytes)` 发往本节点绑定的 `kv_transfer@1`（触发 D 端 `kv_pool` 预分配排队 + 3-hop RDMA 传输），收到 `xfer_done` 后若 `remaining_tokens >= 1` 则送入本地 `D Batcher(assume_prefilled=True)`，若 `remaining_tokens == 0`（单 Token 请求）则立即回传完成。

#### 3.3.3 静态线性 `xPyD` 配比对照基线（`infrarig/library/research.py`）

新增纯标准库函数 `estimate_static_pd_sizing(p_qps, d_qps, *, input_len, output_len, p_gpus_per_node=8, d_gpus_per_node=8, discount=0.90, max_nodes_per_side=16) -> StaticPDSizingResult`：
- 抽离自 `mantuoluozk/pd-bench` `calculator.py` 的静态互质 `(rp, rd)` 枚举与 `min(rp * p_qps, rd * d_qps) * discount` 线性木桶公式，作为 `M5b-3` 集群约束 DSE 的**显式无事件基线（Static Heuristic Baseline）**，用于定量评估静态折扣在稳态匀速流量下的近似精度，以及在突发到达、RDMA 降速、D 端前缀共享与在线迁移下的预测失真度与选型遗憾（Decision Regret）。

---

## 4. 最小反例集与四项验证计划

### 4.1 新增内核/组件级最小反例（`C12–C15`）

在 `tests/` 中新增确定性双后端（`Heap == SimPy`）最小反例：
- **`C12` · 追加写两阶段 Pre-copy 长度解耦 vs 全量 Stop-and-copy 线性停顿**：在同一跨机带宽下将迁移上下文从 `4K` 扩展到 `64K`，验证 `max_precopy_rounds=3` 时 `downtime_ns` 恒定受控于 `stop_copy_threshold_pages`，而 `max_precopy_rounds=0` 时 `downtime_ns` 精确放大 `16×`。
- **`C13` · 迁移与前台 P→D `kv_transfer` 共享网卡动态争用及权重隔离**：验证 `live_kv_migrator@1` Stage 1 低权重后台流（如 `flow_weight="1/4"`）与高权重前台 `kv_transfer@1` 并发时，前台 TTFT 受保护且 `FlowNetwork` 在途速率精确重算。
- **`C14` · 目标池满 / 链路断流（`fault_profile@1` 置 `0 B/ns`）超时零泄漏回退**：注入中途断网触发 `abort_timeout_ns`，验证在途 `Flow` 被 `Stop`、`src_pool` 与 `dst_pool` 最终 `allocated == 0, reserved_pending == 0`，且请求 100% 经 `fallback` 在源端完成。
- **`C15` · 遥测延迟下的二级压制→迁出冷却防抖（Over-migration Prevention）**：对比 `escalate_cooldown_ticks=0`（遥测滞后引发连续过迁抖动）与 `escalate_cooldown_ticks >= ceil(telemetry_delay / interval)`（精确只迁出解除违约所需的最小请求数）。

### 4.2 集群级双轨对账与盲测实验（`experiments/cluster/`）

为确保离线 CI（`uv run --offline`）100% 可复现且不向仓库提交数十 MB 的原始外部 Profiler 文件，所有 Tier-A 公开基准数据统一提取为精简、自包含、带完整溯源元数据（上游仓库 URL、版本/日期、硬件规格与 `evidence_tier`）的冻结锚点 JSON，存放在 `experiments/cluster/anchors/` 下：

1. **`Tier-A1` DeepSeek H800 公开 Trace 与 EPLB 热点对账（`v05b_deepseek_ep_crosscheck.py` + `anchors/deepseek_profile_anchors.json`）**：
   - 提取并固化 `deepseek-ai/profile-data` 公开的 `prefill.json`（`EP32` 双微批重叠）与 `decode.json`（`EP128` 纯 RDMA 零 SM 占用重叠）关键阶段耗时比例与 `DeepSeek-V3/R1 Inference System Overview` 节点吞吐锚点，验证 `derive_ep_straggler_profile` 在偏斜专家权重（含 `EPLB` 官方 README 双层 12 专家示例）下的复制装箱结果一致性，并核对 H800 规格下的单节点 Prefill/Decode 吞吐量级与重叠收益方向。
2. **`Tier-A2` Llumnix 在线迁移与二级混部治理基准（`v05b_llumnix_migration_study.py` + `anchors/llumnix_osdi24_anchors.json`）**：
   - 复现 4K–128K 上下文迁移停顿曲线、混合模型 `aux_state_bytes`（SSM 状态槽）对 Stage 2 毛刺的增量影响，以及突发倾斜流量下“无迁移 vs 纯一阶段压流 vs 二级压流+迁出”的 P99 TPOT 与逐请求联合 Goodput 对比。
3. **`Tier-A3` PD 分离配比、`pd-bench` 锚点与静态 `0.90` 折扣失效边界（`v05b_pd_disagg_dse_study.py` + `anchors/pd_bench_sglang_anchors.json`）**：
   - 对齐 `pd-bench` 公开的 8 卡 SGLang `0.5.18` `100K/1K`（90% 缓存）`1P2D` 稳态锚点，进而扫描 `(到达突发度 × RDMA 链路降速 × D 端前缀共享开关 × xPyD 配比)`，用 `v0.3A` 反转边界定位器输出静态 `0.90` 折扣相对 DES 仿真的失效边界图谱。
4. **`Tier-B` 本机 5090 D 标定外推集群 DSE + 零提示外部盲测 Coding Agent 选型（`v05b_blind_agent_cluster_trial.py`）**：
   - 只读复用本机已冻结的 RTX 5090 D 混合架构单卡标定先验（[v041_longctx_eviction_study.py](../../experiments/qwen/v041_longctx_eviction_study.py) 中的 Qwen3.5-35B-A3B SGLang 算子/缓存参数，严禁修改任何已有冻结文件）构建多节点候选架构集（涵盖 `xPyD` 配比、EP 度、D 端前缀共享与二级迁移容灾开关），生成参考约束 Pareto 前沿与 VoI 最小补测探针；随后启动一个**零提示独立外部 Coding Agent**（仅可读仓库源码与文档，不可见 `experiments/cluster/` 参考脚本），检验其能否自主发现并使用 `v0.5b` 新积木完成集群选型、达到低选型 Regret 并严格遵守证据分级标注。

---

## 5. 留给实现者（Builder）的工程裁量范围

以下具体实现细节在满足上述契约与不变量的前提下由实现者自主决定：
- `infrarig/components/cluster/` 与 `infrarig/components/workloads/` 下新模块的具体内部私有辅助函数拆分（`cluster/control.py` 承载 `qos_controller` / `qos_escalation_controller` / `fault_profile` / `rate_control` 且 `comm/cluster_control.py` 保留重导出兼容；`cluster/live_migration.py` 承载 `live_kv_migrator`；`cluster/pd_disagg.py` 承载 `pd_router` 与两个 `pd_endpoint`；`workloads/drivers.py` 或 `workloads/sources.py` 承载 `migration_driver`）。
- `_ROUTED_PD_REQ` 与 `_ROUTED_PD_DONE` 的具体 `Port.unit` 字段命名字符串（须保证 `pd_router@1` 与 `pd_*_endpoint@1` 严格配对并通过 `validation.py` 校验）。
- `experiments/cluster/` 下公开参考锚点 JSON 的字段组织形式（须完整记录上游仓库 URL、公开配置参数与证据等级标签 `evidence_tier`）。
