<div align="center">

中文 | [English](../en/CONTRIBUTING.md)

</div>

# 参与 InfraRig 开发

工程师和 Agent 使用相同的工程与证据标准。[协作行为准则](CODE_OF_CONDUCT.md)约定如何评审和交接。[工程组织与扩展约定](DEVELOPMENT.md)维护目录职责、公共接口与验证命令。调整分层时同步更新该文档和[依赖边界测试](../../tests/test_boundaries.py)。

## 先确定要验证的行为

写下要回答的工程问题、输入条件和可观察结果。修复缺陷时，先用能触发问题的最小用例记录原有行为。重构时，保留可比较的基线，核对公共入口、事件顺序和决策结果。修改执行语义前，先给出当前原语无法维持的不变量及反例，对照[核心契约](CORE_CONTRACT.md)说明变化。

## 先复用，再局部细化

**工作区拥有系统设计。** 优先在[用户的 Python 文件](WORKSPACE.md)里写硬件选择、路由放置、调度策略与连线。重复子图可用 `@subsystem`。完整应用留在工作区，向运行库贡献独立测试过的组件或硬件资源组。评审时检查能否单独复制用户文件，在已安装的 wheel 上改变系统结构并重跑。

1. 用 `python -m infrarig.library` 查[模型目录和模板](MODEL_LIBRARY.md)，再查[可复用组件](../../infrarig/components)、[装配契约](../../infrarig/assembly)和[已有实验](../../experiments)。对照目标系统的源码和测量，核实端口、单位、共享资源身份、成本归属和适用范围，记录选用的组件版本与参数来源。
2. 从能回答问题的最简组合开始，优先尝试调参、重连或替换策略。若多个解释都能匹配总量，找出能区分它们的观测或最小补测，优先展开会影响方案排序或违反机制约束的局部。
3. 替换前后使用相同输入，检查子图边界上的输出、资源占用与释放。展开的子项接管相应成本，避免与父模型重复计费；保留粗模型，以便量化增加细节带来的收益与开销。
4. 缺少行为时，先通过 `Workspace(extra=...)` 或在对应实验中完成最小扩展与验证，按[新增系统约定](DEVELOPMENT.md#新增一个系统)在两个系统或独立反例中确认共性后再沉淀进运行库。实验数据、目标机器常量和框架专属分支留在实验目录。

<a id="优先参考业界标杆仿真器实现"></a>
## 优先参考业界标杆仿真器实现

遇到现有标准积木无法覆盖的新建模难题或系统级偏差时，**禁止闭门造车式硬凑经验常数**。先对照下表与[外部仿真器源码调研](../research/zh/SIMULATOR_SURVEY.md)检索业界标杆仿真器的上游实现，从中抽离**轻量、可独立证伪的结构不变量**（并在对应实现 docstring 的 `Reference(s)` 中注明上游出处与简化边界）：

| 建模域 | 优先参考的标杆实现与核心源码机制 | InfraRig 已吸收示例 | 严禁照搬的边界 |
|---|---|---|---|
| **单卡算子与微架构（v0.2A）** | **GPGPU-Sim / Accel-Sim**：`shader.cc`（Sub-core 轮转 `i % P` 与 `barrier_set_t` CTA 屏障域隔离）、`scoreboard.cc`（寄存器碰撞与静态 MLP）、`abstract_hardware_model.cc`（`ldst_unit` Wavefront 保底计数与 32 B Sector 合并）、`gpu-cache.cc`（`mshr_table` 在途上限） | `infrarig/library/subcore.py`（`subcore_analytical`、`parse_sass_loop`） | 逐周期指令执行、依赖目标机先跑的 NVBit 动态 `.tracez` 回放、将第三方浮点黑盒算子求解器（如早期可选对照 `TileSight`）直接耦合进主路径 |
| **主机提交、异步背压与同步（Execution 层）** | **gem5**：`src/dev/hsa/hsa_packet_processor.cc`（有限深度 `AQLRingBuffer` 与 `BLOCKED_BBIT` 显式同步栅栏）、`src/gpu-compute/dispatcher.cc`（派发前失效与槽位背压）、`src/mem/cache/mshr_queue.cc`（`demandReserve` 需求/预取槽位隔离） | `command_ring_buffer@1`（`infrarig/components/execution/command_queue.py`） | 全系统 OS / 闭源驱动周期级仿真、逐包 DMA 细节 |
| **推理引擎调度与主机开销（Device 层）** | **Vidur**：`vllm_replica_scheduler.py` vs `sarathi_replica_scheduler.py`（Non-Hybrid / Hybrid 组批契约、水位线与 Swap/LIFO 抢占）、`sklearn_execution_time_predictor.py`（5 项拆分 CPU 开销、NCCL 偏斜与分块 Prefill 二次等效聚合） | 四个 batcher 的 `allow_mixed_batch`、物理先验 × 残差校准原则 | 纯黑盒随机森林替代物理先验（无法外推未见实现与未见硬件） |
| **混合卸载与分级前缀树缓存（Operator / Device 层）** | **SGLang**（`RadixCache` / `HiCache` / 混合循环状态 `UnifiedRadixCache`）、**vLLM**（PagedAttention & Swap）、**Strata / Fiddler / FlexGen / llama.cpp**（专家 LRU 卸载与主机锁页内存约束） | `radix_prefix_cache@1`（含页级尾裁剪与分叉懒检查点）、`expert_cache_op@1`、`host_pin_overflow` 锁页审计、`effective_kv_page_size`、`topk_select_budget` | 硬编码特定引擎或硬件的私有经验常数，破坏 `GPU / NPU / TPU` 统一参数契约 |
| **资源共享、非线性拥塞与故障（Core / Cluster 层）** | **SimGrid**：`src/kernel/lmm/maxmin.cpp`（`SHARED` / `FATPIPE` / `NONLINEAR` 动态并发折损回调）、SMPI / LV08 分段时延与带宽折损因子 + 反向 ACK 交叉流量、时间序列资源 `Profile` | `ResourcePolicy`（`infrarig/core/rates.py`）、`fault_profile@1` | 破坏精确有理数确定性求解或引入隐式浮点舍入漂移 |
| **多维集合通信与混合轨迹（Comm 层 / v0.2B）** | **ASTRA-sim v2.0**：`Sys.cc`（多维 RS→AR→AG 分解 + Chunk 流水 + 防死锁半队列切分 + Themis 跨维调度）、`Workload.cc`（Chakra ET 混合 Trace 重放/解析同图共存）、`MemBus` LogGP | `hier_collective@1`（`infrarig/components/comm/hier_collective.py`）、`infrarig/analysis/hybrid_replay.py` | 用静态同步训练 DAG 取代动态请求到达、连续组批与缓存生命周期 |
| **云原生混部治理与在线迁移（Cluster / v0.5）** | **Koordinator / C-Koordinator / ColocationSim / KWOK / Llumnix**：多级 QoS 延迟遥测闭环压制与驱逐（含采样滞后过冲）、CPI/LLC/MBW 干扰乘子折叠进 `NONLINEAR`、真实控制面契约保真、两阶段 KV 在线迁移（Pre-copy + Stop-and-copy） | `qos_controller@1`（`infrarig/components/comm/cluster_control.py`） | 忽略遥测滞后的理想瞬时控制假设 |

落地流程固定为：**源码机制核查 → 在 `experiments/` 零拟合验证因果机制与消融 → 核验跨系统共性与反例（含 Heap/SimPy 双后端等价）→ 沉淀进运行库并同步更新 [SIMULATOR_SURVEY.md](../research/zh/SIMULATOR_SURVEY.md)**。

## 区分实测、假设和预测

- 采集、执行模型、校准与评分分别维护。记录来源摘要、硬件与软件版本、负载与故障条件、单位、窗口及事件关联方法。原始大文件留在来源端，仅提交可独立重放的去敏切片。
- 在拟合前写明校准、诊断和留出范围。变更留出目标值时，预测应保持不变；若依据目标结果调整了结构或参数，应如实标为回溯分析并另留独立条件验证。
- 同时报告端到端误差、关键轨迹偏差与方案排序。端到端总量误差很小并不保证重叠或分项归因正确，保留失败假设与互相抵消的分项偏差，并注明什么测量能改变结论。

<a id="清晰记录数学模型与边界"></a>
## 清晰记录数学模型与边界

所有参与性能、容量、速率、调度、缓存、硬件或架构建模的代码模块与公开构图入口，必须在源码 docstring 中用**英文**（保持全库源码风格一致）显式交代数学依据与建模边界，评审时核对公式与实现代码逐项一致：

1. **模型实现文件写全四要素**（覆盖 [core](../../infrarig/core)、[components](../../infrarig/components)、[analysis/intervals.py](../../infrarig/analysis/intervals.py)、[library/{arch,quant,calibration,hardware}](../../infrarig/library) 及 [experiments](../../experiments) 中的建模原型），结构固定为：
   - **Mathematical Model**：给出与代码逐项一致的精确公式、量纲单位、状态转移或仲裁规则。
   - **Reference(s)**：注明理论论文、硬件白皮书、开源引擎实现或[原理文档](INFERENCE_SIMULATION_PRINCIPLES.md)/[核心契约](CORE_CONTRACT.md)出处。
   - **Applicability**：说明适用架构、负载/参数前提、成立边界及何时需改用更细模型或微基准标定。
   - **Simplifications & Omissions**：明确列出模型主动省略或合并进经验效率系数的物理机制、非线性耦合或框架开销，避免用户误用。
2. **工作区构图包装保持单点真相**：[infrarig/library/blocks](../../infrarig/library/blocks) 下的便捷 Builder 函数提供面向工作区用户的简洁英文 docstring（参数含义、单位与关键摘要），具体公式与完整假设交叉引用底层实现与[模型库文档](MODEL_LIBRARY.md)，避免同套公式双份漂移。
3. **契约一致性**：若参数枚举或边界改变，须同步检查 [catalog/inference](../../infrarig/library/inference.py) 的 `param_specs` 与模型 docstring 一致。

## 按改动范围验证

| 改动 | 应提供的验证 |
|---|---|
| 文档或示例 | 检查链接，运行改动涉及的示例命令 |
| 模型公式或参数规范 | 核对 docstring 四要素与实现代码、`param_specs` 及对应单测精确一致 |
| 组件或装配 | 同层单测和跨组件场景，覆盖正常路径与拒绝、争用或失效边界 |
| 内核或后端 | 对照[最小反例](../../tests/integration/test_minimal_counterexamples.py)，比较堆与 SimPy、开关详细轨迹时的语义结果 |
| 实验 | 从仓库切片重跑，比较基线和修改后的预测，核对留出隔离及证据来源 |
| 包结构或公共接口 | 构建 wheel，检查清单，在源码目录外验证安装、导入和 CLI |

代码改动先跑受影响测试，再按[验证命令](DEVELOPMENT.md#验证)执行全量回归和静态检查。报告实际执行的命令、结果与未覆盖范围，明确区分跳过、失败和通过。

## Git 与交接

开始前检查 `git status --short --branch` 和相关差异。多人或多个 Agent 并行时，明确各自改动的文件。提交前逐路径暂存，检查 `git diff --cached` 与 `git diff --cached --check`，将纯重构、行为变化和实验结论拆成便于单独复核的提交。

交接时说明改动内容、依据、重跑入口以及尚未验证的条件。整体规划与能力边界见[路线图](ROADMAP.md)。
