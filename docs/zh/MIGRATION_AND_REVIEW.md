<div align="center">

中文 | [English](../en/MIGRATION_AND_REVIEW.md)

</div>

# InfraRig v0.3B 确定性研究工具箱与人机审阅架构（Agent 自主建模底座）

**状态：已实现并完成离线受控基准与 RTX 5090 D 活体前瞻揭晓（`5/6` 出口闸门通过，Gate 2 诚实记录 `all_falsified` 边界）。** 本规格建立在 [v0.3A 原生约束 DSE](CONSTRAINED_DSE.md) 与 `v0.2B` 混合轨迹回放（[hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py)）之上，面向外部 Coding Agent 与系统工程师提供纯标准库、可复现的建模迁移审计、结构化模型差异检查、竞争假设区分探针规划与多方案决策报告能力。

[研究原则](INFERENCE_SIMULATION_PRINCIPLES.md) · [v0.1 核心契约](CORE_CONTRACT.md) · [v0.3A DSE 契约](CONSTRAINED_DSE.md) · [路线图](ROADMAP.md) · [工程组织](DEVELOPMENT.md)

---

## 1. 意图、核心场景与设计边界

### 1.1 为什么这样设计 `v0.3B`

`v0.3A` 解决了**同一参数化拓扑下**的标量参数网格搜索、Pareto 筛选与连续反转边界定位；但在真实的推理系统建模与调优中，外部 Coding Agent 与工程师最常面对两类超出标量网格的任务：

1. **跨模型迁移预估（`LLM A → LLM B`）**：线上服务已在已知硬件上运行 `LLM A`（拥有硬件规格、服务目标、历史模型、`CalibrationStore` 标定或观测切片），未来计划切换至结构、量化或规模不同的 `LLM B`。团队需要在切换前评估 `LLM B` 是否满足 TTFT / TPOT / Goodput / 显存安全约束，明确哪些来自 `LLM A` 的算子标定或经验可以安全复用、哪些属于外推或**负迁移风险**，并指出在有限实测预算下最值得优先补测的最小探针。
2. **多优化方案结构对比报告**：针对同一 LLM 存在多套**结构各异**的推理优化方案（例如自回归基线 vs 投机解码 vs 分块预填充/前缀缓存调优 vs 准入与混部 QoS 保护），各方案不仅参数不同，而且子图拓扑、算子路径或资源绑定不同，且各自偏重不同指标（TTFT、TPOT、尾延迟 P95、Goodput、显存裕度）。工程师需要一份自包含、可审阅、可复现的仿真决策报告，一眼看清结构差异、多指标权衡、竞争假设分歧、反转条件与未验证前提。

### 1.2 目标、非目标与反目标

**目标（Goals）**：
- 提供**去框架化、纯 Python 标准库、零 LLM 运行时依赖**的双层确定性研究工具箱（`infrarig/analysis/research.py` + `infrarig/library/research.py`）与机器可读 CLI（`python -m infrarig.research`），供外部 Coding Agent（直接阅读仓库源码与开发文档）与工程师协同调用。
- 一等公民支持 Schema v1 `Model` 结构 Diff（含共享资源误复制等高危缺陷体检）、`LLM A → LLM B` 迁移覆盖与负迁移审计、基于信息价值（VoI）的竞争假设与区分探针排序，以及异构结构方案的统一 `schema: 1` 决策报告与 L1 Markdown/SVG 导出。
- 顺带补齐 `v0.3A` 遗留项：`extract_bottleneck()` 完整支持 `summarize_by_scope` 输出的多阶段字典格式 `by_scope[*]["busy_ns"]` / `sum_ns`（如 `v3_burst.json`）。
- 通过完整单元测试、双旗舰端到端示例、离线归档对照基准与 RTX 5090 D 活体前瞻闭环验证。

**非目标（Non-Goals）**：
- **不内置 LLM 调用循环或 Agent 编排器**：InfraRig 不引入任何模型 API SDK 或提示词状态机；“阅读真实引擎源码/启动命令并组装 InfraRig `Workspace`”由外部 Coding Agent 自主完成。
- **不内置框架特定解析器**：不绑定 SGLang / vLLM / TensorRT-LLM 的启动参数或日志格式，内核只接收通用标准输入（HF `config.json`、`DeviceSpec`、`CalibrationStore` CSV、`v0.2B` 轨迹 JSON、Schema v1 `Model`）。
- **不另写独立的 `AGENT_WORKFLOW.md` 或 `--guide` 静态操作手册**：源码、强类型 dataclass、英文四段式数学 docstring、开发文档与 CLI `--help` 本身就是唯一权威来源，避免文档与源码漂移并保持外部 Agent 建模自由度。
- **不开发 L2/L3 Web 前端**，继续使用零前端依赖的 L1 JSON / Markdown / SVG 导出。
- **不修改核心冻结件**：零改动 `infrarig/core/`、52 个标准积木、`infrarig/analysis/first_trial.py`（SHA-256 `9c2a4f4e...`）、`experiments/qwen/host_backpressure.py`（SHA-256 `bd93b891...`）及全部已冻结协议/结果 JSON。

**反目标（Anti-Goals，即使代码能跑也视作失败）**：
- 静默负迁移：把 `LLM A` 在旧精度/旧内核上的标定或主机开销直接套用到不兼容的 `LLM B` 算子而不给出高危警告。
- 隐蔽的结构比较失效：对比两套优化方案时，因输入到达序列不同（`inputs` 不一致）或共享物理资源被误拆为独立副本而给出虚假胜出结论，却未被体检拦截。
- 伪造实机证据：将纯解析外推、离线回放或单模型优化对比包装成“已实机验证的新模型跨架构精度”。

---

## 2. 备选架构与选型决策

设计讨论中比较了三条工程路线，最终选定**路线 1**：

| 路线 | 做法 | 核心取舍 | 结论 |
|---|---|---|---|
| **路线 1 · 双层对称工具箱 + 统一研究案例与 CLI** | 镜像 `v0.3A` 分层：`analysis/research.py`（纯 Diff/假设/探针/报告内核）+ `library/research.py`（迁移审计 + 异构多方案编排）+ `python -m infrarig.research` CLI | 灵活构图保留给 Python `Workspace` 与外部 Agent，同时把结构检查、负迁移警示、探针排序与 `sha256` 溯源报告固化为稳定契约；需维护一层轻量 `Study` 与报告 Schema | **采用** |
| 路线 2 · 极简无状态原语集 | 只加 3–4 个松散函数，不建统一 `ResearchStudy`、报告 Schema 或 CLI | 代码量最小，但每次研究依赖外部 Agent 临场拼接脚本与手写报告，口径与证据纪律不可控 | 放弃 |
| 路线 3 · 全声明式 JSON-DSL 流水线 | 用 JSON Patch 描述拓扑改动并替代 Python `Workspace` | 固定模板批处理方便，但面对新融合算子、定制调度/缓存路径表达力迅速受限，违背 InfraRig 以 Python `Workspace` 为一等构图语言的原则 | 放弃 |

### 2.1 硬性架构不变量

- **包依赖方向**（受 [test_boundaries.py](../../tests/test_boundaries.py) 强检）：`infrarig/analysis/research.py` **禁止**导入 `infrarig.library`；`infrarig/research/__main__.py`（CLI 层）可同时协调 `analysis` 与 `library`。
- **零外部重依赖与确定性**：默认仅依赖 Python 标准库（`SimPy` 仅在显式校验时惰性导入）；所有报告经 `json.dumps(..., sort_keys=True, allow_nan=False)` 严格序列化，关键数值比较保留精确 `int` / `Fraction` 语义。
- **证据诚实性**：沿用 `v0.3A` 三值约束逻辑（`None` 永不静默视作可行）与诚实弃权规则；迁移审计必须区分 `exact_calibrated`、`same_family_extrapolated`、`quant_or_backend_changed`、`unseen_operator_family` 四级证据。
- **数学文档规范**：所有新增建模/分析函数与类须在英文 docstring 中完整写明 `Mathematical Model`、`Reference(s)`、`Applicability`、`Simplifications & Omissions`。

---

## 3. 层 1 契约 · 纯结构差异、假设探针与报告内核（`infrarig/analysis/research.py`）

```mermaid
flowchart TD
    M1["Schema v1 Model (Baseline & Variants)"] --> D["model_diff(): 结构差异 + 6 类风险体检"]
    H["HypothesisSpec + 观测锚点 / v0.2B 分歧"] --> E["evaluate_hypotheses(): 证伪与残差归因"]
    E --> P["plan_discriminating_probes(): VoI 区分探针排序"]
    V["v0.3A DSE 指标与 Pareto/Shortlist"] --> R["build_research_report(): schema=1 审阅报告"]
    D --> R
    P --> R
    A["Layer 2 迁移审计摘要 (可选)"] --> R
    R --> MD["export_research_markdown()"]
    R --> SVG["export_research_svg(mode=pareto|tradeoff)"]
```

### 3.1 `model_diff(base, target, *, base_label="baseline", target_label="candidate") -> dict[str, Any]`

接收两个 Schema v1 文档（`Model` 实例或已解析 `Mapping`，只访问其纯字典结构与 `sha256`，不依赖 `infrarig.library`），执行确定性结构对比：

- **规范化比对域**：
  1. `resources`：新增、移除及属性变更（`kind`、`unit`、`capacity`、`sharing`、`concurrency_curve`）；
  2. `components`：新增、移除及字段变更（`type`、`scope`、`params`、`bind`、`controls`、`sources`）；
  3. `links`：按规范化元组 `(src, src_port, dst, dst_port, delay)` 做多重集差集（处理顺序无关且保留重复边）；
  4. `inputs`：按规范化到达事件序列比对（判断工作负载是否严格一致）；
  5. `costs` 与 `snapshots`：纳入顶层差集比对，确保观测/代价项变动不会漏检；`identical` 严格定义为 `base_sha256 == target_sha256`；
  6. `metadata.hierarchy` 与 `metadata.analysis`：按 `@subsystem` 层级汇总变更计数（`subsystem_summary`：每个子系统新增/删除/修改了哪些组件与资源，便于审阅局部细化 `refine` / `expand`）。
- **6 类确定性结构风险体检（`risk_flags`）**：

| `code` | `severity` | 触发条件（精确判定规则） | 工程含义 |
|---|---|---|---|
| `duplicated_shared_resource` | `high` | `base` 中存在资源 $r$ 被组件集合 $C_r$（$|C_r| \ge 2$）共同绑定；在 `target` 中 $C_r$ 中至少两个仍存在的组件改为绑定不同资源 $r_1 \neq r_2$，且新增资源与 $r$ 具有相同 `(kind, unit, capacity)` | 典型的“复制共享资源导致高估吞吐/掩盖争用”建模错误 |
| `input_workload_changed` | `high` | `base` 与 `target` 的规范化 `inputs` 序列不相等 | 方案对比未在同一请求到达序列下进行（A/B 失效告警；在迁移场景若有意更换负载可由调用方显式知悉） |
| `dropped_control_edge` | `medium` | 同一组件在 `base` 与 `target` 均存在，但其 `controls` 集合严格缩小 | 可能丢失背压/限流/QoS 控制回路 |
| `changed_resource_policy` | `medium` | 同名资源在 `target` 中修改了 `capacity`、`sharing` 或 `concurrency_curve` | 物理资源假设变更，需在审阅中确认是有意硬件/策略改动 |
| `boundary_port_mismatch` | `medium` | 某 `@subsystem` 在 `base` 与 `target` 的 `metadata.hierarchy` 中均存在且其内部组件发生变化，同时该子系统的逻辑对外边界（`metadata.hierarchy[sub]["exposed"]` 键集合，或跨子系统边界的外部对端连接集合 `(external_peer, peer_port, direction)`）发生增删（忽略子系统内部重命名） | 局部细化可能改变了对外可见契约 |
| `unlinked_component` | `low` | `target` 中新增的组件既无入边/出边，也未出现在 `inputs` 目标中 | 悬空组件，可能漏接端口 |

返回字典包含：`schema: 1`、`base_label`、`target_label`、`base_sha256`、`target_sha256`、`identical`、`resources`、`components`、`links`、`inputs_changed`、`costs`、`snapshots`、`subsystem_summary`、`risk_flags`、`summary_counts`。

### 3.2 竞争假设检验与区分探针规划

核心不可变数据结构：

```python
@dataclass(frozen=True)
class HypothesisSpec:
    hypothesis_id: str
    description: str
    prior_weight: float = 1.0
    assumptions: tuple[str, ...] = ()
    predicted_decision: str | None = None  # 例如最优方案 ID 或 "slo_pass" / "slo_fail"

@dataclass(frozen=True)
class ObservationAnchor:
    anchor_id: str
    metric: str
    observed_value: float
    rel_tol: float = 0.10
    abs_tol: float = 0.0
    unit: str = ""

@dataclass(frozen=True)
class ProbeCandidate:
    probe_id: str
    description: str
    cost: float = 1.0                      # 相对实测成本（如 GPU 分钟数或试次数，> 0）
    metrics: tuple[str, ...] = ("primary",)
    params: dict[str, Any] = field(default_factory=dict)
```

#### (1) `evaluate_hypotheses(hypotheses, anchor_predictions, observations, *, divergence_reports=None) -> dict[str, Any]`

对每个假设 $h \in \mathcal{H}$ 与每个观测锚点 $a \in \mathcal{O}$（`anchor_predictions[h][a]` 为有限预测值）：
- 定义允许误差带 $\epsilon_a = \max(\text{abs\_tol}_a,\ \text{rel\_tol}_a \cdot |y_{\text{obs}}(a)|)$；
- 计算残差 $r(h, a) = |\hat{y}(h, a) - y_{\text{obs}}(a)|$ 与归一化误差 $\tilde{r}(h, a) = r(h, a) / \max(|y_{\text{obs}}(a)|, \varepsilon)$；
- 状态判定：若存在任一锚点满足 $r(h, a) > \epsilon_a$ 则标为 **`falsified`**（记录违背锚点列表）；若所有锚点均满足且至少覆盖 1 个锚点则标为 **`consistent`**；无观测锚点时标为 **`untested`**；
- 支持可选挂载 `v0.2B` `locate_earliest_divergence()` 结果，保留 `structural_delta_ns` / `step_service_delta_ns` / `exposed_wait_delta_ns` 归因字段；
- 归一化存活假设集合 $\mathcal{H}_{\text{live}} = \{h \in \mathcal{H} : \text{status}(h) \neq \text{falsified}\}$ 的权重（若全部证伪，显式报告 `all_falsified: true`，绝不静默选出“最不差”的假设冒充一致解）。

#### (2) `plan_discriminating_probes(hypotheses, probe_predictions, probes, *, evaluation=None, decision_regret_span=None, decision_weight=1.0, noise_floor=0.03) -> dict[str, Any]`

与 `evaluate_hypotheses` 保持统一嵌套键序：**`probe_predictions` 严格采用 `probe_predictions[hypothesis_id][probe_id][metric]`**（假设优先）。在存活假设集合 $\mathcal{H}_{\text{live}}$（当 `evaluation` 传入时自动排除已证伪假设；若 $|\mathcal{H}_{\text{live}}| \le 1$ 则返回空排序并说明 `already_resolved`）与候选探针 $p \in \mathcal{P}$ 上：

1. **跨假设归一化分歧度（Separation）**：对探针 $p$ 的每个指标 $m$，取所有存活假设预测值集合 $\{\hat{y}_m(h, p)\}_{h \in \mathcal{H}_{\text{live}}}$，记尺度 $S_m(p) = \max(\frac{1}{|\mathcal{H}_{\text{live}}|}\sum_h |\hat{y}_m(h, p)|, \varepsilon)$，定义：
   $$\Delta_m(h_1, h_2, p) = \frac{|\hat{y}_m(h_1, p) - \hat{y}_m(h_2, p)|}{S_m(p)}, \qquad \Delta(p) = \max_{m}\ \max_{h_1, h_2 \in \mathcal{H}_{\text{live}}} \Delta_m(h_1, h_2, p).$$
2. **加权方差 / 成对分辨数**：统计该探针上分歧超过 `noise_floor` 的存活假设对数 `resolved_pairs` 及覆盖率 `pair_resolution_ratio`。
3. **决策翻转敏感度（Decision Flip）**：若存活假设中存在不同的 `predicted_decision`（且至少两个决策均非 `None`），则令 $\mathbb{I}_{\text{flip}} = 1$，并使用决策遗憾跨度 $R_{\text{span}} \ge 0$（由调用方或 `dse` 传入，默认 `0.0`）；若所有存活假设做出相同决策（或未提供决策标签），则 $\mathbb{I}_{\text{flip}} = 0$。
4. **单位成本信息价值得分（VoI Priority Score）**：
   $$\text{Score}(p) = \frac{\Delta(p) \cdot \left(1 + \alpha \cdot \mathbb{I}_{\text{flip}}(p) \cdot (1 + R_{\text{span}})\right)}{\max(C(p), \varepsilon)}, \quad \alpha = \text{decision\_weight}.$$
   其中 $\mathbb{I}_{\text{flip}}(p) = 1$ 当且仅当探针 $p$ 能分辨至少一对**决策不同**的存活假设（$\Delta(h_1, h_2, p) > \text{noise\_floor}$ 且 $d(h_1) \neq d(h_2)$）。
5. **诚实诊断输出**：
   - 按 `(-score, -decision_flip_pairs, -separation, cost, probe_id)` 确定性排序输出 `ranked_probes`；
   - 显式列出 `indistinguishable_pairs`（在全部候选探针上 $\max_p \Delta(h_1, h_2, p) \le \text{noise\_floor}$ 的假设对），提示工程师当前探针集无法区分它们；
   - 若所有存活假设决策一致，显式标记 `decision_already_invariant: true`（提示继续做纯精度补测的决策边际价值低）。

### 3.3 `build_research_report(...)` 与 L1 审阅导出

`build_research_report(...)` 汇总异构多方案评估、`model_diff`、可选迁移审计、竞争假设/探针规划、`v0.3A` DSE 结论（Pareto、一致排除、`K=1` 共识、Minimax-Regret 短名单、反转边界、瓶颈转移）及自动化 `review_checklist`：

| `review_checklist` 自动体检项 | 通过条件 |
|---|---|
| `workload_parity` | 所有对比变体相对基线均未触发 `input_workload_changed`（迁移场景若显式允许不同负载则标为 `waived_by_study_kind`） |
| `resource_integrity` | 所有变体的 `model_diff.risk_flags` 中 `duplicated_shared_resource` 为 0 |
| `feasibility_resolved` | `pareto_by_scenario` 中无威胁前沿的 `unknown` 候选（否则提示需先补测约束） |
| `migration_negative_transfer` | 若含迁移审计，所有 `high` 级负迁移风险（每条含唯一 `risk_id`）均有对应目标补测任务，或在 `acknowledged_risks: Mapping[str, str]` 中附有非空人工确认说明（已确认与未确认项均在报告中透明展示） |
| `hypothesis_convergence` | 无未解决且会翻转决策的存活竞争假设（否则指向 `probe_plan.ranked_probes[0]`） |
| `simpy_parity` | 若启用双后端抽检则状态为 `"passed"`（未抽检或缺失 SimPy 时诚实标注 `"not_run"` / `"skipped_missing_simpy"`） |

L1 导出：
- `export_research_markdown(report) -> str`：输出面向工程师的 7 段自包含 Markdown 审阅报告（摘要与审阅闸门表 → 多指标权衡与短名单 → 相对基线的结构 Diff 与风险体检 → 迁移覆盖与负迁移审计 → 竞争假设与最小探针计划 → 反转边界与瓶颈转移 → 可复现性 `sha256` 清单与成本账单）。
- `export_research_svg(report, *, x_objective=None, y_objective=None, mode="pareto") -> str`：
  - `mode="pareto"` / `"boundary1d"` / `"phase2d"`：直接复用 [infrarig/analysis/dse.py](../../infrarig/analysis/dse.py) 的 `export_dse_svg()`；
  - `mode="tradeoff"`：生成纯 SVG 多方案多指标归一化对比条形图（每个方案展示全部已配置指标的相对基线变化百分比与可行性状态徽标，专为场景二“各方案偏向不同指标”的直观对比设计）。

---

## 4. 层 2 契约 · 迁移审计、异构研究编排与 `extract_bottleneck` 修复

### 4.1 修复 `infrarig/library/dse.py:extract_bottleneck()` 多阶段字典聚合

`infrarig/analysis/intervals.py:summarize_by_scope()` 返回的 `by_scope[scope]` 中，`busy_ns` 和 `sum_ns` 是按阶段分键的字典（如 `{"gemm": 1200, "gqa_attention": 800, "launch": 150}`），而非单标量。修订聚合规则（同时 100% 兼容旧标量格式）：

- 若 `stats["sum_ns"]` 为 `Mapping`：$\text{scope\_sum} = \sum_{s} \text{sum\_ns}[s]$；否则沿用 `_to_number_or_zero`。
- 若 `stats["busy_ns"]` 为 `Mapping`：记 $M = \max_{s} \text{busy\_ns}[s]$、$S = \sum_{s} \text{busy\_ns}[s]$、$O = \text{overlap\_ns}$（默认 0），则
  $$\text{scope\_busy} = \max\left(M,\ S - O\right), \qquad \text{dominant\_stage} = \arg\max_{s} \text{busy\_ns}[s]$$
  （在无重叠顺序阶段下精确等于 $S$，在双组重叠下精确扣除 `overlap_ns` 且不低于单阶段最大值 $M$）。
- 同理对 `report["global"]["busy_ns"]` / `sum_ns` 应用相同映射聚合。
- 在返回字典中保留全部既有字段，并新增 `dominant_stage: str | None` 与 `stage_busy_ns: dict[str, float]`。

### 4.2 跨模型迁移审计（`infrarig/library/research.py`）

核心数据结构与入口：

```python
@dataclass(frozen=True)
class ModelProfile:
    name: str
    arch: ModelArch
    device: DeviceSpec
    quant: QuantPolicy = field(default_factory=QuantPolicy)
    parallel: ParallelSpec = field(default_factory=ParallelSpec)
    efficiency: EfficiencySpec = field(default_factory=EfficiencySpec)
    kv_total_tokens: int = 0
    recurrent_state_slots: int = 0
    recurrent_state_multiplier: int | str | Fraction = 1
    extra_weight_bytes: int = 0
    graph_and_runtime_bytes: int = 0
    activation_scratch_bytes: int = 0
    usable_memory_fraction_bps: int = 10_000
    high_watermark_bps: int = 9_500
    routing_skew_bps: int = 0
    attn_tile_union_factor: int | str | Fraction = 1

    @classmethod
    def from_hf_config(
        cls,
        name: str,
        config: Mapping[str, Any],
        device: DeviceSpec,
        *,
        quant: QuantPolicy | None = None,
        **kwargs: Any,
    ) -> "ModelProfile": ...
```

`ModelProfile.from_hf_config` 当 `quant is None` 时自动调用 `QuantPolicy.from_hf_config(config)`（避免量化权重被静默视作 BF16）。

`audit_model_migration(source, target, *, calibration=None, hardware_id=None, backend=None, ref_prefill_tokens=2048, ref_decode_tokens=8, ref_kv_len=4096, token_grid=None, decode_token_grid=None, kv_len_grid=None, source_model=None, target_model=None) -> dict[str, Any]`

参数边界：若传入 `calibration` 且 `hardware_id is None`，与 `derive_layer_params()` 保持一致直接抛出 `ValueError`；若 `calibration is None` 且 `hardware_id is None`，则为 `build_bench_plan()` 合成合法路径标识 `f"{target.device.arch_family}_target"`（默认 `backend="default"`）。

执行五项确定性审计：

1. **架构与显存容量对比**：分别调用 `derive_layer_params()` 与 `estimate_memory_budget()`，对比 `total_weight_bytes`、`active_weight_bytes_t1`、`kv_bytes_per_token`、`linear_state_bytes_per_seq`、`total_required_bytes`、`headroom_bytes`、`utilization_bps` 与 `exceeds_capacity`，判定显存态势迁移（如 `safe -> safe`、`safe -> high_watermark`、`safe -> overflow`）。
2. **四级算子迁移覆盖矩阵（`operator_coverage`）**：调用 `derive_operator_specs()` 取得源与目标全部算子角色及其规范化签名。定义**结构算子族键** `family_key`：`gqa_attention` 按 `include_pv` 拆为 `("gqa_attention", "indexer")`（`include_pv=False`）与 `("gqa_attention", "full")`（`include_pv=True`），其余算子为 `(op_kind, "default")`。目标每个角色按以下优先级精确归类：
   - **`exact_calibrated`**：`CalibrationStore` 中存在至少 1 条完全匹配 `(hardware_id, backend, op_kind, target_sig)` 的实测锚点（并调用 `evaluate_calibration_diagnostics()` 检查 `faster_than_roofline`，同时单独报告 `ref_points_in_envelope: bool` 以标明参考工作点是否落在已测包络内，超出包络则附 `medium` 外推提示）；
   - **`same_family_extrapolated`**：`source` 中存在相同 `family_key` 的算子（优先比对同名 `role`，否则比对源中同 `family_key` 算子集合），且精度位宽与 `compute_key`（注意力含 `qk_compute_key`/`pv_compute_key`）完全一致，仅几何尺寸变化——不可直接查表复用，须走解析 Roofline 外推或补测；
   - **`quant_or_backend_changed`**：`source` 中存在相同 `family_key` 的算子，但量化位宽或 `compute_key` 改变（如 `BF16 → NVFP4`、`Exact-V → FP4-PV`），内核路径变化，不可沿用源模型实测效率系数；
   - **`unseen_operator_family`**：`source` 中完全不存在该 `family_key`（如 Dense→MoE 引入 `grouped_moe`、全注意力→混合架构引入 `linear_attn` 或新增稀疏索引 `attn_indexer`），纯解析先验，零实测迁移基础。
3. **负迁移风险台账（`negative_transfer_risks`）**：每条风险带有确定性唯一标识 `risk_id`（如 `"quant_changed:moe_ffn"`、`"unseen_family:attn_indexer"`、`"memory_overflow:target"`、`"device_or_parallel_changed"`、`"faster_than_roofline:full_proj"`），按 `high` / `medium` / `info` 分级汇总：
   - 量化/计算键切换导致的内核效率失效（`high`）；
   - 新增未见结构算子族（`high`）；
   - 目标显存进入高水位或溢出区间，意味着源模型“无溢页/稳定 WDDM”假设失效（`high`）；
   - 设备型号或 `ParallelSpec(tp, ep)` 变化导致源模型主机/通信重叠先验失效（`medium`）；
   - `CalibrationStore` 存在 `faster_than_roofline` 异常锚点或参考点超出已测包络（`medium`）。
4. **按解析占比排序的最小补测计划（`prioritized_bench_plan`）**：调用 [build_bench_plan()](../../infrarig/library/calibration.py) 生成目标缺失微基准任务，同时使用 `_single_layer_roofline_ns()` × `layers` 计算目标各算子角色在预填充与解码参考点下的单步理论 Roofline 占比 `max_roofline_share`（其中 `token_mode == "active_seqs"` 的 `lm_head` 在预填充参考点严格按 `tokens=1` 计算，避免按 `ref_prefill_tokens` 虚增 2048×），将缺失算子角色按 `max_roofline_share` 降序排列，明确告诉工程师“优先补测哪 1–3 个算子就能消除最大预测不确定性”。
5. **可选结构 Diff**：若同时传入 `source_model` 与 `target_model`，自动调用 `model_diff()` 挂载 `model_diff` 字段。

### 4.3 异构多方案研究运行器（`run_research_study`）

```python
@dataclass(frozen=True)
class VariantSpec:
    variant_id: str
    label: str
    build_model: Callable[[dict[str, Any]], Model | Workspace]
    evidence: str = "workspace_des"
    assumptions: tuple[str, ...] = ()
    metric_focus: tuple[str, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)

def run_research_study(
    variants: Sequence[VariantSpec],
    extract_metrics: Callable[
        [dict[str, Any], dict[str, Any], dict[str, Any]],
        tuple[dict[str, int | float | Fraction], dict[str, Any]],
    ],
    *,
    baseline_id: str,
    scenarios: Mapping[str, Mapping[str, Any]],
    objectives: Sequence[ObjectiveSpec],
    constraints: Sequence[ConstraintSpec] = (),
    budget_k: int = 1,
    tie_fraction: float = 0.03,
    study_kind: Literal["migration", "optimization_comparison", "hybrid_diagnosis"] = "optimization_comparison",
    diff_scenario_id: str | None = None,
    migration_audit: Mapping[str, Any] | None = None,
    acknowledged_risks: Mapping[str, str] = (),
    hypotheses: Sequence[HypothesisSpec] = (),
    anchor_predictions: Mapping[str, Mapping[str, float]] | None = None,
    observations: Sequence[ObservationAnchor] = (),
    probes: Sequence[ProbeCandidate] = (),
    probe_predictions: Mapping[str, Mapping[str, Mapping[str, float]]] | None = None,
    decision_regret_span: float | None = None,
    reversal_boundaries: Sequence[Mapping[str, Any]] = (),
    verify_simpy_sample: int = 0,
    scheduler=HeapScheduler,
    replay_fn: Callable[[Model], dict[str, Any]] | None = None,
) -> dict[str, Any]:
```

核心编排语义：
1. **与 `v0.3A` 一致的回调契约**：`extract_metrics(artifacts, params, scenario)` 签名与 `run_workspace_dse` 完全兼容（其中传入的 `params` 为 `{"variant_id": variant.variant_id, **variant.params}`），且完整保留精确 `int` / `Fraction` 值进入层 1 约束与 Pareto 比较。
2. **异构结构支持**：每个 `VariantSpec` 拥有独立的 `build_model(scenario) -> Model | Workspace`，允许在同一次研究中对比拓扑完全不同的方案（例如有/无 Draft 子系统的投机解码、不同缓存层级、不同调度/QoS 控制器或 `Workspace(extra=...)`）。
3. **`model_sha256` 缓存去重**：沿用 `v0.3A` 语义，编译为 Schema v1 `Model` 后按 `model.sha256` 复用 `replay_with_artifacts`（或可选 `v0.2B` `replay_fn`）结果。
4. **自动基线结构 Diff**：在 `diff_scenario_id`（默认第一个情景）下对每个非基线变体自动执行 `model_diff(baseline_model, variant_model)`，汇总风险体检与 `@subsystem` 变化。
5. **复用 `v0.3A` 决策内核与 VoI 自动衔接**：构造 `EvaluationRecord` 交由 `pareto_frontier`、`select_shortlist` 与 `detect_bottleneck_shifts` 计算多指标权衡、一致排除、Minimax-Regret 短名单与相对基线的瓶颈转移。当调用 `plan_discriminating_probes` 且 `decision_regret_span is None` 时，若存活假设的 `predicted_decision` 指向本研究内 $\ge 2$ 个已评估变体，则自动计算它们在跨情景主目标上的最大成对相对遗憾作为 $R_{\text{span}}$（遇到不可行决策时截断为 `1.0`；否则回退到有限的 `shortlist["worst_case_regret"]` 或 `0.0`）。
6. **双后端一致性抽检**：`verify_simpy_sample > 0` 时对基线与短名单模型执行 `SimPyScheduler` 逐项比对（未安装 SimPy 时标为 `"skipped_missing_simpy"`）。

### 4.4 编排入口返回 Schema 速查（避免混淆字段）

外部 Coding Agent 与脚本最常同时调用三套高层编排入口，其顶层返回字段分工如下：

| 入口函数 | 典型用途 | 关键返回字段 | 注意事项 |
|---|---|---|---|
| `run_workspace_dse()`（`infrarig.library.dse`） | 同拓扑参数网格 / LHS 探索 | `evaluations`（按 `scenario_id` 的评估记录字典）、`pareto_by_scenario`、`shortlist`、`bottleneck_shifts`、`cost_accounting` | 适合标量参数化单拓扑扫描；`shortlist` 字段结构与 `select_shortlist()` 相同 |
| `run_research_study()`（`infrarig.library.research`） | 异构多拓扑方案对比 + Diff + VoI 探针 + 审阅报告 | `schema`、`study_digest`、`pareto_by_scenario`（含各情景 `front`/`epsilon_band`/`dominated`/`unresolved`/`infeasible` 完整记录）、`shortlist`、`model_diffs`、`probe_plan`、`review_checklist`、`simpy_parity` | 无顶层 `evaluations` 键，单方案明细从 `pareto_by_scenario[sid]` 分类列表中读取 |
| `run_uncertainty_sensitivity()`（`infrarig.library.research`） | 无先验全物理域不确定性敏感性扫描 | `sensitivity_report`（含 `variant_envelopes[vid]["objectives"][obj]`、`dse_summary`、`factor_sweeps`、`regime_hypotheses`）、`study_report`、`scenarios`、`scenario_meta`、`study_digest` | 若直接调用层 1 `summarize_uncertainty_sensitivity(records_by_scenario, scenario_meta, objectives)`，`scenario_meta` **必须是按 `scenario_id` 索引的字典**（格式同 `build_no_prior_scenarios()` 第二个返回值），而非列表 |

> **Host-RAM 锁页审计与跨 `K` 投机扫描补充**：`ModelProfile` 与 `estimate_memory_budget()` 支持可选 `usable_capacity_bytes`（精确覆盖可用显存字节，避免 `bps` 截断）以及 `host_memory_bytes`、`host_pin_fraction_bps`、`offload_weight_bytes` 与 `resident_cache_bytes`（混合卸载下区分常驻 GPU 缓存与全模型权重）；当卸载权重超出可锁页 Host RAM 时，`audit_model_migration()` 自动发出高危风险 `host_pin_overflow:target`，提醒外部 Agent 将 H2D 带宽敏感性下界扩展至非锁页/mmap 量级（`~0.5 GB/s`）。此外，在同一次敏感性扫描中同时比较不同投机草稿长度 `K`（如 `--spec 2` 与 `--spec 3`）时，可使用 [uncertainty.py](../../infrarig/analysis/uncertainty.py) 的归一化 `spec_accept_level_factor()` 与 `resolve_spec_accept_weights(draft_tokens, level, shape=...)`。

---

## 5. 机器可读 CLI（`python -m infrarig.research`）

新增轻量 CLI 包 `infrarig/research/__main__.py`（仅协调层 1/层 2 与标准库 `argparse`，无任何冗余静态操作手册文本，所有用法以 `--help` 与源码为准）：

| 子命令 | 作用 | 输出 |
|---|---|---|
| `python -m infrarig.research diff <base.json> <target.json> [--format json\|md]` | 对两个 Schema v1 `Model` JSON 执行结构差异与 6 类风险体检 | 规范化 JSON 或 Markdown Diff 摘要 |
| `python -m infrarig.research migrate-audit --source-hf <a.json> --target-hf <b.json> (--device <dev.json> \| --source-device <s.json> --target-device <t.json>) [--source-quant auto\|bf16\|fp16\|fp8\|int8\|nvfp4\|mxfp4\|w4a16_g128\|<json>] [--target-quant ...] [--source-tp N] [--target-tp N] [--source-ep M] [--target-ep M] [--kv-tokens K] [--calibration <path>] [--hardware-id ...] [--backend ...] [--format json\|md]` | 执行 `LLM A → LLM B` 跨模型/跨硬件迁移覆盖、显存裕度、负迁移风险与最小补测计划审计。保持 `infrarig/library/hardware/` 去厂商化（不内置厂商 GPU 预设表），设备描述统一由去厂商化的 JSON 文件提供（`arch_family: gpu\|npu\|tpu` 及算力/带宽/显存字段） | 规范化 JSON 或 Markdown 审计报告 |
| `python -m infrarig.research probe-plan <spec.json> [--format json\|md]` | 从 JSON 输入执行 `evaluate_hypotheses` + `plan_discriminating_probes` | 规范化 JSON 或 Markdown 探针排序 |
| `python -m infrarig.research render-report <study_report.json> [--md <out.md>] [--svg <out.svg> --mode pareto\|tradeoff --x <obj> --y <obj>]` | 将 `schema: 1` 研究报告渲染为独立审阅 Markdown 与纯 SVG 图表 | Markdown / SVG 文件 |

---

## 6. 验证矩阵与验收出口（档位 2：离线闭环 + RTX 5090 D 活体前瞻）

| 验证层次 | 交付与位置 | 验收标准 |
|---|---|---|
| **层 1 单元与反例** | `tests/analysis/test_research.py` | 覆盖 `model_diff` 全部 6 类 `risk_flags`（含共享资源误复制、负载不一致、子系统边界变化）、`evaluate_hypotheses` 证伪/全证伪诚实报告、`plan_discriminating_probes` 决策翻转加权与不可区分假设对检测、`build_research_report` + Markdown/SVG（`pareto` & `tradeoff`）、`allow_nan=False` 与 `test_boundaries.py` 零违规 |
| **层 2 集成与缺陷修复** | `tests/library/test_research.py` | 验证 `extract_bottleneck` 在 `v3_burst.json` 多阶段字典与旧标量格式双兼容；`audit_model_migration` 覆盖四级算子迁移、显存溢出/高水位跃迁、负迁移警示与按占比排序的 `build_bench_plan`；`run_research_study` 异构拓扑、`model_sha256` 去重、`v0.2B` 钩子、`Heap == SimPy` 一致；CLI 四子命令端到端测试；冻结文件哈希不变 |
| **双旗舰独立示例** | `examples/llm_migration_study.py` + `examples/multi_opt_comparison.py` | 场景一（`Qwen4-35B-A3B → 目标异构 LLM` 迁移审计 + SLO 反转边界 + 最小补测计划 + 审阅报告）与场景二（多套结构性优化方案多指标权衡 + 结构 Diff + 竞争假设探针 + 审阅报告）均可纯 CPU 独立运行并产出完整 JSON/Markdown/SVG |
| **离线受控基准** | `experiments/validation/research_v03b_benchmarks.py` | 消费已归档数据集（Qwen4 / Grouped GEMM / Colocation / Strata）：(1) 对比 `plan_discriminating_probes` 与随机/固定探针顺序，量化消除假设分歧所需探针数缩减与决策 Regret；(2) 验证 `Qwen4-35B-A3B ↔ 异构目标 LLM`（`Qwen4` 使用实机 `config.json` 几何，跨架构目标如公开规格 Dense/MoE 或 Nemotron-120B-A12B 规格显式标注 `config_source="public_spec_fixture"`，不冒充实机导出权重）及 `Exact-V ↔ FP4-PV` 负迁移检测准确度；(3) 验证 `model_diff` 缺陷检出率 |
| **RTX 5090 D 活体前瞻验证** | `experiments/qwen/v03b_multi_opt_study.py` + 协议与结果报告 | 利用 `campus-target` 现有权重（`Qwen4-35B-A3B-NVFP4-Abliterated` + `Qwen4-35B-A3B-Dflash2`，零额外下载），在未见混合负载（含长生成与混合预填充）上对比 **4–6 套结构各异的优化配置**（自回归基线 vs DFlash2 投机解码 vs 分块/准入调优 vs 显存裕度保护，各自偏向 TTFT / TPOT / Goodput / 显存安全）。**严格事前冻结**模型、结构 Diff、竞争假设、Top-1 区分探针与短名单预测，再在真机执行**最小区分探针 → 全量随机区组揭晓**：(1) 主/次目标 `K=2` 短名单 Regret **≤ 5%**；(2) Top-1 探针在真机上成功分离存活/证伪假设（实测差值超过测量噪声）并改善探针后预测误差；(3) `review_checklist` 零未解释高危告警、`Heap == SimPy` 全过、跨区组 rel MAD **≤ 10%** |

> **实机跨模型边界诚实声明**：本次 RTX 5090 D 活体前瞻验证聚焦**场景二（WSL2 SGLang 下 `Qwen4-35B-A3B-NVFP4-Abliterated` + `Qwen4-35B-A3B-Dflash2` 的同底座多结构优化方案对比 + 竞争假设最小探针闭环）**；`LLM A → LLM B` 跨模型迁移已通过离线双模型归档基准与端到端示例验收。`campus-target` Windows 侧亦已存放 Strata `Nemotron-3.5-Super-120B-A12B-NVFP4`、`Qwen3.8-27B-NVFP4-MTP` 与 `DeepSeek-R1-Distill-Qwen-32B-Q4_K_M` 权重，下一阶段可直接复用开展真机跨模型迁移揭晓，绝不把离线或单底座结果宣称为真机跨模型实测。

---

## 7. 留给实现阶段决定的细节

以下实现细节无需在架构层锁死，由实现计划与工程师按最佳实践确定：
- 层 1 / 层 2 内部私有辅助函数的模块拆分方式与参数校验报错措辞；
- `export_research_svg(..., mode="tradeoff")` 的画布宽高、配色与文字截断布局；
- CLI 设备 JSON 解析器的可选字段默认值（如 `dispatch_spec` 缺省沿用 `GPU`/`NPU`/`TPU` 默认值）；
- 活体 RTX 5090 D 实验中具体的随机区组数、预热轮次与未见请求长度组合（将在实验冻结协议中正式锁定）。

---

## 8. 离线受控基准与双旗舰示例验证结果

由 [research_v03b_benchmarks.py](../../experiments/validation/research_v03b_benchmarks.py) 只读消费已归档数据集完成离线受控验证（总 CPU 耗时 **`0.046 s`**，严格 `allow_nan=False`）：

| 基准项 | 核心结果 | 对照基线 / 说明 |
|---|---|---|
| **区分探针效率（`probe_benchmark`）** | VoI 均需 **`1.000`** 次探针消除分歧，探针后 1-shot 决策 Regret **`0.0000`** | 精确随机排列均值 `1.500`（**缩减 `33.3%`**，Regret `0.0021`）；固定基线 `2.250`（**缩减 `55.6%`**，Regret `0.0056`） |
| **跨模型与跨量化负迁移检测（`migration_benchmark`）** | 3 组对照高危风险召回 **`6/6 (100.0%)`** | `Qwen4 → Dense-32B-BF16` 与 `Qwen4 → Full-Attn-MoE-120B`（均显式标注 `config_source="public_spec_fixture"`）准确捕获 `safe -> overflow` 与 `attn_indexer` `unseen_operator_family`；`Exact-V → FP4-PV`（`experiments/qwen/data/pv.json`）准确捕获 `quant_or_backend_changed` |
| **结构化 Diff 体检矩阵（`model_diff_benchmark`）** | 6 类注入缺陷召回 **`6/6 (100.0%)`**，合法 `@subsystem` `refine()` 误报 **`0/2 (0.0%)`** | 基于真实 `v3_burst.json` 与 `@subsystem` 工作区对照 |

双旗舰独立示例 [examples/llm_migration_study.py](../../examples/llm_migration_study.py) 与 [examples/multi_opt_comparison.py](../../examples/multi_opt_comparison.py) 均纯 CPU 可运行、`checklist_passed=True` 且通过 `SimPyScheduler` 双后端等价验证。

---

## 9. RTX 5090 D 活体前瞻多结构优化与最小探针揭晓结果（`5/6` 通过，`1/6` 诚实失败）

使用 `campus-target` 现有权重（`Qwen4-35B-A3B-NVFP4-Abliterated` + `Qwen4-35B-A3B-Dflash2`，零额外下载），在未见 4 并发冷前缀长生成负载 `[2048, 4096, 8192, 12288]`（`output_tokens = 128`）上对比 6 套结构各异配置（自回归基线 vs DFlash2 分块/准入/显存水位组合），经事前冻结（[v03b_multi_opt_frozen.json](../../experiments/qwen/v03b_multi_opt_frozen.json)，`SHA-256: 79612eed...`，`SimPy` 全 6 变体通过）后依次执行 Stage 1 最小探针（3 轮）与 Stage 2 随机区组全量揭晓（36 轮 / 144 请求，`0/147` 缓存污染，[V03B_MULTI_OPT_RESULTS.md](../../experiments/qwen/V03B_MULTI_OPT_RESULTS.md)）：

| 出口闸门 | 阈值 | 实测结果 | 判定 |
|---|---|---|---|
| **Gate 1a · 主目标 `makespan_ms` `K=2` Regret** | `<= 5.0%` | **`0.000%`**（命中实测最优 `dflash_mt131k_c8192_cap2 = 1416.84 ms`，缩减 `66.67%`） | **PASS** |
| **Gate 1b · 次目标 `mean_tpot_ms` `K=2` Regret** | `<= 5.0%` | **`0.000%`**（命中实测最优 `dflash_mt131k_c4096_cap1 = 1.295 ms/tok`，缩减 `66.67%`） | **PASS** |
| **Gate 2 · Top-1 探针区分存活/证伪假设并降误差** | 存活集与证伪集均非空 | Top-1 探针 `probe_single_long_decode` 实测 `243.06 ms / 1.1775 ms/tok`（实测接受长度 `7.53`，快于最乐观先验 `H_high = 411.53 ms / 5.44`），触发 **`all_falsified = true`**（`live = []`） | **FAIL** |
| **Gate 3a · `model_diff` 高危结构缺陷** | `0` | 全部 5 个非基线变体均为 `0` | **PASS** |
| **Gate 3b · `SimPy` 双后端一致性** | `passed` | 全 6 套变体拓扑通过 | **PASS** |
| **Gate 3c · 跨区组稳定性（rel MAD）** | `<= 10.0%` | 全 6 变体 **`0.669%–4.493%`** | **PASS** |

- **全量排序与基线对照**：`H_high_accept` 冻结预测在全量揭晓上达成 `makespan` **`MAPE = 7.599%`** 与 **`13/13 (100%)`** 可判别两两排序准确率；冻结 `K=2` 短名单在 makespan / TPOT / goodput 上均为 `0.000%` Regret，显著优于 `always_baseline`（makespan Regret `93.76%`、TPOT `438.46%`）、`always_run_qwen4_default`（`38.63%`）及精确 `random_K2` 期望（makespan `16.98%`、TPOT `45.70%`）。
- **诚实边界与收口改进（事后补齐，不改动历史冻结件）**：
  1. **Gate 2 诚实失败与无先验参数化分布敏感性补齐**：未对 `v03b_multi_opt_frozen.json` 做任何事后调参；实测接受长度逼近 `block_size=8` 上限（`7.53` vs 冻结上限 `5.44`），暴露了窄先验区间风险。为此新增通用纯标准库模块 [infrarig/analysis/uncertainty.py](../../infrarig/analysis/uncertainty.py) 与层 2 `run_uncertainty_sensitivity()`（[examples/uncertainty_sensitivity.py](../../examples/uncertainty_sensitivity.py)），支持截断几何 / Beta-二项（集中与双峰贴上限）可调分布及无先验全物理域扫描（覆盖投机解码接受长度 `[1.0, K+1]`、稀疏注意力索引保留率与 `tile_union_factor`、MoE 路由倾斜、缓存命中率等），自动输出指标包络、反转临界区间、分布形状敏感度及衔接 `plan_discriminating_probes` 的 `regime_hypotheses`。
  2. **草稿模型显存完整建模（已修复）**：真机实测 `dflash - ar` 加载后常驻显存差约 `2,140 MiB`（较纯权重下界 `753.71 MiB` 多约 `+1,385 MiB` 来自 Draft KV ring 与 CUDA workspace）。已在 [infrarig/library/arch.py](../../infrarig/library/arch.py) 新增第一性原理 `DraftMemorySpec` 与 `estimate_draft_memory_bytes()`（并接入 `estimate_memory_budget` 与 `ModelProfile`），对仅传权重漏算 KV/工作区的配置发出显式低估告警；本次 Windows WDDM 计数器轮询未落盘 CSV 仍如实保留。
  3. **`study_digest` 跨运行确定性（已修复）**：已在 [infrarig/analysis/research.py](../../infrarig/analysis/research.py) 从 `study_digest` 哈希输入中剥离墙钟计时字段（`eval_wall_s` / `exact_wall_s` / `total_wall_s` 等），实现同输入 100% 比特一致摘要，同时通过 [test_v03b_multi_opt.py](../../tests/integration/test_v03b_multi_opt.py) 保持历史 `v03b_multi_opt_frozen.json` 字节不可变。

---

## 10. RTX 5090 D 活体前瞻跨模型迁移揭晓结果（`4/4` 出口闸门全过）

在同卡 Windows `llama.cpp`（build 10780，CUDA cc 12.0）上开展真实跨架构、跨量化迁移前瞻验证：**现网模型 A**（`Qwen3.8-27B-NVFP4-MTP`，16 全注意 + 48 线性 DeltaNet + 1 层 BF16 MTP，`ctx=131072, q8_0`）→ **事前零加载、零测速的目标模型 B**（`DeepSeek-R1-Distill-Qwen-32B-Q4_K_M`，64 层纯稠密全注意，0 线性，0 MTP，混合 `Q4_K/Q6_K`，单 token KV 暴涨 `4.0×`）。仅基于模型 A 基线、模型 B 静态 GGUF 文件头与 `mmq.cu` 静态派发路径，完成 `audit_model_migration`、`run_uncertainty_sensitivity`（无先验全物理域扫描）与 `plan_discriminating_probes` 并于加载模型 B 前在 `0dd5ac6` 冻结（[v03b_migration_frozen.json](../../experiments/qwen/v03b_migration_frozen.json)，`SHA-256: d23b30b6...`，`SimPy` 6/6 通过），随后执行 Stage A（2 组溢出边界 + 1 组 VoI 探针 `probe_b_mixed_p1`）与 Stage B（6 组可行配置 × 2 随机区组 = 24 轮 / 96 次冷前缀请求，[V03B_MIGRATION_RESULTS.md](../../experiments/qwen/V03B_MIGRATION_RESULTS.md)）：

| 出口闸门 | 阈值 | 实测结果 | 判定 |
|---|---|---|---|
| **Gate 1 · 显存容量分类与预测精度** | `8/8 (100%)` 且可行 MAPE `<= 5.0%` | **`8/8 (100%)`**（准确预警 `131K+q8_0` 与 `65K+f16` 击穿 `30,991 MiB` 触发 WDDM 溢流），可行 6 配置显存 MAPE **`1.47%`**（`0.12%`–`2.15%`） | **PASS** |
| **Gate 2 · 迁移审计 + 无先验包络 + 探针筛选** | 审计命中、探针入包络且 `all_falsified == False` | 命中 `safe -> overflow`、3/3 `Q4_K_M` `quant_or_backend_changed`、`dense_ffn` 排第 1（`82.4%`）；探针 `596.36 / 1962.05 ms` 落入无先验包络（留出 6/6 makespan/TPOT 亦 100% 覆盖），筛选出存活假设 `H_mid_high / H_mid_mid`（证伪 4 组） | **PASS** |
| **Gate 3 · 短名单 Regret 与排序** | Regret `<= 5.0%` 且排序 `>= 80.0%` | `K=2` makespan Regret **`0.263%`**、TPOT Regret **`0.000%`**，makespan 可判别排序 **`8/8 (100.0%)`**（TPOT `8/10 = 80.0%`） | **PASS** |
| **Gate 4 · 单探针闭式校准精度与完整性** | MAPE `<= 15.0%`、0 高危、SimPy 通过、0 泄漏、MAD `<= 10%` | 单探针校准（`mfu=5557, mbu=7012`）在留出 6 配置上达成 makespan MAPE **`4.61%`**、TPOT MAPE **`3.47%`**，`0` 高危 Diff、`SimPy` 6/6 通过、`0/99` 缓存泄漏、最大 rel MAD **`1.242%`** | **PASS** |

- **回归与边界**：已由 [test_v03b_migration.py](../../tests/integration/test_v03b_migration.py) 锁定离线复算与冻结文件字节不可变；`f16` KV FlashAttention 在短中上下文下因省去量化反量化 ALU 开销略快于 `q8_0`/`q4_0`（约 3%）及 `parallel=2` 批次同步开销（约 10%）已如实归档为后续建模精细化方向。跨引擎 CPU/GPU 混合 MoE 迁移（如 SGLang `Qwen4-35B-A3B` → Strata `Nemotron-3.5-Super-120B-A12B-NVFP4`）留待后续按需验证。
