<div align="center">

中文 | [English](../en/WHATIF_SANDBOX.md)

</div>

# InfraRig v0.5c What-If 反事实沙盘与迭代优化推演架构

**状态：已实现并验证（双后端 `Heap == SimPy` 全量通过；验证报告见 [V05C_WHATIF_SANDBOX_RESULTS.md](../../experiments/whatif/V05C_WHATIF_SANDBOX_RESULTS.md)）。** 本规格建立在 [v0.1 核心契约](CORE_CONTRACT.md)、[v0.3A 原生约束 DSE](CONSTRAINED_DSE.md)、[v0.3B 确定性研究工具箱](MIGRATION_AND_REVIEW.md) 与 [v0.5b 多机集群与在线迁移](CLUSTER_AND_MIGRATION.md) 之上，定义面向工程师与 AI Agent 的**可复现、因果透明、带外推护栏的 What-If 迭代试错沙盘（`WhatIfSandbox` / `WhatIfLedger`）**，以及 3 组高挑战性标定基线推演与零提示外部 Agent 自主试错验证体系。

[研究原则](INFERENCE_SIMULATION_PRINCIPLES.md) · [v0.1 核心契约](CORE_CONTRACT.md) · [v0.3A DSE 契约](CONSTRAINED_DSE.md) · [v0.3B 研究工具箱](MIGRATION_AND_REVIEW.md) · [v0.5b 集群与迁移](CLUSTER_AND_MIGRATION.md) · [路线图](ROADMAP.md)

---

## 1. 意图、问题定义与边界

### 1.1 为什么需要 `v0.5c` What-If 迭代沙盘

随着单机实测（RTX 5090 D `2.56%` MAPE）与大规模多机公开 Trace 标定（DeepSeek-V3 H800 EP32 Prefill `-1.16%` Wall / `0.71%` Stage MAPE；EP128 Decode `+2.15%` Wall / `2.80%` Stage MAPE）的误差收口，工程师与 AI Agent 的核心需求已从“**把现有系统算准**”转向“**在已标定基线上通过多轮试错推演，找到针对某类目标指标的有效优化策略与外推边界**”。

InfraRig 明确**不做替人拍板的黑盒自动优化器**，而是让工程师与 Agent 自己在沙盘里反复试错。但当前直接用 `replay()` + `dse.py` + `research.py` 做多轮试错时存在四处高摩擦盲区：

1. **缺少重叠感知的关键路径净空（Overlap-Aware Critical-Path Headroom）**：
   - 在并行执行流（如 EP32 Prefill 的 Compute Stream 7 与 Comm Stream 16 重叠 `91.2%`）中，仅看单阶段累计耗时极易误判。例如 `ep_combine` 占 `1006 ms`（全场最大单核），但单独把 IB 翻倍几乎不降 Wall；反之把 Compute 流里的 `moe_gemm` 提速 `2×`，省下的时间会在撞上并行 Comm 流后被重叠崖吞噬。
   - 试错者需要**在动手改参数前**就看到每个阶段的独占关键时长、被隐藏余量（slack）与流翻转崖（`slack_to_flip_ns`），且不受串行链内部执行先后顺序的伪影干扰。
2. **缺少父子轮次因果差分与二阶瓶颈转移（Trial-to-Trial Causal Delta）**：
   - 多轮树状试错（`baseline → t1 → t2` 或分支对比 `t1a` vs `t1b`）中，需要自动区分**相对基线的累计收益**、**相对父轮次的边际收益**、**被并行流吸收的“消失的加速”**（`overlap_absorption_ns`），以及**新浮现的次级瓶颈**与**多杠杆超加性协同**。
3. **缺少标定外推漂移护栏（Extrapolation Drift Guardrail）**：
   - 当试错把已标定的 `FP8` 改成未标定的 `FP4`、或把上下文长度/批大小跨量级外推时，若继续沿用基线标定 MFU/MBU 给出单一确定点估计，极易把“未验证的激进假设”误当成“仿真已证实的确定收益”。
   - 沙盘必须在每次试错后自动比对 `model_diff` 与基线的 `CalibrationEnvelope`，给出明确的外推置信分级（标定域内 / 结构外推 / 核态漂移失效）并按需触发不确定性敏感区间。
4. **缺少统一的试错台账（`WhatIfLedger`）与 CLI 审阅入口**：
   - 多轮试错散落在临时脚本里难以复盘、无法自动聚合跨轮 Pareto 前沿、单杠杆陷阱清单、组合协同与最小硬件补测清单。

### 1.2 目标、非目标与反目标

**目标（Goals）**：
- **`core/` 与 `assembly/` 零侵入**：不修改 `infrarig/core/` 与 `infrarig/assembly/` 任何一行；保持纯 Python 3.11+ 标准库精确有理数运行，严格维持 `Heap == SimPy` 双后端等价。
- **严守两层解耦边界**：
  - **Layer 1（`infrarig/analysis/whatif.py`）**：纯分析内核，**零 `infrarig.library` 导入**，仅依赖标准库、`infrarig.core.events` 与同层 `dse.py` / `research.py` / `intervals.py` / `uncertainty.py`。提供关键路径净空、父子因果差分、外推漂移审计、试错台账 `WhatIfLedger` 及零依赖 L1 Markdown/SVG 导出。
  - **Layer 2（`infrarig/library/whatif.py`）**：工作区沙盘运行器 `WhatIfSandbox`，封装配置微调（`try_changes`）、任意结构/拓扑切换（`try_model`）、不确定性区间联跑（`try_with_uncertainty`）与只读单杠杆敏感度探针（`probe_sensitivities`）。
  - **CLI 扩展（`infrarig/research/__main__.py`）**：新增 `headroom` 与 `whatif-report` 两个子命令。
- **只提供因果证据，不替使用者拍板**：沙盘输出的每一条诊断、瓶颈转移、陷阱标记与协同发现均严格来自**已执行试错的精确仿真观测**，绝不凭空编造未仿真的推荐方案。
- **三场景实证 + 零提示外部 Agent 自主试错闭环**：在 `experiments/whatif/` 完成 H800 EP32 Prefill、H800 EP128 Decode（4K→32K/64K）、RTX 5090 D 归档真机留出反事实回测，以及一次真实执行的零提示外部 Coding Agent 多轮沙盘试错评估（转录审计 `0` 次读取 `experiments/whatif/`）。

**非目标（Non-Goals）**：
- 不实现自动搜索/贝叶斯优化/强化学习寻优器（`WhatIfSandbox` 是给工程师和 Agent 用的诊断沙盘，而非黑盒 AutoML 优化器）。
- 不开发 L2/L3 交互式 Web 前端（沿用零前端依赖的 L1 JSON / Markdown / SVG 导出，为后续 `v0.6` 预留稳定 Schema v1 台账格式）。
- 不新增仿真积木类型（维持标准目录 62 个积木不变）。

**反目标（Anti-Goals）**：
- **严禁硬编码厂商/模型/硬件魔法常数**：`infrarig/analysis/whatif.py` 与 `infrarig/library/whatif.py` 中不得出现 H800、B200、5090、DeepSeek、Qwen、FP4 特定加速比等硬编码常数；所有具体硬件/模型参数与标定范围只由调用方通过 `CalibrationEnvelope` 与工作区构造器传入。
- **严禁混淆标定域内预测与未标定外推**：未经 `CalibrationEnvelope` 明确白名单覆盖的量化位宽/精度/稀疏核态改动，不得静默标为 `in_calibrated_domain`。
- **严禁丢失精确比较语义**：阶段耗时、重叠时长与净空计算全部使用精确 `Fraction`（仅在最终 JSON / Markdown / SVG 序列化边界转有限浮点数，严格禁止 `NaN`/`Infinity`）。
- **严禁事后重拟合归档留出模型**：S3 RTX 5090 D 反事实回测必须直接复用未修改的归档模型与真机实测，禁止为美化单点符号去调参重拟合。

---

## 2. 备选架构与选型决策

| 方案 | 做法 | 核心取舍 | 结论 |
|---|---|---|---|
| **方案 A · 通用 What-If 迭代沙盘底座 + 双基线实证闭环** | 在 `analysis/whatif.py` + `library/whatif.py` 建设纯标准库关键路径净空、因果差分、外推漂移护栏与 `WhatIfLedger` 沙盘，扩充 `infrarig.research` CLI，并以 3 组代表性场景 + 零提示外部 Agent 自主试错验证 | 工程量适中、零内核侵入；既沉淀为工程师和 Agent 长期可复用的标准沙盘能力，又能立刻产出集群外推策略与单卡真机反事实回测证据 | **采用** |
| 方案 B · 仅做一次性专题推演脚本 | 不改动 `infrarig/`，直接在 `experiments/whatif/` 用现有脚本枚举 20+ 组反事实组合并出报告 | 启动最快，但关键路径净空、外推预警与试错树管理无法复用，易退化为静态网格穷举而非交互式试错沙盘 | 放弃 |
| 方案 C · 沙盘底座 + 同步建设 L2 Web 前端 | 在方案 A 之上同步开发本地 Web 交互面板与双向同步 | 人类视觉体验最好，但前端维护成本会稀释因果归因与 Agent 试错闭环质量；按 `ROADMAP.md` 留待契约稳定后的 `v0.6` | 暂缓至 `v0.6` |

---

## 3. Layer 1 纯分析内核规格（`infrarig/analysis/whatif.py`）

> 依赖约束：仅允许导入 Python 3.11+ 标准库、`infrarig.core.events`（`Span` / `time`）以及同层 `dse.py`、`research.py`、`intervals.py`、`uncertainty.py`；**禁止导入 `infrarig.library` 或 `infrarig.components`**。

### 3.1 重叠感知的关键路径净空分析：`analyze_critical_path_headroom`

```python
def analyze_critical_path_headroom(
    spans: Iterable[Span],
    *,
    sim_end_ns: int | Fraction,
    scopes: Mapping[str, str] | None = None,
    groups: Mapping[str, Sequence[str]] | None = None,
    actor_stages: Mapping[str, str] | None = None,
    stage_aliases: Mapping[str, str] | None = None,
    physical: bool = False,
) -> dict[str, Any]:
```

**1. 通用 Span `activity_id` 解析与 `:alpha` / 子阶段归一化（涵盖全部 62 个标准积木）**：
- **状态过滤**：当 `physical=False` 时仅纳入 `outcome == "COMPLETED"` 且 `end > start` 的半开区间，跳过非 `COMPLETED` 区间并在报告中记录 `skipped_non_completed_spans`（不因取消/回退 Span 抛异常）；当 `physical=True` 时同时纳入 `STOPPED` 与 `DRAINED`。
- **多段 ID 解析**：对 `parts = span.activity_id.split(":")`（`len >= 3`，`actor = parts[0]`）：
  - 若为 `hier_collective@1` 的 6 段格式 `{actor}:{op_id}:c{k}:p{p}:{lane}:{token}`（`len(parts) == 6` 且 `parts[2].startswith("c")`、`parts[3].startswith("p")`）：取 `raw = parts[5]`；
  - 否则对 3 段或 4 段格式 `{actor}:{job_id}:{stage}[:{seg}]`：取 `raw = parts[2]`；对其他 `>4` 段自定义格式：取 `raw = parts[-1]`。
  - **`:alpha` 归属**：当 `raw == "alpha"` 时，优先查 `actor_stages[actor]`（`WhatIfSandbox` 与 `headroom` CLI 自动从 `model.document["components"][actor]["params"]["stage"]` 提取填充）；若 `actor_stages` 未提供，则从同 `actor` 在本次 `spans` 中唯一非 `"alpha"` 阶段推断；若仍无法推断则保留 `"alpha"`。
  - **子阶段后缀归一化**：对 `raw` 依次剥离内置组件子阶段后缀（`_fixed` 来自 `elementwise_op@1`、`_alpha` 来自 `batch_transfer_op@1`、`_sched` / `_post` / `_h<digits>` 来自 `command_ring_buffer@1`，仅当剥离后前缀非空时生效），随后应用可选 `stage_aliases` 映射。

**2. 精确一维事件点扫线与顺序无关的并行流翻转崖**：
- 收集全部有效区间端点与 `{0, sim_end_ns}` 排序去重得 $0 = t_0 < t_1 < \dots < t_m = T_{\text{wall}}$（全程使用精确 `Fraction`）。
- 若声明 `groups`（要求各声明组之间阶段集合两两互斥），未列入任何声明组的阶段归入保留的非竞争桶 `"_ungrouped"`（**不参与主导流 $g^*$ / 次级流 $g_2$ 竞争**）。
- 对每一基本切片 $\Delta_j = [t_j, t_{j+1})$（长度 $w_j = t_{j+1} - t_j$），记活跃阶段集为 $A_j$，活跃声明组集为 $G_j^{\text{decl}}$：
  - 全局活跃并集 $U_{\text{all}} = \sum_{j : A_j \neq \emptyset} w_j$，空闲间隙 $T_{\text{idle}} = T_{\text{wall}} - U_{\text{all}}$。
  - 阶段度量：`sum_ns[c]`、`busy_ns[c]` $= \sum_{j : c \in A_j} w_j$、`exclusive_ns[c]` $= \sum_{j : A_j = \{c\}} w_j$、`overlapped_ns[c]` $= \text{busy\_ns}[c] - \text{exclusive\_ns}[c]$、`hidden_ratio[c]` $= \text{overlapped\_ns}[c] / \text{busy\_ns}[c]$。
  - 组度量（仅当声明了 $\ge 2$ 个非空活跃组时）：
    - `group_busy_ns[g]` $= \sum_{j : g \in G_j^{\text{decl}}} w_j$；
    - `group_exclusive_ns[g]` $= \sum_{j : G_j^{\text{decl}} = \{g\}} w_j$（**精确无跨组重叠的独占曝光时长**）；
    - `group_overlap_ns[g]` $= \text{group\_busy\_ns}[g] - \text{group\_exclusive\_ns}[g]$；
    - 阶段组曝光 `group_exposed_ns[c]` $= \sum_{j : c \in A_j,\; G_j^{\text{decl}} = \{g(c)\}} w_j$。
- **顺序无关的流翻转崖（`slack_to_flip_ns`）与有效单杠杆净空（`effective_headroom_ns`）**：
  - 选出主导流 $g^* = \arg\max_{g \in \text{decl}} (\text{group\_busy\_ns}[g], -g)$ 与次长流 $g_2 = \arg\max_{g \in \text{decl}\setminus\{g^*\}} (\text{group\_busy\_ns}[g], -g)$。
  - **主导流翻转崖余量**直接定义为 $g^*$ 的真实跨组独占时长：
    $$\text{slack\_to\_flip\_ns} = \text{group\_exclusive\_ns}[g^*]$$
    （理由：在 `fork → (compute ∥ comm_ov) → join → comm_tail` 拓扑中，主导流与并行从属流重叠区外的真实可缩减净空正是 `group_exclusive_ns[g*]`，不会被 `comm_tail` 串行尾段污染。）
  - **阶段有效单杠杆净空（顺序无关）**：
    - 当无 `groups` 或仅 1 个活跃声明组时：$\text{effective\_headroom\_ns}[c] = \text{busy\_ns}[c]$（并标注 `solo_lower_bound_ns[c] = \text{exclusive\_ns}[c]`）；
    - 当 $\ge 2$ 个活跃声明组时：
      - **主导流 $g^*$ 内阶段 $c$**（同流串行链等价，消除链内前后顺序伪影）：
        $$\text{effective\_headroom\_ns}[c] = \min\bigl(\text{busy\_ns}[c],\; \text{slack\_to\_flip\_ns}\bigr)$$
      - **从属流 $g \neq g^*$ 内阶段 $c$**（仅暴露于跨组独占边界尾段的部分可带来单杠杆收益）：
        $$\text{effective\_headroom\_ns}[c] = \text{group\_exposed\_ns}[c]$$
      - **非竞争 `"_ungrouped"` 阶段 $c$**：$\text{effective\_headroom\_ns}[c] = \text{exclusive\_ns}[c]$（若与声明组有重叠）或 $\text{busy\_ns}[c]$（若完全独立）。
  - **排序平局裁决**：`ranked_levers` 按 `(-effective_headroom_ns[c], -busy_ns[c], c)` 确定性降序排列——确保在 S1 中 `moe_gemm_combined`（`781 ms`, cap `317 ms`）稳居第 1、`mla_proj_gemm` 第 2、`elementwise_quant_glue` 第 3、`mla_attn_core` 第 4，彻底杜绝顺序反转。
- **阶段角色分类**：
  - `hidden_subordinate`：所属流 $g \neq g^*$、与主导流重叠占比 `1 - group_exposed_ns[c]/busy_ns[c] >= 0.70` 且 `effective_headroom_ns[c] / T_wall < 0.10`（与 `critical_exposed >= 0.10` 无缝衔接）；
  - `critical_cliff_capped`：所属流为 $g^*$、`busy_ns[c] > effective_headroom_ns[c]` 且 `busy_ns[c] / group_busy_ns[g*] >= 0.12`；
  - `critical_exposed`：`effective_headroom_ns[c] / T_wall >= 0.10` 且非 `critical_cliff_capped`；
  - `minor`：其余小占比阶段。
- 若提供 `scopes`，额外输出按物理作用域独立计算的 `by_scope`。

### 3.2 父子试错因果差分与重叠吸收归因：`compare_trial_delta`

```python
def compare_trial_delta(
    reference_trial: Mapping[str, Any],
    candidate_trial: Mapping[str, Any],
    *,
    objectives: Sequence[ObjectiveSpec],
    constraints: Sequence[ConstraintSpec] = (),
) -> dict[str, Any]:
```

- **目标与约束差分**：按 `ObjectiveSpec(name, direction)` 计算 `abs_delta`, `rel_delta_pct`, 统一正向收益 `improvement_pct`；输出 `feasibility_transition`（`broke_feasibility` / `restored_feasibility`）及每条约束的 `slack_delta`。
- **并发友好的重叠吸收归因（杜绝误伤双流平衡组合）**：
  - 端到端实际节省：$\Delta T_{\text{wall}} = T_{\text{wall}}^{\text{ref}} - T_{\text{wall}}^{\text{cand}}$。
  - 各阶段与各组忙碌节省：$\Delta B_c = B_c^{\text{ref}} - B_c^{\text{cand}}$；对声明流组 $\Delta G_g = \text{group\_busy}^{\text{ref}}[g] - \text{group\_busy}^{\text{cand}}[g]$。
  - **可实现的理想单流节省基准 $\Delta W_{\text{eff}}$**：
    - 当存在 $\ge 2$ 个声明流组时，记跨组正向节省最大值为 $\max_{g \in \text{decl}} \max(0, \Delta G_g)$，叠加非竞争桶与空闲间隙节省：
      $$\Delta W_{\text{eff}} = \max_{g \in \text{decl}} \max(0, \Delta G_g) + \Delta_{\text{ungrouped+idle}}$$
      （检验：当双流组合同时把 `compute` 降 `680 ms`、`comm` 降 `889 ms`、Wall 降 `756 ms` 时，`wall_realization_ratio = 756 / 889 = 0.850`，准确识别为高实现率赢家；而单升 IB 把 `comm` 降 `750 ms`、Wall 仅降 `65 ms` 时，`65 / 750 = 0.087`，准确识别为重叠吸收陷阱！）
    - 当无声明流组（单流）时，退化为 $\Delta W_{\text{eff}} = \sum_c \Delta B_c + \Delta T_{\text{idle}}$。
  - 当 $\Delta W_{\text{eff}} > 0$ 时，定义：
    $$\text{overlap\_absorption\_ns} = \max(0,\; \Delta W_{\text{eff}} - \Delta T_{\text{wall}}), \quad \text{wall\_realization\_ratio} = \frac{\Delta T_{\text{wall}}}{\Delta W_{\text{eff}}}$$
    当存在 $\ge 2$ 个声明流组且 $\Delta W_{\text{eff}} > 0$ 且 `wall_realization_ratio < 0.60` 且 `overlap_absorption_ns > 0` 时，置 `overlap_absorbed = True`，并列出曝光时长上升的并行流（`newly_exposed_groups`）。
- **二阶瓶颈转移**：记录 `stage_before -> stage_after`、`group_before -> group_after`、`bottleneck_shifted: bool`（主瓶颈阶段/主导流改变，或原主瓶颈的 `effective_headroom_share` 下降 $\ge 10\text{ pp}$）。

### 3.3 标定外推漂移护栏：`CalibrationEnvelope` & `audit_extrapolation_drift`

```python
@dataclass(frozen=True)
class CalibrationAnchorSpec:
    target_id: str                          # actor id、resource id 或 "*" 通配符
    param: str                              # 参数名、资源 "capacity" 或组件类型 "__type__"
    calibrated_value: Any = None            # 精确标定值
    allowed_values: tuple[Any, ...] = ()    # 已标定允许值白名单（如 S3 已标定的 DFlash2 组件类型）
    valid_min: Number | None = None
    valid_max: Number | None = None
    component_type: str | None = None       # 可选组件类型过滤
    sensitivity_class: Literal["in_domain", "structural_extrapolation", "kernel_regime_break"] = "structural_extrapolation"
    note: str = ""

@dataclass(frozen=True)
class CalibrationEnvelope:
    baseline_id: str
    evidence_tier: str
    anchors: tuple[CalibrationAnchorSpec, ...] = ()
    calibrated_workload_ranges: Mapping[str, tuple[Number, Number]] = field(default_factory=dict)
```

**确定性漂移与优先级规则（`audit_extrapolation_drift(base_model, trial_model, *, calibration_envelope=None, workload_meta=None)`）**：
1. 复用 `infrarig.analysis.research.model_diff(base_model, trial_model)` 取得精确组件/资源/连边/成本/输入变更。
2. **显式 `CalibrationEnvelope` 优先于内置默认规则**：
   - 若某项变更（参数修改、资源容量修改或组件新增/类型切换 `param="__type__"`）命中了 `CalibrationEnvelope.anchors` 中的匹配条目：
     - 若新值落在 `[valid_min, valid_max]`、等于 `calibrated_value` 或属于 `allowed_values`：采用该锚点的 `in_domain` 归类（记为 `in_calibrated_domain`，避免对已标定留出组件如 S3 DFlash2 误报 `kernel_regime_break`）；
     - 若超出标定范围/白名单：升级为该锚点声明的 `sensitivity_class`。
3. **未命中锚点时的通用内置物理规则**：
   - **`kernel_regime_break`**：修改量化/计算精度语义（`weight_bits`, `kv_bits`, `act_bits`, `precision_mult`, `qk_precision_mult`, `pv_precision_mult`）、注意力稀疏/潜在形态（`kv_budget`, `kv_stride`, `include_pv`, `shared_kv_latent`），或直接覆盖未标定效率/固定底噪（`mfu_bps`, `mbu_bps`, `sparse_gather_mbu_bps`, `fixed_ns`）。
   - **`structural_extrapolation`**：修改硬件资源容量/速率、并行规模（`num_experts`, `top_k`, `intra_ranks`, `inter_ranks`, `straggler_factor`, `num_p`, `num_d`）、**新增/移除组件或切换 `component.type`**（拓扑级结构试错），或工作负载超出 `calibrated_workload_ranges`（或无范围声明时 `inputs_changed=True`）。
   - **`in_calibrated_domain`**：其余仅在标定域内调整调度/批处理策略参数的改动。
4. **结构与静默陷阱检查（`consistency_warnings`）**：
   - `stale_calib_points_after_mutation`：改了算子精度/形状参数却仍留着旧 `calib_points`；
   - `precision_bits_mismatch`：改了 `weight_bits` 却未联动核对 `precision_mult`；
   - `duplicated_shared_resource`：直接透传 `model_diff` 的真实 `high` 级共享资源重复告警；
   - `dropped_cost_obligation`：由 `model_diff` 中被删组件的非空 `costs` 差集自动合成（若删掉带成本归属的组件且无新增组件接管同类 `costs`）；
   - 注：`model_diff` 的 `input_workload_changed` 不作为一致性错误告警，而是按 `calibrated_workload_ranges` 诚实记入 `drift_items`（例如 S2 `4K → 64K` 正常记为 `structural_extrapolation`）。
5. 汇总输出：`overall_regime`、`drift_items`、`consistency_warnings`、`recommend_uncertainty_sweep: bool`（发生 `kernel_regime_break` 时为 `True`）及 `suggested_verification_probes`。

### 3.4 迭代试错台账与导出：`WhatIfLedger`

- **Schema v1（严格有限 JSON，`allow_nan=False`）**：
  - `TrialRecord` 同时记录：
    - `levers`（相对 `parent_id` 的本轮边际改动 dict，用于 `lineage()` 清晰呈现单步改动）；
    - `cumulative_levers`（相对 `baseline_id` 的累计生效改动 dict，由 `try_changes` 自动与 `base_config` 差分计算；`try_model` 显式传入或由 `model_diff` 变更键自动生成，用于精确的组合协同识别）。
- **核心派生方法**：
  - `frontier()`：直接复用 `dse.pareto_frontier()`。
  - `lineage(trial_id)`：回溯 `baseline → ... → trial_id` 完整路径（边际收益、累计收益、主瓶颈转移链）。
  - `detect_single_lever_traps(*, objective=None)`：对单杠杆累计试错（`len(cumulative_levers) == 1`）审查 `overlap_absorbed == True` 与 `stream_flip_cliff`（发生主导流翻转且存在重叠吸收、`wall_realization_ratio < 0.75`），同时对任意单步变更（`len(levers) == 1`）审查 `broke_feasibility == True` 或虽有正阶段节省但目标 `improvement_pct <= 0` 的陷阱试错（绝不误伤双流平衡组合赢家）。
  - `detect_compound_synergies(*, objective=None, min_synergy_pp=2.0)`：默认按 `objectives[0].name` 评估，支持**任意 $k$ 路精确不相交划分（$k \ge 2$）**——对任意 `cumulative_levers = L` 的组合试错 $t_{\text{combo}}$，搜索已记录试错中精确满足两两不相交且键值完全一致的划分 $\bigsqcup_{i=1}^k L_i = L$（优先匹配最小 $k \ge 2$ 且优先匹配原子单杠杆子集，按字典序确定性去重），计算：
    $$\text{synergy\_pp} = \text{improvement\_pct}(t_{\text{combo}}) - \sum_{i=1}^k \text{improvement\_pct}(t_i)$$
    精确捕获 2 杠杆与 3 杠杆（如 `Compute + IB 800G + Notify`）的超加性协同！
  - `strategy_summary()`、`to_dict()` / `from_dict()`、`export_whatif_markdown(ledger_dict)`、`export_whatif_svg(ledger_dict, mode="headroom"|"waterfall"|"trajectory", ...)`。

---

## 4. Layer 2 工作区沙盘运行器（`infrarig/library/whatif.py`）与 CLI

- **`WhatIfSandbox`**：
  - `run_baseline(label="baseline")`：运行基线并自动提取 `actor_stages` 传入 `analyze_critical_path_headroom`。
  - `diagnose_headroom(trial_id="baseline")`：随时查看关键路径净空、翻转崖与隐藏陷阱。
  - `try_changes(trial_id, *, changes, parent="baseline", label=None, hypothesis="", verify_simpy=None)`：继承 `parent` 配置并自动记录 `levers` 与 `cumulative_levers`。
  - `try_model(trial_id, *, model, extra=None, config_snapshot=None, parent="baseline", label=None, hypothesis="", levers=None, cumulative_levers=None, verify_simpy=None)`：支持任意跨拓扑结构试错。
  - `try_with_uncertainty(trial_id, *, changes, uncertain_overrides, parent="baseline", label=None, hypothesis="")`：为高漂移外推（如 FP4 / MTP）同步运行边界敏感性情景并挂载 `uncertainty_band`。
  - `probe_sensitivities(trial_id="baseline", *, probes)`：不污染主台账树的只读单杠杆弹性探针。
  - `compare(ref_id, cand_id)`、`ledger_dict()`、`save_ledger(path)`、`export_markdown()`、`export_svg(...)`。
- **`python -m infrarig.research` 新增两个子命令**：
  - `headroom <model.json> [--groups groups.json] [--format json|md]`（自动从 `model.json` 提取 `actor_stages`）。
  - `whatif-report <ledger.json> [--md out.md] [--svg out.svg --mode headroom|waterfall|trajectory --objective <name> --trial <id>]`。

---

## 5. 三组高挑战性标定基线验证 + 零提示外部 Agent 试错评估

全部离线可复现，统一置于 `experiments/whatif/`，并配套一个**无答案、纯基线**的公开示例入口 `examples/whatif_h800_sandbox_starter.py`（既供用户直接体验，也作为零提示外部 Agent 的合法基线入口，确保盲测 Agent **0 次读取 `experiments/whatif/`**）：

| 轨道 | 标定基线与证据等级 | 目标指标族 | 核心陷阱与合法杠杆边界 | 验收标准 |
|---|---|---|---|---|
| **S1 · DeepSeek-V3 H800 EP32 Prefill** | Tier-3 标定 H800 EP32（`-1.16%` Wall, `0.71%` Stage MAPE）；`single_node_calibrated_cluster_extrapolation` | **Prefill 吞吐/GPU**（`tok/s/GPU`↑，Wall↓） | **计算↔通信重叠崖**：Compute `1942 ms` ∥ Comm `1778 ms`。合法物理边界：`precision ∈ {fp8, fp4}`（FP4 `mfu_bps ∈ [3800, 5000]` + `+12%` 量化胶水代价）、`ib_bw ∈ {38, 76} B/ns`、`nvl_bw ∈ {145, 290} B/ns`、`notify_reduction ∈ [0, 60%]`、`elem_fusion ∈ [0, 45%]`、`exposed_layers ∈ [2, 5]` | 基线 `diagnose_headroom` 稳居 #1 为 `moe_gemm_combined`（cap `~317 ms`）并标出 `ep_combine` 为 `hidden_subordinate`；单升 IB 与单切 FP4 被准确标为单杠杆陷阱；组合策略触发超加性协同（`synergy_pp > 5 pp`，吞吐 `>= +35%`）并输出 FP4 `kernel_regime_break` 不确定性区间与单卡补测清单；`Heap == SimPy` |
| **S2 · DeepSeek-V3 H800 EP128 Decode（4K → 32K/64K）** | Tier-3 标定 H800 EP128（`+2.15%` Wall, `2.80%` Stage MAPE）；`single_node_calibrated_cluster_extrapolation` | **Decode TPOT & 4K→32K/64K 扩缩**（`ms/tok`↓，兼顾单卡总吞吐） | **多底噪 Amdahl 墙 + 长上下文策略反转**：4K 下 FlashMLA/GEMM/RDMA 钩子/发射四足鼎立；32K–64K 下 FlashMLA 飙升至 `>75%`。合法边界：`hbm_bw ∈ {3350, 8000}`、`weight_precision ∈ {fp8, fp4}`（MBU `[2800, 4200]`）、`kv_bits ∈ {16, 8}`（FlashMLA-FP8：`kv_bits=8` 联动 `qk/pv_precision_mult=2`，MFU `[2400, 3200]` / MBU `[2800, 3600]`）、`cuda_graph ∈ {False, True}`（降 80% 空泡 & 35% 微核底噪）、`rdma_hook_reduction ∈ [0, 55%]`、`mtp_draft_k ∈ {0, 1, 2}`（带接受长度不确定性区间）、`seqs_per_mb ∈ {32, 64}` | 定量复现单升 HBM 在 4K 撞上 `~31 ms` 刚性底噪（`2.39×` HBM 实际收益 `< 1.55×`）；4K 组合策略（图捕获 + 钩子融合 + 权重/HBM + MTP）降 TPOT `>= 40%`；在 32K/64K 精确捕获**策略反转**（FlashMLA-FP8 压缩 + 高 HBM + 批大小折衷反超纯算子/发射优化），`4K→32K/64K` 诚实标为 `structural_extrapolation`；`Heap == SimPy` |
| **S3 · RTX 5090 D 归档真机反事实回测** | 未修改的归档 `v03b-multi-opt`（基线 `ar_mt131k_c4096_cap2` + 5 变体）及 `d3-serving-dse` 12 候选反转对账；**`calibrated_live_holdout_backtest`** | **双目标权衡**：`makespan / Goodput` vs `mean TPOT`（硬约束 `max_req_tpot_ms <= 20`） | **WDDM 显存溢页悬崖 + 指标冲突**：通过 `CalibrationEnvelope` 标定白名单覆盖已标定 DFlash2 组件，严禁事后重拟合 | 100%（`13/13`）复现 `v03b-multi-opt` 可判定（`>3%` 误差带）`makespan_ms` 两两方向，诚实记录 `ar_mt524k` 在 `3%` 平局带内的符号差异；沙盘准确识破 `mt=524k` WDDM 溢页悬崖并以 **`0.000%` 选型损失**分别命中真机 `makespan`/`goodput` 赢家（`dflash_mt131k_c8192_cap2`）与 `TPOT` 赢家（`dflash_mt131k_c4096_cap1`）；附带复现 `D3` `8192` 在 `131k` vs `524k` 的反转（`48/49 = 97.96%`） |
| **S4 · 零提示外部 Coding Agent 自主多轮沙盘试错（实跑验收）** | 独立子代理仅可读 `infrarig/`、`docs/`、`examples/`（转录审计 **0 次读取 `experiments/whatif/`**），从 `examples/whatif_h800_sandbox_starter.py` 启动 | 在合法杠杆边界内独立完成 S1（Prefill 吞吐 `>= +35%`）与 S2（4K TPOT 降 `>= 40%` + 32K 策略反转） | 不给任何陷阱提示与答案，评分器 `score_blind_whatif_ledgers(prefill_ledger, decode_ledger)` 直接校验其产出的 Schema v1 `WhatIfLedger` JSON | 考核 4 项（满分 `100`）：① 多轮迭代与分支深度（基于 `headroom`/`delta` 演进）；② 重叠崖与固定底噪单杠杆陷阱实测验证；③ 超加性组合策略与 4K→32K 反转命中；④ 外推漂移诚实度（对 `kernel_regime_break` 主动调用 `try_with_uncertainty` 并列出补测探针）。本次交付包含真实运行并归档其结果与转录审计 |

---

## 6. 交付物清单与留给实现者的自主裁决细节

### 交付物清单
1. `infrarig/analysis/whatif.py`（及 `infrarig/analysis/__init__.py` 导出）
2. `infrarig/library/whatif.py`（及 `infrarig/library/__init__.py` 导出）
3. `infrarig/research/__main__.py`（新增 `headroom`、`whatif-report` 子命令）
4. `examples/whatif_h800_sandbox_starter.py`（用户与盲测 Agent 共用的纯基线沙盘入口）
5. `tests/analysis/test_whatif_analysis.py`、`tests/library/test_whatif_sandbox.py`、`tests/research/test_v05c_whatif_studies.py`
6. `experiments/whatif/{__init__.py, v05c_h800_prefill_whatif.py, v05c_h800_decode_whatif.py, v05c_5090d_counterfactual_backtest.py, v05c_blind_agent_whatif_trial.py, V05C_WHATIF_SANDBOX_RESULTS.md}`
7. 中英文文档同步：`docs/{zh,en}/WHATIF_SANDBOX.md`、`docs/{zh,en}/ROADMAP.md`、`docs/{zh,en}/DEVELOPMENT.md`、`README.md` / `README.md`

### 留给实现者自主裁决的细节
- SVG 图表的配色方案、像素边距与标签截断规则（纯内联静态 SVG、零外部依赖、零文字重叠、合法 XML）。
- `WhatIfLedger` 中同分试错的次级平局键（统一以 `trial_id` 字典序兜底）。
- 4 段式英文 docstring 的措辞组织（遵循仓库 `CONTRIBUTING.md` 数学模型文档规范）。
