<div align="center">

中文 | [English](../en/CONSTRAINED_DSE.md)

</div>

# InfraRig v0.3A 原生约束设计空间探索（DSE）架构与契约

**状态：已实现并通过离线跨结构基准与 RTX 5090 D 3D 前瞻盲测验收。** 本规格实现 [INFERENCE_SIMULATION_PRINCIPLES.md](INFERENCE_SIMULATION_PRINCIPLES.md) 定义的仿真器原生设计空间探索目标，提供不依赖 Agent、直接驱动 `Workspace` / Schema v1 `Model` 的双层约束 DSE 架构。

[研究原则](INFERENCE_SIMULATION_PRINCIPLES.md) · [v0.1 核心契约](CORE_CONTRACT.md) · [v0.2A 解析架构](ANALYTICAL_MODEL.md) · [阶段 3 盲测结果](../research/zh/SUFFICIENCY.md#phase3-gates) · [路线图](ROADMAP.md) · [工程组织](DEVELOPMENT.md)

---

## 1. 范围、动机与历史 `first_trial.py` 的明确边界

### 1.1 为什么阶段 3 盲测直接定义了 `v0.3A`

阶段 3 三组事前盲测（[SUFFICIENCY.md#phase3-gates](../research/zh/SUFFICIENCY.md#phase3-gates)）暴露了两类现有工具无法表达的工程需求：

1. **严一致 `K=1` 弃权掩盖了可执行缩减收益**：在 `V2-new-shapes`（`4/4` 方向命中、3% 筛选集损失 `0.00%`）、`service-mixed-cold`（一致排除最差 `8192`，避免 `+33.31%` makespan / `+6.83%` goodput 损失）与 `coloc-qos-unseen`（`central`/`pessimistic` 联合 SLO **`100% (6/6)`**、命中唯一最优 `h9.5_s6500` 损失 `0.0%`）三组测试中，单点 `K=1` 严一致规则均输出 `consensus: null`，工程师无法直接获得“哪些方案可安全排除”“给 `K=2` 复测预算应优先测哪两项”以及“最坏预测 Regret 是多少”。
2. **非线性悬崖与反转边界决定决策成败**：WDDM `V_cap` 软溢页悬崖（`mt524288` 下 `8192` 劣化 `+920.4 ms`）、QoS `h9.5` vs `h11.0` 锁低悬崖（BE 吞吐跳升 `11.40×`）、DFLASH 冷前缀接受长度漂移（`1.2 → 5.49–6.40`）以及 RTX 4070 DVFS 升频（`1980 → 2475 MHz`）表明，稀疏的 3 个离散情景点无法回答“到底在什么临界值发生反转”。工程师需要连续参数上的**精确反转阈值扫描**与**瓶颈转移归因**。

### 1.2 与历史 `first_trial.py` 的严格区分

`infrarig/analysis/first_trial.py`（125 行）是为 **Strata 预取首轮对照** 及探索 **向 EvoEngine 提供规划输入** 而引入的外部回调辅助函数，并非 InfraRig 的仿真器原生 DSE 底座。因 `experiments/strata/first_trial_frozen.json` 已锁定其 SHA-256（`9c2a4f4e...`），该文件**保持原封不动**；`v0.3A` 另起全新双层实现：

| 维度 | `first_trial.py`（历史单点辅助，已冻结） | `v0.3A`（本规格 · 仿真器原生约束 DSE） |
|---|---|---|
| **输入对象** | `2–4` 个外部黑盒回调 `predict(settings) -> float` | 一等公民 **InfraRig `Workspace` / Schema v1 `Model`**、参数轴、情景矩阵与资源/SLO 约束 |
| **仿真耦合** | 零耦合（不调用 `Simulation` / `Workspace` / `Model`） | 直接驱动确定性 DES 重放（支持 `HeapScheduler` / `SimPyScheduler` 校验与可选 `v0.2B` 混合回放） |
| **目标与预算** | 单标量指标、`measurement_budget == 1` | 多目标约束 Pareto 前沿、任意实测预算 `K >= 1` 与两阶段粗到细筛选 |
| **瓶颈与悬崖** | 无瓶颈归因、仅对比离散情景键值变化 | 自动提取 `by_scope` / `actor_reports` 瓶颈及转移图谱，二分扫描 1D/2D 连续反转与可行性悬崖 |
| **输出产物** | 单点 `first_trial` / `null` 字典 | 零代码可重放 `schema: 1` JSON + 一致排除清单 + Minimax-Regret 短名单 + L1 Markdown / SVG |

### 1.3 硬性架构不变量

- **不改内核与历史冻结件**：零修改 `infrarig/core/`、`infrarig/analysis/first_trial.py` 及 52 个标准组件目录。
- **严格依赖方向**（受 [test_boundaries.py](../../tests/test_boundaries.py) 强制约束）：`infrarig/analysis/dse.py` 禁止反向导入 `infrarig.library`；原生重放编排放在 `infrarig/library/dse.py`。
- **零外部重依赖与脱离 Agent 可重放**：默认仅依赖 Python 标准库（`SimPy` 仅在显式校验时按需加载）；不依赖 Agent（后续 `v0.3B` 建于本层之上），不依赖 NumPy / SciPy / Web 前端（L2/L3 继续延后）。
- **证据诚实性**：`None`（未知）约束绝不静默视作可行；跨情景 `K=1` 弃权绝不计为零损失；情景离散范围不是统计置信区间；所有评估均记录 `model_sha256`、`fidelity` 与 `evidence` 来源标签。

---

## 2. 双层架构与执行数据流

```mermaid
flowchart TD
    S["DesignSpace: 参数轴 + Workspace/Model 构建器 + 情景矩阵"] --> P0["Stage 0 · 静态可行性剪枝 where(params)"]
    P0 --> P1["Stage 1 · 可选粗保真代理筛选 (coarse_builder + coarse_margin)"]
    P1 --> P2["Stage 2 · 精确 DES 重放 (model_sha256 去重缓存)"]
    H["可选 v0.2B 混合轨迹回放"] -.-> P2
    P2 --> E["指标与瓶颈提取器 (by_scope / global / actor_reports)"]
    E --> K["infrarig/analysis/dse.py · 纯决策与边界内核"]
    K --> O1["约束 Pareto / epsilon-Pareto 前沿"]
    K --> O2["一致排除清单 + Minimax-Regret Top-K 短名单"]
    K --> O3["1D/2D 反转边界与可行性悬崖二分扫描"]
    K --> O4["瓶颈转移图谱 (bottleneck_shifts)"]
    O1 --> R["schema: 1 可重放 JSON + L1 Markdown / SVG"]
    O2 --> R
    O3 --> R
    O4 --> R
```

- **层 1（`infrarig/analysis/dse.py`）**：无副作用、纯数据输入输出的多目标 Pareto、Minimax-Regret 短名单、连续边界二分扫描与 L1 导出内核，也可独立消费离线归档的阶段 3 观测/仿真切片。
- **层 2（`infrarig/library/dse.py`）**：面向用户的 `Workspace` / `Model` 原生 DSE 编排器，负责参数化构图、静态剪枝、粗到细筛选、`model_sha256` 缓存去重、确定性重放、瓶颈提取与双后端一致性抽检，随后将 `EvaluationRecord` 交给层 1 求解。

---

## 3. 层 1 契约 · 纯决策与边界内核（`infrarig/analysis/dse.py`）

### 3.1 核心不可变数据结构

```python
@dataclass(frozen=True)
class ObjectiveSpec:
    name: str
    direction: Literal["lower", "higher"]
    unit: str
    boundary: str
    tie_fraction: float = 0.03

@dataclass(frozen=True)
class ConstraintSpec:
    name: str
    op: Literal["<=", "<", ">=", ">", "=="]
    limit: float
    unit: str
    hard: bool = True

@dataclass(frozen=True)
class EvaluationRecord:
    candidate_id: str
    scenario_id: str
    params: dict[str, Any]
    objectives: dict[str, float]
    constraints: dict[str, bool | None]
    status: Literal["feasible", "unknown", "infeasible"]
    model_sha256: str | None
    bottleneck: dict[str, Any] | None
    eval_wall_s: float
    fidelity: Literal["coarse", "exact", "hybrid"]
    evidence: str
```

约束聚合遵循严格三值逻辑：只要任意 `hard=True` 约束为 `False` 即判 `infeasible`；无 `False` 但存在 `None` 即判 `unknown`；全部为 `True` 才判 `feasible`。数值比较在评估阶段支持整数与 `Fraction` 精确值，仅在 JSON 序列化边界保留原始字符串或有限 `float`。

### 3.2 `pareto_frontier(records, objectives, *, tie_fraction=0.03)`

设目标 $m$ 的方向符号为 $\sigma_m = +1$（`lower`）或 $-1$（`higher`），记带符号值 $z_m(c) = \sigma_m \cdot y_m(c)$。可行解 $a$ 支配 $b$（记 $a \prec b$）当且仅当：

$$
\forall m:\ z_m(a) \le z_m(b) \quad \land \quad \exists m:\ z_m(a) < z_m(b).
$$

返回四组显式分区：
- `front`：不被任何其他 `feasible` 候选严格支配的可行集合；
- `epsilon_band`：相对 `front` 上至少一个成员在所有目标上均满足 $z_m(b) \le z_m(a) + \text{tie\_fraction} \cdot |z_m(a)|$ 的近似并列候选；
- `dominated`：被 `front` 严格支配且超出并列带的候选（附 `dominated_by`）；
- `unresolved`：`status == "unknown"` 且其已知目标未被任何 `front` 成员严格支配的候选（未知项可能颠覆前沿，绝不静默丢弃）。

### 3.3 `select_shortlist(records_by_scenario, objectives, *, budget_k=1, tie_fraction=0.03)`

在单主目标（或标量化权重）下，对每个情景 $s \in \mathcal{S}$ 与候选 $c \in \mathcal{C}$，定义可行相对遗憾（Regret）：

$$
\text{Regret}(c, s) =
\begin{cases}
\dfrac{z(c, s) - z^*(s)}{\max(|z^*(s)|, \varepsilon)}, & c \text{ 在 } s \text{ 可行}, \\[6pt]
+\infty, & c \text{ 在 } s \text{ 不可行}.
\end{cases}
$$

其中 $z^*(s) = \min_{c' \in \mathcal{F}(s)} z(c', s)$。接口显式分离三类结论：

1. **一致排除清单（`unanimous_exclusions`）**：在**所有**情景 $s \in \mathcal{S}$ 中均为 `infeasible` 或被其他可行解超出 `tie_fraction` 支配的候选集合（并附排除原因：`"infeasible"` / `"dominated"`）。即使 `K=1` 弃权，工程师仍可据此大幅缩减实测空间。
2. **严格 `K=1` 共识推荐（`consensus_choice`）**：完全保留诚实弃权语义——仅当每个情景的唯一可行胜者（并列带内无其他候选、无 `unresolved` 威胁）指向同一候选时返回该候选，否则返回 `None` 并标注弃权原因（`"scenario_disagreement"` / `"tie_in_scenario"` / `"unknown_feasibility"` / `"no_feasible_candidate"`）。弃权**不计为零损失**。
3. **Minimax-Regret Top-K 短名单（`shortlist`）**：在实测预算 `1 <= K <= |C|` 内寻找子集 $T \subseteq \mathcal{C},\ |T| \le K$，最小化跨情景最坏遗憾：

$$
T^* = \arg\min_{|T| \le K} \max_{s \in \mathcal{S}} \min_{c \in T} \text{Regret}(c, s).
$$

- 当 `|C| <= 24` 且组合数不超过预设上限时使用确定性**精确枚举**（`solver="exact_enum"`）；
- 更大候选集使用确定性**贪心集合覆盖 + 单点交换改进**（`solver="greedy_exchange"`），显式标明非全局最优上界；
- 报告 `shortlist_ids`、`worst_case_regret`、`per_scenario_regret`、`reduction_ratio`（相对全集缩减率）、`unresolved_candidates` 与 `discriminating_params`。

### 3.4 `scan_reversal_boundaries(...)` 与 `scan_2d_phase_diagram(...)`

针对连续环境或系统参数 $\theta \in [\theta_{\min}, \theta_{\max}]$（如 WDDM `V_cap`、DFLASH `accept_length`、基线 `solo_ls_itl_ms`、SM 频率 `clock_ghz`）：

- **1D 扫描与二分定位**：先在均匀/对数网格上评估 `n_grid` 个锚点，识别相邻锚点间的两类跳变：
  1. **`ranking_reversal`**：最优可行候选发生切换（$c_a \leftrightarrow c_b$）；
  2. **`feasibility_cliff`**：某候选的约束状态发生翻转（`feasible ↔ infeasible`，如 `h11.0_s3500` 跨越 `p95 = 13.0 ms`）。
- 对每个跳变区间执行确定性二分（终止条件 $|\theta_{\text{hi}} - \theta_{\text{lo}}| \le \text{tol}$ 或达到 `max_iters`），输出精确括号区间 `[lo, hi]`、中点阈值 `threshold`、两侧胜者/状态以及相对标称参数的安全裕度（`margin_abs` / `margin_rel`）。对非单调或多峰区间保留全部已检测到的跳变，不强行假设唯一根。
- **2D 相图扫描**：在 $(\theta_1, \theta_2)$ 网格上输出各格点的最优可行候选、前沿编号与主瓶颈 ID，便于直接生成 L1 SVG 相图。

---

## 4. 层 2 契约 · 工作区原生编排器（`infrarig/library/dse.py`）

### 4.1 声明式设计空间（`DesignAxis` / `DesignSpace`）

- `DesignAxis(name, values, *, continuous_bounds=None, unit="")`：离散枚举轴或连续扫描轴；
- `DesignSpace(axes, *, where=None, sampler="grid", max_samples=None, seed=0, reference_id=None)`：
  - 支持全笛卡尔网格（`sampler="grid"`）及大空间确定性低差异 / 固定种子采样（`sampler="lhs"` / `"seeded"`，纯标准库实现，严禁使用非确定随机流）；
  - `where(params) -> bool` 在构图前执行**零仿真开销的静态剪枝**（如非法显存/并发组合），被剪除组合计入 `cost_accounting.static_pruned`。

### 4.2 原生执行入口（`run_workspace_dse`）

```python
def run_workspace_dse(
    space: DesignSpace,
    build_model: Callable[[dict[str, Any], dict[str, Any]], Model | Workspace],
    extract_metrics: Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], tuple[dict[str, float], dict[str, float | bool | None]]],
    *,
    scenarios: dict[str, dict[str, Any]],
    objectives: Sequence[ObjectiveSpec],
    constraints: Sequence[ConstraintSpec] = (),
    budget_k: int = 1,
    tie_fraction: float = 0.03,
    coarse_builder: Callable[[dict[str, Any], dict[str, Any]], dict[str, float]] | None = None,
    coarse_margin: float = 0.10,
    verify_simpy_sample: int = 0,
    scheduler=HeapScheduler,
    evidence: str = "workspace_des",
    replay_fn: Callable[[Model], dict[str, Any]] | None = None,
) -> dict[str, Any]:
```

核心编排语义：

1. **`model_sha256` 确定性去重缓存**：每次将 `Workspace` 编译为 Schema v1 `Model` 后，按 `model.sha256` 查表；结构与输入完全相同的候选/情景复用已完成的 `replay_with_artifacts` 结果，并统计缓存命中数。
2. **可扩展重放钩子**：默认调用 `infrarig.library.runner.replay_with_artifacts`；允许通过 `replay_fn` 接入 `v0.2B` 的 `run_hybrid_replay`，在不改动 DSE 内核的前提下实现“实测锁底 + 局部解析替换”的混合 DSE。
3. **两阶段粗到细筛选（可选）**：当提供 `coarse_builder` 时，先对全部静态可行组合计算解析/低保真下界或粗估，仅淘汰确定在 `coarse_margin` 保守安全带之外且不处于可行悬崖附近的劣解，并把 `coarse_pruned`、`coarse_wall_s` 与 `exact_wall_s` 分项入账。
4. **自动瓶颈提取与转移归因**：默认从 `report["by_scope"]`、`report["global"]` 与 `actor_reports` 提取主瓶颈摘要（最大 `busy_ns` / `sum_ns` 作用域、`sync_wait_ns`、`ring_backpressure_ns`、`peak_residents` 与等待占比）。跨候选与跨反转边界对比时自动输出 `bottleneck_shifts`（例如 `"compute_scope -> wddm_spill"` 或 `"host_sync_wait -> ring_backpressure"`）。
5. **双后端一致性抽检**：`verify_simpy_sample > 0` 时，自动对短名单与边界邻域内至多 N 个模型额外运行 `SimPyScheduler` 校验与 `HeapScheduler` 结果逐项一致（未安装 SimPy 时显式标记 `"skipped_missing_simpy"`，不静默伪造通过）。

---

## 5. 可重放 JSON 报告（`schema: 1`）与 L1 导出

`run_workspace_dse` 返回纯标准库可序列化字典（`json.dumps(..., sort_keys=True, allow_nan=False)`），脱离 Agent 与原构建脚本可独立审查，核心顶层字段：

| 字段 | 含义 |
|---|---|
| `schema` | 固定为 `1` |
| `space_digest` | 对参数轴、情景、目标、约束与 `model_sha256` 集合的规范化 SHA-256 |
| `evidence_mode` | 证据级别标签（如 `workspace_des`、`hybrid_replay`、`zero_shot_target`） |
| `objectives` / `constraints` | 目标方向、单位、边界与硬/软约束定义 |
| `candidates` / `scenarios` | 全部候选参数与情景快照 |
| `evaluations` | 逐 `(candidate, scenario)` 评估明细（含 `model_sha256`、`status`、`bottleneck`、`eval_wall_s`、`fidelity`） |
| `pareto_by_scenario` | 各情景 `front` / `epsilon_band` / `dominated` / `unresolved` |
| `unanimous_exclusions` | 跨情景一致排除的候选及原因 |
| `consensus_choice` | 严格 `K=1` 唯一推荐或 `null` + 弃权原因 |
| `shortlist` | 预算 `K` 下的 Minimax-Regret 短名单、最坏 Regret、缩减率与求解器标识 |
| `reversal_boundaries` | 1D/2D 连续反转点、可行性悬崖区间与安全裕度 |
| `bottleneck_shifts` | 跨候选与跨反转边界的主瓶颈切换记录 |
| `cost_accounting` | 静态剪枝数、粗筛剪枝数、缓存命中数、精确 DES 次数、总墙钟耗时与双后端校验状态 |

L1 静态导出（零前端依赖，继续延后 L2/L3 Web 画布）：
- `export_dse_markdown(report) -> str`：输出前沿表、一致排除清单、短名单、反转边界与成本账单。
- `export_dse_svg(report, *, x_objective, y_objective) -> str`：输出独立 SVG（双目标约束 Pareto 散点图，或 1D 反转边界 / 2D 相图）。

---

## 6. 验证矩阵与阶段 4 验收准则

| 层次 | 验证对象 | 通过标准 |
|---|---|---|
| **层 1 单元与反例** | `tests/analysis/test_dse.py` | 覆盖严格/并列 Pareto、三值 `unknown` 约束不静默放行、一致排除、`K=1` 诚实弃权、Minimax-Regret 精确枚举 vs 贪心交换、非单调区间多反转点二分定位、SVG/Markdown 导出合法性 |
| **层 2 原生集成** | `tests/library/test_workspace_dse.py` | 直接驱动 `Workspace` / `Model`、`model_sha256` 缓存去重、粗到细安全带剪枝（零误杀真实最优）、瓶颈转移提取、`HeapScheduler == SimPyScheduler` 双后端一致、与 `test_boundaries.py` 兼容、`first_trial.py` 哈希不变 |
| **离线跨结构基准** | 阶段 3 三组已归档数据集 | 在 `experiments/grouped/`（`impl × M`）、`experiments/qwen/`（`chunk × V_cap × spec_accept` 悬崖）、`experiments/colocation/`（`high_watermark × suppress_bps` Pareto + `p95` 悬崖）上与随机 `K` 及固定启发式对比，分列 Regret、候选缩减率与 CPU 求解成本 |
| **前瞻盲测出口**（进入 `v0.3B` 前） | 新多维 RTX 5090 D DSE 盲测 | 冻结后独立实测（如 `chunk × admission_cap × max_total_tokens` 或 2D `QoS watermark × suppress × poll_lag`）：`K`-shot 短名单覆盖最优可行解且 **Regret ≤ 5%**、复测候选缩减 **≥ 50%**、反转边界方向正确 |

---

## 7. 模块清单与验收入口

| 层级 / 产物 | 核心实现与文档 | 验收入口 |
|---|---|---|
| **层 1 · 纯决策与边界内核** | [infrarig/analysis/dse.py](../../infrarig/analysis/dse.py) + [tests/analysis/test_dse.py](../../tests/analysis/test_dse.py) | `pytest tests/analysis/test_dse.py tests/test_boundaries.py` |
| **层 2 · 原生编排器** | [infrarig/library/dse.py](../../infrarig/library/dse.py)（`DesignSpace`、`run_workspace_dse`、`model_sha256` 缓存、两阶段筛选、瓶颈转移、SimPy 抽检）+ [tests/library/test_workspace_dse.py](../../tests/library/test_workspace_dse.py) | `pytest tests/library/test_workspace_dse.py`（含 Heap/SimPy 等价） |
| **离线跨结构基准与独立示例** | [dse_v03a_benchmarks.py](../../experiments/validation/dse_v03a_benchmarks.py) + [constrained_dse.py](../../examples/constrained_dse.py) | `python -m experiments.validation.dse_v03a_benchmarks`、`python -m examples.constrained_dse` |
| **3D 服务前瞻盲测（RTX 5090 D）** | 12 候选空间（`chunk × admission_cap × max_total_tokens`）事前冻结与实机揭晓（[协议](../../experiments/qwen/D3_MULTI_DIM_DSE_PROTOCOL.md) · [报告](../../experiments/qwen/D3_MULTI_DIM_DSE_RESULTS.md)） | `python -m experiments.qwen.d3_multi_dim_dse_study --verify` + `--score` |

---

## 8. 离线跨结构基准结果（与 `[Post-hoc]` 边界扫描分离）

> 以下结果由 [dse_v03a_benchmarks.py](../../experiments/validation/dse_v03a_benchmarks.py) 只读消费已归档数据集生成（总 CPU 耗时 **`0.932 s`**，严格 `allow_nan=False` JSON `175,290 B`）。严格区分**已归档实测/盲测对照**与 **`[Post-hoc]` 1D 解析/闭环边界扫描**；**RTX 5090 D 3D 服务前瞻盲测结果见第 9 节**。

| 数据集（证据类型 · 耗时） | 一致排除与共识 | DSE 短名单缩减与实测 Regret | 随机-K / 固定基线对照 | `[Post-hoc]` 1D 反转与悬崖扫描 |
|---|---|---|---|---|
| **Grouped GEMM · T6 36 点**（回溯 · `mem_lat={128,256,512}` · 含于 `0.032 s`） | 排除 `6/9`（4070）、`8/9`（5090 D） | `K=2`（**`77.8%` 缩减**，`2/9`）：均值 **`1.39%`**、最大 **`3.94%`**（`4070/even=0.75%`、`4070/skew=0.86%`、`5090d/even=3.94%`、`5090d/skew=0.00%`） | 随机 `K=1/2/3` 均值 `24.47% / 8.47% / 4.51%`；`original:4` `98.22%`；`prefetch:8` `1.39%` | — |
| **Grouped GEMM · V2 6 点**（盲测 · `v2_graded` / `v2_extreme` · 含于 `0.032 s`） | `K=1` 弃权（`tie_in_scenario`） | `K=2` 短名单 `['16', '8']`：双形状实测 Regret **`0.00%`** | 随机 `K=1/2` 均值 `3.18% / 1.52%` | — |
| **Qwen4 `service-mixed-cold`**（Gate 3.3a 盲测 · `mt524288_spill_bracket` · `0.704 s`） | 一致排除 `['8192']`（避免 `33.31pp` makespan 损失）；`K=1` 弃权（`scenario_disagreement`） | `K=2` 短名单 `['2048', '4096']`（**`33.3%` 缩减**）：实测 makespan 与 goodput Regret 均 **`0.00%`** | `always_max_8192` makespan `33.314%` / goodput `6.83%`；makespan 随机 `K=1/2` `20.61% / 9.51%` | `V_cap ∈ [0.87, 0.96]`：`8192→2048 @ 0.87129`（`-3.19%`）、`2048→4096 @ 0.89395`（`-0.67%`）、`4096→8192 @ 0.92824`（`+3.14%`），DES 偏差 `max_abs_threshold_diff=0.000025`；`spec_accept_length ∈ [1.0, 6.5]` 的 TPOT `≤20 ms` 悬崖：`4096 @ L=1.092`、`8192 @ L=1.436`、`2048 @ L=1.696` |
| **Colocation `coloc-qos-unseen`**（Gate 3.3b 盲测 · 6 点网格 · `0.195 s`） | Pareto `(be_units ↑, p95_itl_ms ↓)`：`central/pessimistic=['h9.5_s6500', 'h9.5_s3500']`，`optimistic=['h11.0_s3500', 'h9.5_s6500', 'h9.5_s3500']`；一致排除 `['h11.0_s6500', 'h12.5_s3500', 'h12.5_s6500']`；`K=1` 弃权（`scenario_disagreement`） | `K=2` 短名单 `['h11.0_s3500', 'h9.5_s6500']`（**`66.7%` 缩减**）：实测 Regret **`0.00%`** | `coloc_uncontrolled`（不可行，BE `18,269` / p95 `16.460 ms` / sev `98.58%`）；`h12.5_s3500`（不可行，BE `13,650` / p95 `14.310 ms` / sev `33.42%`）；`h9.5_s3500`（可行，Regret `58.06%`）；随机 `K=1` 可行率 `33.3%`（条件 Regret `29.03%`），`K=2` `60.0%`（`25.81%`） | `itl_scale` 闭环扫描（`FlowNetwork` 偏差 `0.0`）：`p95=13.0 ms` 悬崖 `h12.5_s3500` 可行窗 `[0.92316, 0.94191]`、`h11.0_s6500 @ 0.93613`、`h11.0_s3500 @ 0.96559`；反转：`h11.0_s6500→h12.5_s3500 @ 0.92316`、`h12.5_s3500→h11.0_s3500 @ 0.94191`、`h11.0_s3500→h9.5_s6500 @ 0.96559` |

独立工作区示例 [examples/constrained_dse.py](../../examples/constrained_dse.py)（`python -m examples.constrained_dse`）在 `chunk_size × cmd_ring_depth` 2D 网格上完整串联 `static_pruned=1`、保守 Stage-1 `coarse_pruned=6`（跳过 `18` 次 DES）、`model_sha256` 缓存（`cache_hits=61`）、`no_spill`/`moderate_spill`/`heavy_spill` 跨情景反转、`vram_headroom_tokens` 连续 1D 反转二分（`2048→4096 @ 3921`、`4096→8192 @ 7971`）、瓶颈转移归因、SimPy 双后端校验及 L1 Markdown/SVG 导出。

---

## 9. 前瞻多维盲测 DSE 验收结果（RTX 5090 D，`5/5` 全通过）

直接调用原生 `run_workspace_dse(..., budget_k=2, verify_simpy_sample=4)` 对未见 4 并发异长冷前缀负载 `[4096, 8192, 12288, 16384]`（`output=32`）× 12 候选 3D 空间（`chunk ∈ {2048,4096,8192} × cap ∈ {1,2} × max_total_tokens ∈ {131072,524288}`）完成事前冻结（SHA-256 `b57b0f31...`，`simpy_parity=passed`）与 72 轮（`288/288` 冷请求、`0` 失效）随机交错实机揭晓（[D3_MULTI_DIM_DSE_RESULTS.md](../../experiments/qwen/D3_MULTI_DIM_DSE_RESULTS.md)）：

| 出口闸门 / 指标 | 冻结预测 / 实测结果 | 判定 |
|---|---|---|
| **主目标 `K=2` makespan Regret**（`<= 5.0%`） | **`0.000%`**（精准命中真实最优 `8192/cap2/131k = 1743.5 ms`） | **PASS** |
| **复测候选缩减率**（`>= 50.0%`） | **`83.33%`**（`12 → 2` 候选，一致排除 `8/12`） | **PASS** |
| **无溢页区反转（`mt=131072, cap=2`）** | `8192` vs `4096` = **`-2.511%`**（`1743.5` vs `1788.4 ms`，`0` Triton 低内存警告） | **PASS** |
| **溢页区反转（`mt=524288, cap=2`）** | `2048` vs `8192` = **`-24.533%`**（`1949.0` vs `2582.6 ms`，峰值功耗 `520.3→405.5 W`、`16` 次预热 Triton 警告） | **PASS** |
| **跨区组稳定性**（rel MAD `<= 10.0%`） | 全 12 配置 **`0.200%–6.364%`** | **PASS** |
| **12 候选整体预测精度与次目标** | `s_high_spec_central` **`MAPE = 2.563%`**、两两排序准确率 **`97.96% (48/49)`**；次目标 `goodput_rps` `K=2` 短名单 Regret **`2.042%`** | — |
| **对照基线（makespan Regret）** | `always_524k_8192_cap2`: **`48.126%`**；`always_524k_2048_cap2`: `11.786%`；`always_131k_4096_cap1`: `7.595%`；精确 `random_K=2`（66 对）均值 `7.419%`（最坏 `37.071%`） | 显著领先 |

> **诚实边界记录**：次目标 `goodput_rps` 实测最高为 `4096/cap2/524k`（`2.0773 rps`，曾位于 `unanimous_exclusions`，因实机非确定性 FCFS 排队顺序改变 `q0` TTFT 达标率）；且 `extract_bottleneck` 在多阶段 `v3_burst.json` 字典 `by_scope[*]["busy_ns"]` 上需后续补齐聚合，已记入 `v0.3B` 衔接项。
