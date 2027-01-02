<div align="center">

中文 | [English](../en/DEVELOPMENT.md)

</div>

# 代码组织与扩展约定

仓库使用 Python 的平铺包布局，根目录下的 `infrarig/` 是唯一可安装的运行库，可在源码目录直接运行 `python -m infrarig`。`setuptools` 只收录 `infrarig` 及其子包，实验、数据、示例与测试保留在源码仓库中。

## 按职责定位代码

| 路径 | 职责 | 约束 |
|---|---|---|
| [infrarig/core](../../infrarig/core) | 虚拟时间、事件环、容量租约、可见性、有理数求解器（`Flow.max_rate` 封顶、`ResourcePolicy` 的 `shared`/`fatpipe`/`nonlinear` 并发策略）、调度器 | 仅依赖标准库、同层模块及按需加载的 SimPy；内核不了解实验、推理框架和数据文件 |
| [infrarig/components](../../infrarig/components) | 按结构尺度分层的 6 个动态 Actor 子包（与 `library/blocks/` 1:1 对齐）：`operators/`（算子级）、`execution/`（线程与执行流级）、`device/`（卡级调度与缓存）、`comm/`（通信与集合通信级）、`cluster/`（集群控制、在线 KV 迁移与 `xPyD` PD 路由，原 `comm/cluster_control.py` 保留向后兼容重导出）、`workloads/`（可配置流量源与 `drivers.py` 驱动，含 7 个源/驱动统一导出） | 通过 Effect 请求共享状态变化；资源角色去厂商化（`compute` / `memory`）；禁止反向导入 `infrarig.library`；模型实现须附带完整英文四要素数学 docstring |
| [infrarig/assembly](../../infrarig/assembly) | 类型与绑定契约、静态校验、从 JSON 构造运行实例与局部子图展开（`expand`） | `contracts.py` 定义数据契约，`validation.py` 产生装配计划，`model.py` 负责模型快照和实例化；校验通过后才调用组件工厂 |
| [infrarig/analysis](../../infrarig/analysis) | 只读区间归并、作用域统计、`v0.2B` 混合轨迹回放与最早分歧定位（`hybrid_replay.py`）、历史外部回调辅助（`first_trial.py`，为 Strata/EvoEngine 冻结哈希保留）、`v0.3A` 纯决策/边界内核（`dse.py`，见 [CONSTRAINED_DSE.md](CONSTRAINED_DSE.md)）、`v0.3B` 纯结构 Diff / 假设证伪 / VoI 探针与审阅报告内核（`research.py`，见 [MIGRATION_AND_REVIEW.md](MIGRATION_AND_REVIEW.md)）、`v0.5c` What-If 关键路径净空 / 因果差分 / 外推漂移护栏与台账内核（`whatif.py`，见 [WHATIF_SANDBOX.md](WHATIF_SANDBOX.md)）与标准观测导出（Perfetto Trace JSON、分层 Mermaid / DOT 拓扑与纯 SVG 泳道） | 不读取目标框架原始文件，不改变调度，禁止反向导入 `infrarig.library` |
| [infrarig/pipeline](../../infrarig/pipeline) | 内置有界暂存流水线的工厂注册、策略替换与重放 | `registry.py` 组装组件，`runner.py` 负责执行与报告；通用装配与 CLI 不强绑定该单一模型 |
| [infrarig/library](../../infrarig/library) | [工作区与目录](WORKSPACE.md)：按层级索引的 6 个标准积木模块（`blocks/`，与 `components/` 1:1 对齐）、3 尺度静态资源与硬件模板（`hardware/`：`base.py` 亚卡原语、`DeviceSpec` / `NodeSpec`、`devices.py` `GPU`/`NPU`/`TPU`）、量化与架构推导（`quant.py` / `arch.py`）、算子微基准标定存储（`calibration.py`）、`Workspace` / `@subsystem` 编译与 `refine`、`v0.3A` 原生 DSE 编排器（`dse.py`，见 [CONSTRAINED_DSE.md](CONSTRAINED_DSE.md)）、`v0.3B`/`v0.5b` 研究辅助工具（`research.py`，见 [MIGRATION_AND_REVIEW.md](MIGRATION_AND_REVIEW.md) 与 [CLUSTER_AND_MIGRATION.md](CLUSTER_AND_MIGRATION.md)）及 `v0.5c` What-If 工作区沙盘运行器（`whatif.py`，见 [WHATIF_SANDBOX.md](WHATIF_SANDBOX.md)） | 提供稳定的构图接口、可扩展 `DeviceSpec` / `NodeSpec` 与按层级索引的目录；业务拓扑、连接选择、策略与测量值留在用户文件；`blocks/` 须带简洁英文 docstring 并交叉引用底层数学模型实现 |
| [infrarig/research](../../infrarig/research) | 面向外部 Coding Agent 与工程师的机器可读研究 CLI（`python -m infrarig.research`：`diff` / `migrate-audit` / `probe-plan` / `render-report` / `headroom` / `whatif-report`） | 纯标准库 `argparse`，协调 `analysis.{research,whatif}` 与 `library.{research,whatif}`，保持硬件描述去厂商化 |
| [experiments](../../experiments) | 特定系统的离线研究、采样口径、代价假设、实测切片与留出验证 | 仅通过公共接口调用仿真能力；原始大文件留在来源端，离线运行不依赖 GPU 或外部服务 |
| [examples](../../examples) 和 [review](../../review) | 可复制的独立工作区示例、小规模基准与核验脚本 | 不作为运行库的隐式依赖 |
| [tests](../../tests) | 各层单元测试、跨层验收、实测切片一致性 | `integration/` 验证公共行为，`research/` 仅使用小型切片或合成数据；分层检查见 [test_boundaries.py](../../tests/test_boundaries.py) |
| [docs](../../docs) | 分角色文档：`zh/` 与 `en/`（面向用户的指南、架构契约与开发规范，中英 1:1 对应）、`research/`（外部源码调研、模型充分性与诊断报告）、`archive/`（历史讨论与兼容归档） | `README.md` / `README.md` 保持纯用户视角；研发阶段与实证记录统一留在 `ROADMAP.md` 与 `docs/research/` |

## 新增一个系统

个人工作区可在仓库外单个 Python 文件维护，参考[工作区指南](WORKSPACE.md)。若要将带观测与评分的研究纳入本仓库，按如下分工组织：

1. 在 `experiments/<system>/` 下添加独立包。`extract.py` 只做只读采集、字段校验、单位换算和去敏，保留原始路径、摘要、配置和计时口径，输出 `data/observations.json`。
2. 先用 `python -m infrarig.library` 与 `--templates` 查组件和资源模板，并对照[贡献指南 · 标杆仿真器参照](CONTRIBUTING.md#优先参考业界标杆仿真器实现)与[外部仿真器源码调研](../research/zh/SIMULATOR_SURVEY.md)确认是否已有成熟机制可抽离复用。在 `graph.py` 中用 `Workspace` 与 `@subsystem` 组装系统；需要新运行时行为时在 `model.py` 实现并通过 `Workspace(extra=...)` 显式传入，单个系统的参数、策略或缓存语义留在实验目录内。
3. 在 `study.py` 明确划分校准、诊断与留出集合，分别计算预测与误差。变更留出目标值时，模型预测必须保持不变，同时核对总耗时与关键轨迹分解。
4. 在两个系统或独立反例中核实共性后再提取为运行库组件。若需扩展内核语义，须同时给出当前原语无法维持的不变量与最小反例。

## 公共入口约定

公开支持导入 `import infrarig as g`、`infrarig.assembly`、`infrarig.pipeline`、`infrarig.analysis`、`infrarig.library` 以及执行 `python -m infrarig` 与安装后的 `infrarig` / `infrarig.library` CLI：

| 用途 | 推荐入口 |
|---|---|
| 仿真内核与核心数据类型 | `from infrarig import Simulation, HeapScheduler, SimPyScheduler, Flow` |
| 速率求解与核内组件接口 | `from infrarig.core.rates import FlowNetwork` |
| 底层状态机与缓存原语 | `from infrarig.components import SlotCache, StreamQueue, admission, staging, compute` |
| 工作区构图与分层积木 | `from infrarig.library import Workspace, subsystem, GPU, NPU, TPU, NodeSpec, DType, QuantPolicy, ModelArch, derive_layer_params` 及 `infrarig.library.blocks` |
| 算子微基准标定规划与读取 | `from infrarig.library import CalibrationStore, BenchPlan, build_bench_plan, run_microbench` |
| 混合轨迹回放与最早分歧定位（`v0.2B`） | `from infrarig.analysis.hybrid_replay import TraceSpan, HybridSpanOverride, check_trace_clock_domain, run_hybrid_replay, localize_earliest_divergence` |
| 原生约束 DSE（层 1 内核与层 2 编排） | `from infrarig.analysis.dse import ObjectiveSpec, ConstraintSpec, EvaluationRecord, pareto_frontier, select_shortlist, scan_reversal_boundaries, scan_2d_phase_diagram, export_dse_markdown, export_dse_svg`、`from infrarig.library.dse import DesignAxis, DesignSpace, extract_bottleneck, detect_bottleneck_shifts, run_workspace_dse` |
| 确定性研究工具箱与审阅 CLI（`v0.3B`） | `from infrarig.analysis.research import model_diff, HypothesisSpec, ObservationAnchor, ProbeCandidate, evaluate_hypotheses, plan_discriminating_probes, build_research_report, export_research_markdown, export_research_svg`、`from infrarig.analysis.uncertainty import DiscreteDistribution, UncertainFactor, spec_accept_distribution, spec_accept_factor, sparse_attention_factor, tile_union_factor_spec, build_no_prior_scenarios, summarize_uncertainty_sensitivity, export_uncertainty_markdown, export_uncertainty_svg`、`from infrarig.library import DraftMemorySpec, estimate_draft_memory_bytes, ModelProfile, audit_model_migration, VariantSpec, run_research_study, run_uncertainty_sensitivity`、`python -m infrarig.research` |
| 集群控制、在线迁移与 `xPyD` 路由（`v0.5b`） | `from infrarig.components.cluster import qos_controller, qos_escalation_controller, fault_profile, live_kv_migrator, pd_router, pd_prefill_endpoint, pd_decode_endpoint`、`from infrarig.library.blocks import live_kv_migrator, qos_escalation_controller, pd_router, pd_prefill_endpoint, pd_decode_endpoint, migration_driver` |
| 集群 EP 均衡与静态 PD 基线辅助（`v0.5b`） | `from infrarig.library import EPStragglerProfile, derive_ep_straggler_profile, derive_rank_skew_ns, StaticPDRatioCandidate, StaticPDSizingResult, estimate_static_pd_sizing` |
| What-If 反事实沙盘与关键路径净空（`v0.5c`） | `from infrarig.analysis.whatif import analyze_critical_path_headroom, compare_trial_delta, CalibrationAnchorSpec, CalibrationEnvelope, audit_extrapolation_drift, TrialRecord, WhatIfLedger, export_whatif_markdown, export_whatif_svg`、`from infrarig.library import WhatIfSandbox`、`python -m infrarig.research headroom` / `whatif-report` |
| 离线真实系统研究 | `experiments.strata`、`experiments.qwen`、`experiments.grouped`、`experiments.colocation`、`experiments.cluster`、`experiments.whatif`（CLI 入口 `python -m experiments`） |

## 验证

在仓库根目录执行。默认堆调度器仅依赖 Python 标准库；完整回归测试另附 SimPy 与代码检查：

```powershell
uv run --no-project --with pytest --with simpy==4.1.2 python -m pytest -q
uv run --no-project --with pytest python -m pytest -q
uv run --no-project --with ruff ruff check infrarig experiments examples review tests
uv run --no-project --with ruff ruff format --check infrarig experiments examples tests
uv build --wheel
```

发布构建时应检查 wheel 的模块清单，并从源码目录外验证安装后的导入与 CLI 重放。离线实验切片与研究修订须保持独立可追溯提交。
