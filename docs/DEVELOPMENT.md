# 代码组织与扩展约定

仓库使用 Python 的平铺包布局，根目录下的 `infragym/` 是唯一可安装的运行库。这样可以保留从源码目录直接运行 `python -m infragym` 的工作方式。setuptools 只收录 `infragym` 及其子包。实验、数据、示例、测试和评审探针均留在仓库中。

## 按职责定位代码

| 路径 | 放在这里 | 约束 |
|---|---|---|
| [infragym/core](../infragym/core) | 时间、事件、授权、可见性、求解器、调度器 | 仅依赖标准库、同层模块及按需加载的 SimPy。内核不了解实验、推理框架和数据文件 |
| [infragym/components](../infragym/components) | 按结构尺度分层的可复用回调与状态机：`operators/`（算子级）、`execution/`（线程与执行流级）、`device/`（卡级调度与缓存）、`comm/`（通信与集合通信级）、`workloads/`（可配置流量源） | 通过 Effect 请求共享状态变化；资源角色去厂商化（`compute`/`memory`）；不反向导入 `infragym.library` |
| [infragym/assembly](../infragym/assembly) | 类型与绑定契约、静态校验、从 JSON 构造运行实例 | `contracts.py` 定义数据契约，`validation.py` 产生装配计划，`model.py` 负责模型快照和实例化。校验通过后才调用组件工厂 |
| [infragym/analysis](../infragym/analysis) | 只读区间归并、轨迹统计与面向人的标准导出（Perfetto Trace JSON、分层 Mermaid/DOT 拓扑与纯 SVG 泳道） | 不读取目标框架的原始文件，不改变调度，不反向导入 `infragym.library` |
| [infragym/pipeline](../infragym/pipeline) | 内置有界暂存模型的工厂注册、替换策略与重放 | `registry.py` 组装组件，`runner.py` 负责该模型的运行与报告。通用装配不依赖这个具体模型 |
| [infragym/library](../infragym/library) | [模型目录、异构硬件抽象（`hardware/`）、量化与架构推导（`quant.py`/`arch.py`）、分层构块（`blocks/`）、工作区与局部替换](WORKSPACE.md) | 提供稳定的构图接口、可扩展的 `DeviceSpec`/`NodeSpec` 与按层级索引的目录。业务拓扑、连接选择、实验策略和目标系统的测量值留在用户文件。下层模块不反向导入目录 |
| [experiments](../experiments) | 特定系统的离线研究、采样口径、代价假设、实测切片和留出验证 | 只通过库的公共接口调用仿真功能。原始大文件留在来源仓库 |
| [examples](../examples) 和 [review](../review) | 可复制的最小示例、早期性能探针和对照工作量 | 不作为运行库的隐式依赖 |
| [tests](../tests) | 各层单元测试、跨层验收、实测切片一致性 | `integration/` 验证公共行为，`research/` 只使用小型样本或合成数据。分层检查见 [test_boundaries.py](../tests/test_boundaries.py) |

## 新增一个系统

个人工作区可在仓库外维护，单个 Python 文件即可。参考[工作区指南](WORKSPACE.md)。若要将带观测和评分的研究纳入本仓库，按下面的分工维护。

1. 在 `experiments/<system>/` 下添加独立包。`extract.py` 只做只读采集、字段校验、单位换算和去敏，保留原始路径、摘要、配置和计时定义。输出 `data/observations.json`。
2. 先用 `python -m infragym.library` 查组件，用 `--templates` 查资源模板。在 `graph.py` 中用 `Workspace` 和普通 Python 组装系统，重复子图可用 `@subsystem` 封装。若需新运行行为，在 `model.py` 中实现并通过 `Workspace(extra=...)` 显式传入。单个系统的参数、策略或缓存语义先留在对应实验内。
3. 在 `study.py` 指定校准、诊断和留出记录，单独计算预测与误差。改变留出目标后预测必须不变。总耗时与分解轨迹都要校验。
4. 用两个系统或独立反例核实共同行为后，再将相应逻辑提升为库组件。提出新内核语义时同时提供现有原语无法维持的不变量和最小反例。

## 接口迁移

保留 `import infragym as g`、`infragym.assembly`、`infragym.pipeline`、`infragym.analysis`、`python -m infragym` 和安装后的 `infragym` 命令。直接导入旧内部文件的代码需按新目录调整。优先通过公开的包入口导入。

| 原路径示例 | 推荐入口 |
|---|---|
| `from infragym.kernel import Simulation` | `from infragym import Simulation` |
| `from infragym.rates import FlowNetwork` | `from infragym.core.rates import FlowNetwork`，供内核开发者使用 |
| `from infragym.stages import staging` | `from infragym.components import staging` |
| 早期 M3 草稿中的 `infragym.strata`、`infragym.qwen` | `experiments.strata.model`、`experiments.qwen.model` 及各自的 `study` 模块 |

## 验证

在仓库根目录执行。默认堆运行只需要标准库。下列完整回归命令另带 SimPy。

```powershell
uv run --no-project --with pytest --with simpy==4.1.2 python -m pytest -q
uv run --no-project --with ruff ruff check infragym experiments examples review tests
uv run --no-project --with ruff ruff format --check infragym experiments examples tests
uv build --wheel
```

检查 wheel 的模块清单，并从工作区之外验证安装后的 CLI。独立研究包须由源码仓库运行。历史评审探针和基线文件的内容应可追溯，实验修订另做提交。
