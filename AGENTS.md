# InfraRig 仓库工作指引

适用于本仓库全部目录。先读[贡献指南](docs/zh/CONTRIBUTING.md)和[协作行为准则](docs/zh/CODE_OF_CONDUCT.md)。工程师与 Agent 采用同一套验收标准。

- 开始时查看 Git 状态及相关差异，按[工程组织](docs/zh/DEVELOPMENT.md)定位改动，保留其他协作者的工作区与未提交变更。
- 建模前查阅[项目原理](docs/zh/INFERENCE_SIMULATION_PRINCIPLES.md)、[工作区指南](docs/zh/WORKSPACE.md)、[模型库规范](docs/zh/MODEL_LIBRARY.md)与相关[离线实验](experiments)。优先在独立工作区组合标准组件与 `@subsystem`，缺失行为先经 `Workspace(extra=...)` 局部验证，用可观察偏差解释每次局部细化。涉及执行语义或 Model JSON 契约时对照[核心契约](docs/zh/ARCHITECTURE_V01.md)。
- 新增或修改任何建模模块、算子、硬件/量化推导、调度器或研究原型时，必须在对应实现的英文 docstring 中按[数学模型文档规范](docs/zh/CONTRIBUTING.md#清晰记录数学模型与边界)写清公式、文献/工程出处、适用范围以及简化与忽略项，并与 `param_specs` 保持逐字一致。
- 按[验证范围](docs/zh/CONTRIBUTING.md#按改动范围验证)运行检查，交接时明确区分实测、预测、未验证项及重跑入口。规划方向查阅[路线图](docs/zh/ROADMAP.md)。
