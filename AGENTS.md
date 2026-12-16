# InfraGYM 仓库工作指引

适用于本仓库全部目录。先读[贡献指南](CONTRIBUTING.md)和[协作行为准则](CODE_OF_CONDUCT.md)。工程师与 Agent 采用同一套验收标准。

- 开始时查看 Git 状态及相关差异，按[工程组织](docs/DEVELOPMENT.md)定位改动。保留其他人的工作。
- 建模前查阅[项目原理](INFERENCE_SIMULATION_PRINCIPLES.md)、[工作区指南](docs/WORKSPACE.md)、[模型库规范](docs/MODEL_LIBRARY.md)、[组件指南](M2_COMPONENTS.md)和相关实验。优先在独立工作区组合标准组件与 `@subsystem`，缺失行为先经 `Workspace(extra=...)` 局部验证，用可观察偏差解释每次局部细化。涉及执行语义时对照[核心契约](ARCHITECTURE_V01.md)。
- 按[验证范围](CONTRIBUTING.md#按改动范围验证)运行检查，交接时列明实测、预测、未验证项及重跑入口。当前进度查阅[路线图](ROADMAP.md)。
