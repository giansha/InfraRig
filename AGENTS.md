# InfraRig 仓库工作指引

适用于本仓库全部目录。先读[贡献指南](docs/zh/CONTRIBUTING.md)和[协作行为准则](docs/zh/CODE_OF_CONDUCT.md)。工程师与 Agent 采用同一套验收标准。

- 开始时查看 Git 状态及相关差异，按[工程组织](docs/zh/DEVELOPMENT.md)定位改动，保留其他协作者的工作区与未提交变更。
- 建模前查阅[项目原理](docs/zh/INFERENCE_SIMULATION_PRINCIPLES.md)、[工作区指南](docs/zh/WORKSPACE.md)、[模型库规范](docs/zh/MODEL_LIBRARY.md)、[外部仿真器源码调研](docs/research/zh/SIMULATOR_SURVEY.md)与相关[离线实验](experiments)。优先在独立工作区组合标准组件与 `@subsystem`，缺失行为先经 `Workspace(extra=...)` 局部验证，用可观察偏差解释每次局部细化。涉及执行语义或 Model JSON 契约时对照[核心契约](docs/zh/CORE_CONTRACT.md)。
- 遇到现有积木无法覆盖的建模机制时，须按[优先参考业界标杆仿真器实现](docs/zh/CONTRIBUTING.md#优先参考业界标杆仿真器实现)先核查对应标杆开源仿真器的上游源码实现——单卡算子与微架构优先查 **GPGPU-Sim / Accel-Sim**，主机提交与异步背压优先查 **gem5**，推理调度与主机开销拆分优先查 **Vidur**，共享资源非线性争用与故障剖面优先查 **SimGrid**，多维集合通信与混合轨迹 DAG 优先查 **ASTRA-sim v2.0**，混部 QoS 闭环压制与在线迁移优先查 **Koordinator / ColocationSim / Llumnix**——从中抽离轻量、可检验的结构不变量（禁止引入周期级执行、运行期动态 trace 强依赖或无外推力的纯黑盒回归替代物理先验）。
- 新增或修改任何建模模块、算子、硬件/量化推导、调度器或研究原型时，必须在对应实现的英文 docstring 中按[数学模型文档规范](docs/zh/CONTRIBUTING.md#清晰记录数学模型与边界)写清公式、文献/工程出处、适用范围以及简化与忽略项，并与 `param_specs` 保持逐字一致。
- 按[验证范围](docs/zh/CONTRIBUTING.md#按改动范围验证)运行检查，交接时明确区分实测、预测、未验证项及重跑入口。规划方向查阅[路线图](docs/zh/ROADMAP.md)。
