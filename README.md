# InfraGYM

InfraGYM 面向推理系统的离散事件建模和调优研究。工程师或 Agent 可以用 Python 描述组件行为，内核统一处理共享资源、并发工作、取消和可见性。

**v0.1 开发包 `0.1.0.dev6`（含分层模型库、异构硬件抽象、开环/闭环流量源与可视化导出），M3 进行中。** 先读[工作区指南](docs/WORKSPACE.md)。把[算子流](examples/operator_stream.py)、[多卡 MoE](examples/moe_ep.py)、[异构硬件混合 MoE](examples/hybrid_moe_serving.py)、[连续组批](examples/continuous_batching.py)、[闭环多轮混部](examples/closed_loop_serving.py)、[分层缓存](examples/tiered_kv_cache.py)、[MoE TBO](examples/moe_tbo.py)或[PD 分离](examples/pd_disagg.py)复制到自己的目录，从分层标准库导入组件与硬件抽象（`GPU` / `NPU` / `TPU` / `NodeSpec`、`DType` / `QuantPolicy`），直接在自己的 Python 文件里写选路、连接、开环/闭环流量与实验条件。`@subsystem` 可将局部接线封装为可复用的子图，编译产物保留层次元数据并支持导出 Perfetto Trace、Mermaid/DOT 拓扑与纯 SVG 时间线。

```powershell
python -m examples.operator_stream
python -m examples.moe_ep
python -m examples.hybrid_moe_serving
python -m examples.continuous_batching
python -m examples.closed_loop_serving
python -m examples.tiered_kv_cache
python -m examples.moe_tbo
python -m examples.pd_disagg
python -m examples.moe_ep --case thread --save-model "$env:TEMP\my-ep.json"
python -m infragym "$env:TEMP\my-ep.json" --export-trace "$env:TEMP\moe.perfetto.json" --export-mermaid "$env:TEMP\moe.mmd" --export-svg "$env:TEMP\moe.svg" --collapse dispatch --collapse combine
```

多卡示例使用合成硬件和负载，只包含一个专家并行层；异构混合 MoE 示例使用公开硬件规格与默认效率先验，属于实测前推演。Strata 和 SGLang 的实测研究在独立的 [experiments](experiments) 目录运行。详见[工程组织与扩展约定](docs/DEVELOPMENT.md)和[研究与开发路线](ROADMAP.md)。

运行 `python -m infragym.library`（或 `python -m infragym.library --layer operator` / `python -m infragym.library grouped_moe_op@1`）查询[模型目录与组合模板](docs/MODEL_LIBRARY.md)。运行 `python -m experiments.strata.refine` 对照[Strata 预取窗口的三种粒度](docs/M3_STRATA_OVERLAP.md)，检查重叠时间、分项偏差和总耗时。该研究使用同一套公开组件，可导出 JSON 独立重放。

运行 `python -m experiments` 可离线复核两条单卡研究线。见 [M3 首轮实验结果](docs/M3_BASELINES.md)，其中单列了校准范围、留出误差和模型未能解释的现象。

参与开发请从[贡献指南](CONTRIBUTING.md)开始。人和 Agent 遵循同一份[协作行为准则](CODE_OF_CONDUCT.md)。[AGENTS.md](AGENTS.md) 提供仓库内的任务入口。

## 运行第一个组件模型

在根目录运行以下命令，使用同一份[合成负载](examples/staging.json)比较两种准入策略，再将共享资源子图替换为逐任务独占估计。

```powershell
python -m infragym examples/staging.json
python -m infragym examples/staging.json --policy shortest_compute
python -m examples.compare_granularity
```

在可同时准入两笔任务时，独占估计给出 FIFO 14 ms、最短计算优先 18 ms。显式建模共享链路和唯一计算引擎后，两项分别为 19 ms 和 18 ms，优选策略发生反转。[M2 组件指南与验收记录](M2_COMPONENTS.md)包含完整解释、保存与重放命令、接口契约和 Python 自定义策略示例。这些数字来自合成模型。

## 运行测试和 M1 候选比较

在项目根目录使用 Python 3.11 或更高版本。默认堆后端只依赖标准库。以下命令通过 uv 在临时环境中运行测试和候选比较，不改动全局 Python。

```powershell
uv run --no-project --with pytest --with simpy==4.1.2 python -m pytest -q
uv run --no-project --with simpy==4.1.2 python -m review.m1_sweep
```

已有虚拟环境时，推荐先执行 `python -m pip install -e ".[test]"`（之后可在任意目录直接运行自己的工作区脚本 `python my_model.py`，也可用 `python -m pytest -q`；只装 pytest 会跳过 SimPy 相关项）。若未安装而直接在源码树子目录试跑脚本，请在仓库根目录使用 `python -m my_dir.my_model` 或设置 `PYTHONPATH=.`。仅需运行库时使用 `python -m pip install .`，需要第二种调度器时使用 `python -m pip install ".[simpy]"`。安装后可直接用 `infragym examples/staging.json`。装配 API 可从包顶层导入 `Model / ComponentType / Port / Binding`。

## 最小模型

两笔传输各 100 MB，共享 20 GB/s 的出口，第二笔晚到 2 ms。下面的计算用字节、纳秒和字节/ns。换成 `g.SimPyScheduler` 可复用同一份模型。

```python
import infragym as g

MS = MB = 1_000_000

def transfer(state, event, view):
    if isinstance(event, g.Message):
        work = g.Flow(100 * MB, (("link", 1),))
        return state, (g.Start(event.payload, work),)
    if isinstance(event, g.Finished):
        return (*state, (event.activity_id, view.now / MS)), ()
    raise RuntimeError(event)

sim = g.Simulation(flows={"link": 20}, scheduler=g.HeapScheduler, trace=True)
sim.component("sender", transfer, initial=(), flows=("link",))
sim.send(0, "sender", "A")
sim.send(2 * MS, "sender", "B")
result = sim.run()
assert result.reason == "Completed"
assert result.states["sender"] == (("A", 8), ("B", 10))
assert sim.progress[2 * MS]["A"] == (60 * MB, 10)
```

到 2 ms 时，A 已发送 40 MB。随后两者各分得 10 GB/s，A 在 8 ms 完成，B 用恢复的 20 GB/s 再发送 2 ms。过期的 5 ms 和 12 ms 预测不会触发回调或延长运行。

## 接口导览

| 入口 | 用法与边界 |
|---|---|
| [Simulation](infragym/core/kernel.py) | 每次实验新建实例。`component` 注册回调、初态和可见的 `pools / flows / sources`，`controls` 授予速率变更权。`connect` 连接端口。`send / control / observe` 在运行前登记外部输入、控制与快照 |
| [组件事件](infragym/core/events.py) | 回调返回新私有状态和有序意图元组。时间、容量供给和工作量用整数或 `Fraction`。消息载荷可用标量、`ObjectRef` 和它们组成的元组 |
| [容量与租约](infragym/core/capacity.py) | 用全局唯一的 `(请求名, 尝试号)` 申请资源。收到 `Granted` 才能使用租约。释放使用权和退还对象分别调用 `Release`、`Retire` |
| [视图和可见性](infragym/core/visibility.py) | `view` 只在回调内有效。`view.read` 未声明来源时抛错，有权限但缺少报告时返回 `None`。`query` 只查询，`Await` 登记等待。端口传递对象引用不会自动授予访问权 |
| [速率求解](infragym/core/rates.py) | 用 `solver=` 替换策略。只有显式声明 `component_local=True` 的策略可按连通分量求解。参考策略按活动速率与权重之比公平分配 |
| [调度器](infragym/core/schedulers.py) | 传入无参构造器。默认 `HeapScheduler`。两种队列共用内核、仲裁和速率求解逻辑 |
| 运行产物 | `result` 保留终态、回执与输入顺序、资源归属、完成区间、可见版本和终止原因。`trace=True` 另记 `sim.trace` 和 `sim.progress`。停滞时检查 `waiting` 和容量等待环 `wait_cycle`，零时循环时检查最近的交付序列 |

[核心契约](ARCHITECTURE_V01.md)规定了语义次序。[反例测试](tests/integration/test_minimal_counterexamples.py)给出更完整的组件写法。C2 展示部分预留，C3 展示在途退役，C8 展示写入、可见和等待的区别。[扩展用例](tests/core/test_kernel.py)还演示了跨端口交接对象后等待、借用、读取的完整过程。

## M1 验收记录

2026-12-14，在 Windows、CPython 3.12.4、pytest 9.0.3、SimPy 4.1.2 环境运行完整套件，**100 项通过，无跳过**。数量含参数化变体与单元测试。验收以以下可观察行为为准。

- [C1–C9](tests/integration/test_minimal_counterexamples.py)中的每个场景先用全局求解、逐微步重算、关闭详细轨迹的标准库堆生成基准，再与局部重算、同刻合并求解的两种调度器及其开关轨迹结果做结构化相等比较。手算断言独立检查胜者、代次、速率、时刻、可见性和决策。额外的 C9 用三个固定种子混合申请、取消、流量争用和延迟快照。
- [容量测试](tests/core/test_capacity.py)与[内核测试](tests/core/test_kernel.py)覆盖授权撤销、在途租约、重复完成、单槽覆盖后旧版失效、同批发布与释放、停滞和零时循环。合并求解的对照模型在同刻分两轮启动两个活动，求解由两次降为一次，完成时刻均为 10 ns。
- [速率测试](tests/core/test_rates.py)包括 175 步固定种子的动态差分，比较每步速率、剩余量和有效定时器。局部与全局共用有理数注水算法。该差分主要检验分量划分和失效处理，公平公式另由手算案例检验。
- [调度器测试](tests/core/test_schedulers.py)覆盖队首重排、分数时间与拒绝回到过去。SimPy 适配器在独立环境中将 `(rank, seq)` 映射到优先级。公开的 `peek()` 只有物理时刻，因此完整键的读取依赖 4.1.2 的内部队列格式。升级时重跑本套测试。

### 一轮候选比较

[合成实验](review/m1_sweep.py)用 48 笔各 100 MB 的请求，每 2 ms 到达一笔，共享 20 GB/s 出口。每三笔中有一笔还使用同一个 4 GB/s 的慢接收端。比较四种同时在途上限，按平均请求延迟排序，平局再比较全部完成的时刻。

| 在途上限 | 平均延迟（模拟 ms） | 全部完成（模拟 ms） |
|---:|---:|---:|
| 8 | 141.858 | 400 |
| 4 | 153.382 | 400 |
| 2 | 161.292 | 400 |
| 1 | 245.500 | 560 |

两种后端的四组精确结果和排序相同。预热后交替运行 9 轮，每轮包含四次建模、仿真和排序。标准库堆墙钟中位数 **61.20 ms**，范围 59.94–62.00 ms。SimPy 中位数 **64.30 ms**，范围 62.29–67.22 ms。这是本机一次短实验。默认使用标准库堆以减少依赖，保留 SimPy 用于对照。上述时间不能推断真实服务延迟、集群吞吐或大规模搜索的加速收益。

### 复用与限制

- 本轮对 SimGrid 做了文档层面的复用评估，未安装或执行该后端。[LMM 模型](https://simgrid.org/doc/latest/Models.html#lmm-based-models)的线性约束、活动剩余量与最近完成事件适合作对照。[官方求解器说明](https://simgrid.org/doc/latest/Configuring_SimGrid.html#solver)区分 `maxmin`、`fairbottleneck` 和 `bmf`。若接入，先在 C5、C6 和异构系数案例中对齐工作单位、权重和网络附加开销，分别验证速率与完成顺序。
- 模型回调和求解器是受信任的 Python 代码。组件须显式声明实际使用的租约、单位、归一化权重和依赖。M1 未实现不可信代码隔离、完整静态装配检查或自动推断隐式访问。
- M1 保留完整运行摘要，时刻推进会结算全部活跃流，局部求解只缩小需要重新分配速率的范围。发布与等待目前按集合扫描。进一步优化应以代表性模型实测为依据。
- 单对象只表示一版物理内容。所有权移交、写租约原子降级、设备队列和可复用状态池待具体组件需求验证。M1 未引入框架专属语义，也未用真实推理任务检验预测精度。
