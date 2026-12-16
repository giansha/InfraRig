# M2 组件装配与重放

**2026-12-14 · v0.1 开发包 `0.1.0.dev3`**。M2 检验能否从同一份负载和组件图启动仿真、替换策略或子图，并在另一个进程中重放。[示例负载](examples/staging.json)是构造的四笔任务，所有参数均为假设。

## 复现

在项目根目录使用 Python 3.11 或更高版本。内置队列和默认堆后端不需要安装外部包。

```powershell
python -m infragym examples/staging.json
python -m infragym examples/staging.json --policy shortest_compute --save-model "$env:TEMP/infragym-shortest.json"
python -m infragym "$env:TEMP/infragym-shortest.json"
python -m examples.compare_granularity
```

前两条命令分别运行 FIFO 和最短计算优先，第二条另存生效的配置。第三条只读取另存的 JSON。第四条用显式注册的 Python 组件替换一段子图。可用以下命令在独立环境复核双后端与完整测试。

```powershell
uv run --no-project --with simpy==4.1.2 python -m infragym examples/staging.json --backend simpy
uv run --no-project --with pytest --with simpy==4.1.2 python -m pytest -q
```

安装 wheel 后，内置模型只需带走 JSON 文件并用 `python -m infragym <文件>` 运行。自定义 Python 扩展需同时提供源代码及其版本，由使用者显式注册。加载器不会执行 JSON 指定的导入或 Python 表达式。

## 组件与对象

```mermaid
flowchart LR
    W["外部到达"] -->|"arrive"| Q["准入队列"]
    Q -->|"dispatch"| S["准备与异步传输"]
    S -->|"handoff · 分配引用与版本"| G["等待数据与计算"]
    G -->|"consumed · 消费结束"| S
    S -->|"credit · 归还名额"| Q
    S -.-> R["暂存池 · 2 槽"]
    G -.-> R
    S -.-> L["共享链路 · 1 B/ns"]
    G -.-> E["计算引擎 · 1 个"]
```

| 类型 | 组件的承诺 | 实现 |
|---|---|---|
| `admission@1` | 同一微步的输入先汇集，再从等待队列选择任务。发出任务即占用名额，收到对应 `credit` 才归还 | [admission.py](infragym/components/device/admission.py) |
| `staging@1` | 取得槽位后开始准备，随后在共享链路传输。发起传输时告知消费者对象身份，传输完成后释放写租约，收到消费确认后退役该分配 | [stages.py](infragym/components/device/stages.py) |
| `compute@1` | 收到引用后等待指定版本可见，联合申请读租约和计算引擎。计算完成时释放两项访问，回收引擎并确认消费 | [stages.py](infragym/components/device/stages.py) |

**名额、槽位和计算引擎分别计数。** 名额属于调度器，槽位从准备开始一直保护到消费结束。多笔已准入任务可等待同一资源。策略只控制准入顺序，资源授权仍遵循[第 4 节仲裁规则](ARCHITECTURE_V01.md#4-申请回执与容量租约)。例如同刻准入数超过空槽数时，先准入的任务未必先拿到槽。本例的 `handoff` 可早于数据可见，`visibility_ns` 从成功传输完成起计。

## 模型文件

[装配器](infragym/assembly/model.py)只认识组件类型、资源、端口、成本归属和外部输入。[内置组件注册表](infragym/pipeline/registry.py)定义具体任务与反馈协议。

| JSON 字段 | 解释 |
|---|---|
| `version`、`metadata` | 当前文件格式为 1。示例记录场景、参数来源和假设，真实模型还应记录硬件、软件版本和计时口径 |
| `resources` | 键是物理资源身份。容量池的容量为非负整数。速率可用整数或精确分数字符串，如 `"3/2"` B/ns。同一出口被多个组件引用时只声明一次 |
| `components` | 键是组件身份。每项声明版本化的 `type`、成本范围 `scope`、参数 `params` 和资源角色映射 `bind`。角色名可以不同，绑定到同一个资源键就共享同一资源 |
| `costs` | 每个范围列出应覆盖的工作，例如 `main` 中的准备、传输和计算。每项必须由一个组件类型声明负责。在独立路径重复使用相同行为时，为不同工作指定独立范围 |
| `links` | 每项为 `[输出端, 输入端]` 或 `[输出端, 输入端, 传播延迟]`，端点格式为 `组件名.端口名`。延迟逐目标与 `Emit.delay` 相加。默认一对一，按端口声明开启扇出和汇入 |
| `inputs` | 每项含 `at_ns`、`to`、`payload`。示例用 `[任务标识, 准备纳秒, 传输字节, 计算纳秒]`，后三个量均为非负整数。任务标识在一次重放中唯一。同刻同端口按数组顺序输入 |
| `snapshots` | 可选的外部快照数组。每项列出 `source_id, source_epoch, key, version, sampled_at, delivered_at, value`。采样时刻不得晚于到达时刻 |

装配时检查端口方向、消息模式、单位、资源类型、引用所属池、必需连接、重复键与重复或缺失的成本。静态检查只能覆盖已声明的事实。若一个 Python 组件暗中把搬运时间算进计算代价，必须通过分解轨迹和观测核对。执行时还要检查实发对象的引用、代次、租约和可见性。

报告中的 `sha256` 来自按键排序、保留数组顺序的规范化 JSON，覆盖负载和配置。Python 扩展源码、解释器与调度器版本需另行记录。非整数纳秒在命令行报告中编码为分数字符串，Python API 保留 `Fraction`。

## 从 dev2 迁移

- **多源输入。** 在组件类型的输入端声明 `Port("result", "id", fanin=True)` 后，可将 `w1.done` 和 `w2.done` 同时连到 `sink.done`。输出扇出独立由 `fanout=True` 控制。重复连接仍报错。工厂的 `Binding.sources[输入端口]` 现在始终是按连线声明顺序排列的来源组件名元组，单来源也需要解包。实际交付按内核同刻规则排序，消息通过 `event.source` 保留来源。内置暂存组件仍要求唯一消费者与配对确认。
- **快照与控制。** 组件 JSON 可声明 `"sources": ["telemetry"]` 允许读取指定观测源。这里的 `sources` 是遥测权限，与工厂的连线来源表含义不同。未授权的 `view.read` 会抛错。声明 `"controls": ["link"]` 才能用 `SetCapacity` 修改已绑定的物理速率资源。输入时刻、链路传播延迟和两个快照时刻都可以使用非负整数或 `"p/q"` 形式的纳秒数。
- **分段轨迹。** M1 活动名在一次运行中仍须唯一。按层或分块时可使用 `gpu:req1:compute:layer0` 与 `gpu:req1:compute:layer1`。`summarize` 也接受外部轨迹复用同一活动名但起止不同的区间。活动名和起止均相同会被判为重复记录。新增 `segments[job][stage]` 始终提供排序后的区间序列。`jobs` 在单段时保留旧格式，多段时给出列表，段间空档不计入忙碌时间。
- **原地写。** `Start` 成功绑定写租约即作废旧内容。申请写租约、启动被拒、只读访问都不会产生该效果。即使新写没有发布结果，或之后被停止、排空，旧版本也不会恢复。若原有组件用写租约单纯占位，准备阶段可以保留租约并在实际写入活动中才绑定。详见[内核契约](ARCHITECTURE_V01.md#6-可见性观测和可重放性)。
- **计时口径。** 内置流水线的 `finish_ns` 是最后一个任务归还名额的时刻，`simulation_end_ns` 是仿真处理完最后一个有效事件的时刻。迟到的遥测可延长后者。

以下示例汇总两个工作节点的消息。第一条消息先于快照到达，第二条消息与快照同时到达。接收者按消息到达时的可见信息做记录。

```python
import infragym as g

def sink(ctx):
    assert ctx.sources["done"] == ("w1", "w2")
    def react(state, event, view):
        report = view.read("telemetry", "load")
        row = (event.source, report.value if report else None)
        return (*(state or ()), row), ()
    return react

registry = {
    "worker@1": g.ComponentType(
        lambda ctx: lambda s, e, v: (s, (g.Emit("done", e.payload),)),
        inputs={"go": g.Port("request", "id", external=True)},
        outputs={"done": g.Port("result", "id")},
    ),
    "sink@1": g.ComponentType(
        sink, inputs={"done": g.Port("result", "id", fanin=True)}, outputs={}
    ),
}
model = g.Model({
    "version": 1, "metadata": {"evidence": "synthetic"}, "resources": {},
    "costs": {"step": []},
    "components": {
        "w1": {"type": "worker@1", "scope": "step"},
        "w2": {"type": "worker@1", "scope": "step"},
        "sink": {"type": "sink@1", "scope": "step", "sources": ["telemetry"]},
    },
    "links": [["w1.done", "sink.done"], ["w2.done", "sink.done", "1/2"]],
    "inputs": [
        {"at_ns": "1/2", "to": "w1.go", "payload": "a"},
        {"at_ns": "1/2", "to": "w2.go", "payload": "b"},
    ],
    "snapshots": [
        {"source_id": "telemetry", "source_epoch": 0, "key": "load",
         "version": 1, "sampled_at": 0, "delivered_at": 1, "value": 7}
    ],
})
assert model.build(registry).run().states["sink"] == (("w1", None), ("w2", 7))
```

## 改变策略与粒度

一个策略只需要从当前可选任务中返回下标。以下示例在自己的进程中注册“优先传输字节最少的任务”，无需修改仿真内核。

```python
from infragym.assembly import Model
from infragym.pipeline import replay, with_policy

def least_bytes(jobs):
    return min(range(len(jobs)), key=lambda i: jobs[i][2])

base = Model.load("examples/staging.json")
candidate = with_policy(base, "least_bytes@1")
report = replay(candidate, policies={"least_bytes@1": least_bytes})
assert report["dispatch"] == ["D", "B", "C", "A"]
```

新增行为时，向注册表提供 `ComponentType(factory, inputs, outputs, requires, costs)`。工厂取得本地资源和连接信息，返回 M1 的 `react(state, event, view)` 回调，初态为 `None`。用 `model.build(registry).run()` 执行任意注册图。内置的 `replay` 另外假设三段任务和名额归还协议，因此自定义子图可直接读取内核结果。

[粒度实验](examples/compare_granularity.py)保留队列、名额和四笔任务，将暂存与计算组件合并为一个 `isolated@1` 组件。它用准备时间、独占链路传输时间、可见延迟和计算时间之和估计每个任务。每笔任务都假定独享资源。该组件一次声明覆盖三项工作，若再接入同范围的传输组件，装配器会拒绝重复计费。

## 首轮结果

以最后一笔任务完成的时刻为优化目标，全部任务在 0 ms 到达。最短计算优先只使用输入中给出的计算时长，未使用尚未到达的任务。两种粒度均采用同样的准入策略和窗口。

| 最大在途数 | 表达方式 | FIFO 全部完成 | 最短计算优先全部完成 | 更早完成的策略 |
|---:|---|---:|---:|---|
| 1 | 逐任务独占估计 | 27 ms | 27 ms | 持平 |
| 1 | 共享资源模型 | 27 ms | 27 ms | 持平 |
| 2 | 逐任务独占估计 | 14 ms | 18 ms | FIFO |
| 2 | 共享资源模型 | 19 ms | 18 ms | 最短计算优先 |

窗口为 1 时，两种粒度对同一策略的每个任务完成时刻都一致。窗口增至 2，**忽略争用会反转调度建议**。以 FIFO 为例，独占估计让 C 在 9 ms 完成。共享模型中，C 的数据在 9 ms 备齐，但 A 从 6 到 14 ms 占用唯一计算引擎，C 到 15 ms 才完成。D 还需计算 4 ms。由此可见，仅在串行条件下校准总时长，无法保证并发条件下的决策正确。

| 窗口为 2 的共享模型 | 准入顺序 | 平均延迟 | 传输忙碌时间 | 传输与计算重叠 |
|---|---|---:|---:|---:|
| FIFO | A、B、C、D | 13.25 ms | 9 ms | 5 ms |
| 最短计算优先 | C、B、D、A | 9 ms | 9 ms | 6 ms |

[区间分析](infragym/analysis/intervals.py)按左闭右开区间计算，`sum_ns` 累加每笔活动时长，`busy_ns` 对同类活动取并集，`overlap_ns` 计算传输与计算两个并集的交集。FIFO 中传输累计 11 ms、去重后 9 ms。多个资源并存时，忙碌时间表示至少一个同类活动正在执行。

## 验收与后续

- [装配反例](tests/assembly/test_assembly.py)覆盖模式、单位、方向、资源身份、成本冲突、扇出和静态声明与实际载荷不符。
- [反馈与重放](tests/integration/test_pipeline.py)覆盖同一物理出口和独立出口、策略替换、分数时间、延迟可见性、独立进程重放，以及多组负载和资源配置下的差分。
- [粒度对照](tests/integration/test_granularity.py)同时验证单任务一致性、并发决策反转与重复计费拒绝。[阶段测试](tests/components/test_stages.py)检查引用发出、数据就绪与回收发生的顺序。
- `dev2` 首轮通过 196 项测试。`dev3` 在 Windows、CPython 3.12.4、SimPy 4.1.2 下，源码和隔离安装的 wheel 均通过 246 项测试，包含 M1 回归和[原地覆写反例](tests/core/test_overwrite.py)。仅装 pytest 的环境通过 223 项，跳过依赖 SimPy 的 23 项。项目目录外验证了 `infragym` 与 `python -m infragym` 两个入口，以及保存的策略变体跨后端重放。

**适用边界。** M2 提供固定到达时间的输入回放与由消费完成驱动的窗口反馈。准备和计算时长是外部给定值，准备可以相互重叠。当前示例没有模拟特定 CUDA 流、真实显存驻留、分层缓存或用户收到响应后再生成下一轮请求。模型有效性仍需在 M3 分别用 Strata 专家暂存与 SGLang HiCache 回读的独立数据检验。
