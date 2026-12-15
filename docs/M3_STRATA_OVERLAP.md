# M3 · Strata 预取与计算重叠

**2026-12-15 · 历史轨迹回溯。** 这轮只改变预取窗口内的计算依赖。旧模型给出零重叠，细化模型恢复了同层尾部计算，但跨层重叠仍缺失。[首轮实验](M3_BASELINES.md)的输入、原始切片和误差基线都保留。

## 重跑与保存

在源码目录执行以下命令。运行仅需仓库中的去敏数据，第二条命令额外使用 SimPy。

```powershell
python -m experiments.strata.refine --save-model "$env:TEMP\strata-burst.json"
uv run --no-project --with simpy==4.1.2 python -m experiments.strata.refine --backend simpy
```

导出的模型只使用[标准目录](MODEL_LIBRARY.md)中的组件。以下命令可在安装开发包的另一目录运行。`run.now` 是整轮模拟的虚拟时间。未解释的固定残差只在评分时加入，不能算作一段设备工作。

```python
import os
from fractions import Fraction
from pathlib import Path
from infragym import Model
from infragym.analysis import summarize
from infragym.library import components

graph = Model.load(Path(os.environ["TEMP"]) / "strata-burst.json")
meta = graph.document["metadata"]
run = graph.build(components()).run()
assert run.reason == "Completed"
forward = run.now / meta["tokens"] + Fraction(meta["scoring_residual_ns_per_token"])
overlap = summarize(run.spans)["overlap_ns"] / meta["tokens"]
print(graph.sha256, float(forward / 10**6), float(overlap / 10**6))
```

## 如何从源码定位要细化的边

在固定的 Strata 插桩版本 `63563c17` 中，当前 MoE 为[下一个 MoE 预测专家](https://github.com/giansha/Strata/blob/63563c17/src/core/nemo_model.cpp#L1964-L1973)，中间可以有其他类型的层。当前层[按需搬运依赖与求和](https://github.com/giansha/Strata/blob/63563c17/src/core/nemo_model.cpp#L2267-L2274)之后，主线程进入[下一层预取范围](https://github.com/giansha/Strata/blob/63563c17/src/core/nemo_model.cpp#L2314-L2352)。离开这个范围后，当前层还有 [fc2、sh_up 与 sh_dn](https://github.com/giansha/Strata/blob/63563c17/src/core/nemo_model.cpp#L2714-L2719) 三次 GEMM 的发射路径。源码给出候选顺序，轨迹用于确认本次实际路径。

首轮模型把每层全部计算都放在预取准备的起点。层均计算 258.711 µs，有搬运的预取窗口均摊准备 893.359 µs，消去 v1 中硬缺页关联的切出后仍为 740.400 µs。计算结束后才启动的 DMA 无论多慢，都无法与这段计算相交。两笔平均拆分也要等 370.200 µs 才能开始第一笔。仅改变带宽或均匀拆包无法解释这次反例。

[新增提取器](../experiments/strata/issuance.py)将同进程、同主线程的 runtime 调用和设备事件按 `correlationId` 关联。对有两笔专家拷贝的 `prefetch_submit` 主机范围 `[a,b)`，再取包含该范围的 MoE 主机层结束点 `c`。用 **kernel 的主机 API 进入时间** 划分来源，用 **设备区间的交集** 计算重叠。提交结束后才运行的 kernel 也可能在此前就发射，不能按设备开始时间分桶。

| kernel 发射来源 | v1 每 token 重叠 ms | v2 每 token 重叠 ms |
|---|---:|---:|
| 预取提交之前，早于 a | 0.069927 | 0.000167 |
| 预取提交之后、同一主机层内，位于 [b,c) | 1.074639 | 1.073659 |
| 已离开该层，达到或超过 c | 0.095318 | 0.097335 |
| 合计 | 1.239884 | 1.171161 |

两轮分别有 1,498 和 1,496 个非空预取窗口，全部在 `[b,c)` 发射了三个 `tc_tiled_kernel`。未发现 `[a,b)` 内发射的 kernel。提交后发射的 kernel 合计占 94.36% 和 99.986%。三项之和与首轮独立计算的预取 H2D 和 kernel 并集交集逐轮精确相等。按需搬运交集始终为零。此算法显式检查主机发射有序及同类设备区间无自重叠。其他构建若有并发流或不同发射结构，需要重新定义归属。

[去敏摘要](../experiments/strata/data/issuance.json)保留源 SQLite 哈希、每个位置的时长与间隙总和、分桶交集、窗口数。可从原始材料重新提取，指令会重写该摘要。

```powershell
python -m experiments.strata.issuance <ai-systems-cookbook根目录>
```

## 为什么只展开预取

[映射代码](../experiments/strata/graph.py)把 v1 的 39 × 40 个 MoE 窗口转换为 `paired_windows` 的工作量。每对任务共用同一个 `h2d`。按需搬运先完成。预取阶段包含本层计算预算。两个阶段的发射均受上一张完成回执约束。

```mermaid
flowchart LR
    D["按需准备与搬运"] --> H["预取主机准备"]
    D --> E["本层早期计算"]
    H --> T["预取 DMA"]
    H --> K["同层尾部计算"]
    E --> K
    T --> J["完成回执"]
    K --> J
    J --> N["下一窗口"]
```

[选择与评分](../experiments/strata/refine.py)按以下顺序运行。

1. 先用 v1 校准旧成本并冻结残差 10.104078 ms/token。消去全部硬缺页关联切出是沿用的敏感性假设。三个变体都用同一组 v1 拷贝次数和工作量。
2. 只有 v1 存在同层尾部交集、粗模型缺少这条路径时，才请求 `post_submit_compute`。每个非空窗口从早期计算中移出 v1 三段平均活跃时长之和 34.201 µs。没有根据观测重叠量反推时长。
3. 设早期计算超过主机准备的部分为 W，尾部活跃时长为 A，间隙总和为 G，传输时长为 D。若每个窗口均满足 W + A + G ≤ D，则间隙完全被搬运隐藏，加入细节不会改变本次的完成或交集。实际情景为 W = 0，A + G 约 76.74 µs，D 约 72.52 µs，需检验 `launch_gaps`。该判据只适用于此串行窗口和固定成本情景。
4. 将 v1 各序位的平均设备间隙和活跃时长分别交给分段模型。第一段间隙从预取主机范围结束算起，其余从前一个设备区间结束算起。间隙是经验时间，可能包含排队、调度和发射等待。运行时核对准备、搬运和计算工作总量。候选确定后才对 v2 评分。

## 结果与尚未解释的部分

每个时间值为 39 步的平均 ms/token。区间数为整轮所有模拟 Span，包括零时长工作和间隙。它反映仿真规模，不能替代墙钟耗时。

| 变体 | forward | 绝对相对误差 | 重叠 | 重叠绝对相对误差 | 模拟区间数 |
|---|---:|---:|---:|---:|---:|
| v2 实测 | 54.874060 | — | 1.171161 | — | — |
| `fork_join@1` 粗模型 | 55.727720 | 1.56% | 0 | 100% | 9,360 |
| `submit_tail@1` 整段 | 55.727720 | 1.56% | 1.313660 | 12.17% | 10,858 |
| `submit_burst@1` 分段 | 55.889746 | 1.85% | 1.151635 | 1.67% | 18,348 |

**重叠总误差只有 0.019526 ms，仍含分项抵消。** 分段模型同层尾部高估 0.077975 ms，遗漏后续层 0.097335 ms 和预取前发射 0.000167 ms。模型在下一层前硬性汇合，跨层重叠按结构为零。三组都保持按需重叠为零。分段模型支持“后续发射的同层计算能与预取并行”这一解释，但总耗时误差略增，不能据此推荐 Ready-first。

另有 200/1,498 和 179/1,496 个窗口的首笔 DMA 在主机范围结束前已启动，而模型统一在范围结束后才启动传输。两个会话文件缓存与观测手段存在差异，v2 没有同口径 ETW 切出数据。这里的留出只表示未参与拟合，研究者已接触历史答案。

下一步优先区分两条路径。先在同一构建中记录两笔拷贝各自的 API 区间、设备开始、下一层首次独立发射、实际消费与槽位完成事件。若下一层可以在搬运完成前发射，拆开“可以提交下一层”和“可以消费该槽”。若主要偏差来自同层起点，先比较逐笔提交与聚合提交。保持输入、路由、缓存条件和采集开关可比，另留一轮独立测量后再评价方案排序。
