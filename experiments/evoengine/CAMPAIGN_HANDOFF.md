# InfraRig 与 EvoEngine 的多桶实验计划接入

这轮验证 InfraRig 能否用同一份单桶代价，改进 EvoEngine 在有限实测预算下挑选候选的依据。采用两个固定长度的 Prefill Graph，用同一命中数生成不同到达窗口。每种窗口比较 Eager、预捕获和按需捕获，并按增量显存和启动预算筛掉不可行配置。

## 对照结果

1024 和 1536 两桶分别固定为 48 和 32 次命中。一桶集中到达，另一桶 6 秒后按 250 ms 间隔到达。到达时间以基础引擎初始化结束、策略捕获开始前为零点。后续未开启动态组批，首 token 任务和捕获串行执行。每个策略在相同窗口内使用同一到达序列。主指标为平均 TTFT，P95、额外 ready 时间和 Graph 显存预算分别输出。

同一份捕获和重放代价在两种方法间共享。模拟的 Profile 对照已为每个桶扣减捕获和重放成本，按净忙时排名。它代表只看单桶 Profile 和命中数的规划方式。EvoEngine Manager 的完整策略和目标级 Roofline 未在这轮重新执行。InfraRig 的方法按逐请求 TTFT 排名，只有在三组联合代价情景里都得到同一个唯一首选才输出建议。

| 窗口与预算 | 按净忙时首先补测 | 按到达时序首先补测 | 对净忙时首选的平均 TTFT 收益 |
|---|---|---|---:|
| 就绪窗口，1024 突发，500 MiB／1,800 ms | 1024 按需 | 1024 预捕获 | 32.79%～33.61% |
| 就绪窗口，1536 突发，500 MiB／1,800 ms | 1024 按需 | 1536 预捕获 | 30.67%～35.74% |
| 就绪窗口，1536 突发，900 MiB／3,000 ms | 双桶按需 | 双桶预捕获 | 40.01%～43.84% |
| 1536 突发移到零点，500 MiB／1,800 ms | 1024 按需 | 弃权 | — |

在紧预算、1536 突发的标称情景里，1024 按需减少了 712 ms 的总忙时，1536 预捕获只减少了 280 ms。后者的捕获落在空窗，缩短了突发中后续请求的排队，平均 TTFT 从 810.025 ms 降为 544.200 ms，P95 从 3,220 ms 降为 2,100 ms。双桶至少需要模型中声明的 880 MiB 余量。双桶预捕获要求所有情景中最高 2,670 ms 的增量 ready 预算。

在同一对候选中，把 1536 突发往初始化结束时刻移动，1536 预捕获的额外等待为
`max(0, capture_ms - burst_arrival_ms) * 32 / 80`。以 1024 按需为对照，三组情景的配对交叉点约为 **170、335、482 ms**。早于约 170 ms，预捕获在三组情景中都更慢。晚于约 482 ms，预捕获在三组中都更快。中间区间会随捕获和重放代价改变方向。这条边界只比较上述候选，并保留弱启动与内存假设。

**证据范围。** 1024 桶的代价借用 [Qwen4 单桶对照](../qwen/PREFILL_GRAPH_RESULTS.md) 的数量级。1536 桶的 Graph 时间、显存预算和全部到达轨迹是合成输入。场景区间没有统计覆盖率，表中的收益没有经过目标实测。这个反例只证明应把时间表和可行预算带进规划。对于单条 FIFO，递推公式也可以得到同样结果。当前实验未测出包接入的搜索成本收益，也未模拟显存碎片、瞬时分配峰值、动态选桶和驱逐。

## 与 EvoEngine 的接口

1. InfraRig 输出固定轨迹、预算、代价情景、两种排序和双方可复核的仿真摘要。无唯一分歧时停止生成对照计划。
2. 将 JSON 放进 EvoEngine 工作区并用 `evidence_paths` 引用。导出器生成 `purpose=diagnostic` 的计划，写明比较的是 **InfraRig 首选对同预算 Profile 首选**，记录平均 TTFT 的测量边界、状态要求、收益范围与证伪条件。worker 和 verification 分钟数由 EvoEngine 提供。可用 `--forecast-output` 导出结构化的候选与预测区间。
3. 在本地 EvoEngine 分支 `codex/infrarig-planning-advice` 中，用 `record-experiment-plan --forecast-path <repo-relative-path>` 将结构化建议和原始证据一起固化。Manager 的 `experiment-feedback` 显示建议、来源与存证状态。若有同口径 TASK，用 `--task-path` 输出 v2 绑定。没有外部预测时沿用现有计划入口，独立验收仍按 EvoEngine 原有逻辑执行。这版上游对 SGLang 计时还没有自动配对读取器，实测结果保留为外部诊断。 [上游规划接口](https://github.com/infinigence/EvoInf-EvoEngine/blob/5ab02e98c8e6e06452df409c43460bf6a6223231/orchestrate/campaign/experiment_planning.py) · [上游配对读取器](https://github.com/infinigence/EvoInf-EvoEngine/blob/5ab02e98c8e6e06452df409c43460bf6a6223231/orchestrate/campaign/experiment_protocol.py)

## 独立评估的最小设计

继续使用现有 Qwen4／SGLang 权重。先在现有引擎核实第二桶确实能捕获和 replay。冻结两者的候选选择、同一外部到达轨迹、硬约束和评估指标，再揭晓混合窗口的目标数据。此次保持先前离线情景中的成本假设，避免通过目标功能日志调整预测。 [三臂冻结协议](QWEN_CAMPAIGN_PROTOCOL.md)

只跑 Eager 和两个优先候选，匹配公共引擎初始化、显存和预热顺序。在独立进程里交错执行候选，以相同的冷前缀输入核对路径与输出。使用独立定时客户端按冻结到达偏移发请求，若客户端必须等 Ready 才能提交，也从预定到达时刻计入等待。记录到首 token 的平均值、P95、进程到 Ready 和 GPU 峰值显存。若引擎必须采用不同组批行为，按相同组批约束重新冻结模型再比较。给两边相同的候选验证预算，以共同 Eager 作为质量和显存量测基线，报告单次候选选择的实测 TTFT 损失及包含独立验收的 GPU 分钟数。单次成功只能建立该负载下的增量价值。

实机轮次已完成。InfraRig 首选通过冻结的排序、输出与测量预算条件，三组收益均低于预测区间。 [实机结果](QWEN_CAMPAIGN_RESULTS.md)

## 离线重跑

```powershell
python -m experiments.evoengine.campaign_study
New-Item -ItemType Directory -Force dist | Out-Null
python -m experiments.evoengine.campaign_study --window burst_1536 --budget limited |
    Set-Content -Encoding utf8 dist/evoengine-campaign-report.json
python -m experiments.evoengine.campaign_plan dist/evoengine-campaign-report.json --task-slug graph-trace --direction-id prefill-graph --base-commit $EvoIntegrationHead --evidence-path reports/graph-trace.json --worker-minutes 10 --verification-minutes 20
```

运行导出前将 `$EvoIntegrationHead` 设为活动 campaign 的 `integration_head`。命令中的时间预算用于演示接口，以实际预算替换。报告和计划可以独立生成，不需要导入 EvoEngine 或启动 GPU。
