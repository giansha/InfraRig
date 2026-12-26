# 外部仿真器源码调研与灰盒机制映射

记录对周期级体系结构模拟器（**gem5 / GPGPU-Sim / Accel-Sim**）与分布式/推理/混部仿真器（**SimGrid / ASTRA-sim v2.0 / Vidur / 云原生混部模拟器**）的上游源码核查结论，明确哪些结构性不变量可轻量复用于 InfraRig、哪些能力已落地、以及哪些边界不应照搬。

## 一、定位边界

InfraRig 不将周期级模拟器或纯黑盒回归模型接入主 DES 内核，也不为对齐外部工具而破坏「纯规格事前预测、零代码 JSON 重放、精确有理数速率求解」的契约。外部源码仅作为**结构不变量来源**与**隔离微验证参照**。

## 二、机制映射与落地状态

| 来源项目与关键源码 | 可复用的轻量灰盒机制 | 对应 InfraRig 难题 | 当前状态 |
| :--- | :--- | :--- | :--- |
| **Vidur**（`vllm_replica_scheduler.py`、`sarathi_replica_scheduler.py`） | 显式区分 Hybrid 与 Non-Hybrid 阶段纯化组批契约 | Qwen4 `p0_serving` 批次失真（`12p/8m` vs 实机 `10–11p/0m`） | **已入库**（`allow_mixed_batch=False`，提交 `d043ddb`） |
| **Vidur**（`sklearn_execution_time_predictor.py`）+ **gem5**（`src/dev/hsa/hsa_packet_processor.cc` `AQLRingBuffer`、`BLOCKED_BBIT`） | 拆分 Host CPU 开销（`schedule / prepare / launch / postprocess`）+ 有限深度 `CommandRingBuffer`（`CapacityResource`）与显式同步栅栏 | 静态 `15 ms` 伪偏好与 QSA 去同步“等待转移” | **已入库（标准积木 `command_ring_buffer@1`）**（[command_queue.py](../../../infrarig/components/execution/command_queue.py)，并由 [host_backpressure.py](../../../experiments/qwen/host_backpressure.py) 直接复用） |
| **GPGPU-Sim**（`src/gpgpu-sim/shader.cc` `create_schedulers`、`barrier_set_t`、`scheduler_unit::cycle`） | Sub-core 轮转分布（`i % 4`）+ CTA 级屏障域隔离，区分跨 CTA 隐藏与单 CTA 熄火 | 4070（M=16 最快）vs 5090 D（M=4 最快）跨卡排序反转 | **已入库并完成 V2 盲测揭晓**（[subcore.py](../../../infrarig/library/subcore.py) `subcore_analytical` 经 `execution_device` DES 重放逐点 `<1e-6 ns` 等价；`V2-new-shapes` 实测方向 `4/4`、3% 筛选损失 `0.00%`、中心 MAPE `27.79%`，详见 [V2_SHAPES_RESULTS.md](../../../experiments/grouped/V2_SHAPES_RESULTS.md)） |
| **GPGPU-Sim**（`src/gpgpu-sim/scoreboard.cc`、`src/abstract_hardware_model.cc` `generate_mem_accesses`）+ **Accel-Sim**（`trace_driven.cc` Opcode 分类） | 静态 SASS Scoreboard 扫描提取 K-loop 真实 `LDG` 并发宽度（MLP）；按 `LDS/STS` 指令计 Wavefront（保底 ≥1）替代唯一字节 ÷ 128 B | T6 同 FLOP 实现差 2.82×；Shared Memory `24 vs 9` wavefront 偏差；V3 向量化加载 | **已接入 `v0.2A` 标准库**（[subcore.py](../../../infrarig/library/subcore.py) `parse_sass_loop` / `StaticLoopSummary`；T6 36 点 MAPE `40.04% → 20.87%`、5090 D `11.24%`、联合方向 `98.31%`、V3 `6/6` 方向命中） |
| **SimGrid**（`src/kernel/lmm/maxmin.cpp`、`Profile`） | `SharingPolicy::NONLINEAR` 动态并发折损表、`FATPIPE` 非竞争上限、分段时延/带宽因子与时间序列故障 Profile | 拥塞退化、混部带宽干扰、无阻塞交换机背板与 v0.5 链路降级/故障恢复 | **已入库并完成 RTX 5090 D 实测（方向 C1/C3）**（[rates.py](../../../infrarig/core/rates.py) `ResourcePolicy` + [cluster_control.py](../../../infrarig/components/comm/cluster_control.py) `fault_profile@1`；实机校验见 [direction_c_live.py](../../../experiments/colocation/direction_c_live.py)：消费卡单 CE PCIe 实测为 `shared`（`1.16%` 误差 vs `fatpipe` `+68.54%`）、SGLang 多上下文 `NONLINEAR` 对比 `SHARED` MAPE `70.71% → 0.07%`、`fault_profile@1` 误差 `0.12%–0.20%`） |
| **ASTRA-sim v2.0**（`Sys.cc`、`Workload.cc`） | 2D 多维集合通信分层分解（RS→AR→AG / RS / AG / AllToAll）+ Chunk 流水 + 防死锁独立相队列；Chakra ET 混合 Trace/解析回放 | 多机 NVLink + IB 分层 TP/EP 通信模板与 v0.2B 反事实混合轨迹对齐 | **2D 集合通信与 `v0.2B` 混合轨迹回放均已入库**（[hier_collective.py](../../../infrarig/components/comm/hier_collective.py) `hier_collective@1` 单卡 HBM+PCIe 代理零拟合 MAPE `1.63%`，真实多卡 NVLink + 多机 IB 待验证；[hybrid_replay.py](../../../infrarig/analysis/hybrid_replay.py) 已完成 `Heap/SimPy` 等价、误差守恒最早分歧定位与 `nsys 2026.1.3` 实机轨迹核验） |
| **云原生混部**（Koordinator / C-Koordinator / ColocationSim / Llumnix） | 多级 QoS 延迟遥测闭环压制（`Snapshot` + `SetCapacity`）；干扰放大乘子（折叠进 `NONLINEAR`）；两阶段 KV 在线迁移 | PD 混部 vs 分离、Strata 争用与 v0.5 故障切流 | **闭环压制控制器已入库并通过活体 SGLang 与事前盲测**（[cluster_control.py](../../../infrarig/components/comm/cluster_control.py) `qos_controller@1`：[direction_c_live.py](../../../experiments/colocation/direction_c_live.py) 四臂实测逐 tick `100.0%` 匹配，`coloc-qos-unseen` 盲测联合 SLO `100% (6/6)` 且 `0.0%` Regret，详见 [COLOC_QOS_HOLDOUT_RESULTS.md](../../../experiments/colocation/COLOC_QOS_HOLDOUT_RESULTS.md)）；两阶段 KV 迁移归 `v0.5b` |

## 三、明确回避的边界

1. **周期级执行与动态指令 trace 回放**：gem5 / GPGPU-Sim / Accel-Sim 依赖已编译二进制或运行期 `.tracez`（`accel-sim/dev` 最高仅至 Hopper，无 Blackwell `sm_120` NVFP4 标定），不支持未实现前的 DSE。
2. **纯黑盒回归替代物理先验**：Vidur 的 RF 回归无法外推未见实现与未见硬件；如需标定仅采纳「物理先验 × 残差倍率」结构。
3. **宿主驱动黑盒停顿**：WSL2 `libcuda.so` ~75 ms on-CPU 等待与偶发尾部毛刺不在上述模拟器覆盖内，继续由 v0.2B 实机轨迹对齐隔离。

## 四、已落地机制的核验与重跑入口

见 [SUFFICIENCY.md#host-backpressure](SUFFICIENCY.md#host-backpressure)、[SUFFICIENCY.md#subcore-model](SUFFICIENCY.md#subcore-model)、[SUFFICIENCY.md#direction-c-live](SUFFICIENCY.md#direction-c-live) 与 [SUFFICIENCY.md#phase3-gates](SUFFICIENCY.md#phase3-gates)。核心命令：

```powershell
python -m infrarig.library command_ring_buffer@1
python -m infrarig.library hier_collective@1
python -m infrarig.library qos_controller@1
python -m infrarig.library fault_profile@1
python -m experiments.qwen.host_backpressure
python -m experiments.grouped.subcore_model
python -m experiments.grouped.v2_shapes_study --verify
python -m experiments.grouped.v2_shapes_reveal --score
python -m experiments.colocation.direction_c_live
python -m experiments.colocation.coloc_qos_holdout --verify
python -m examples.colocation_and_cluster_v05
```
