# 外部仿真器源码调研与灰盒机制映射

记录对周期级体系结构模拟器（**gem5 / GPGPU-Sim / Accel-Sim**）与分布式/推理/混部仿真器（**SimGrid / ASTRA-sim v2.0 / Vidur / 云原生混部模拟器**）的上游源码核查结论，明确哪些结构性不变量可轻量复用于 InfraRig、哪些能力已落地、以及哪些边界不应照搬。

## 一、定位边界

InfraRig 不将周期级模拟器或纯黑盒回归模型接入主 DES 内核，也不为对齐外部工具而破坏「纯规格事前预测、零代码 JSON 重放、精确有理数速率求解」的契约。外部源码仅作为**结构不变量来源**与**隔离微验证参照**。

## 二、机制映射与落地状态

| 来源项目与关键源码 | 可复用的轻量灰盒机制 | 对应 InfraRig 难题 | 当前状态 |
| :--- | :--- | :--- | :--- |
| **Vidur**（`vllm_replica_scheduler.py`、`sarathi_replica_scheduler.py`） | 显式区分 Hybrid 与 Non-Hybrid 阶段纯化组批契约 | Qwen4 `p0_serving` 批次失真（`12p/8m` vs 实机 `10–11p/0m`） | **已入库**（`allow_mixed_batch=False`，提交 `d043ddb`） |
| **Vidur**（`sklearn_execution_time_predictor.py`）+ **gem5**（`src/dev/hsa/hsa_packet_processor.cc` `AQLRingBuffer`、`BLOCKED_BBIT`） | 拆分 Host CPU 开销（`schedule / prepare / launch / postprocess`）+ 有限深度 `CommandRingBuffer`（`CapacityResource`）与显式同步栅栏 | 静态 `15 ms` 伪偏好与 QSA 去同步“等待转移” | **已入库（标准积木 `command_ring_buffer@1`）**（[command_queue.py](../../infrarig/components/execution/command_queue.py)，并由 [host_backpressure.py](../../experiments/qwen/host_backpressure.py) 直接复用） |
| **GPGPU-Sim**（`src/gpgpu-sim/shader.cc` `create_schedulers`、`barrier_set_t`、`scheduler_unit::cycle`） | Sub-core 轮转分布（`i % 4`）+ CTA 级屏障域隔离，区分跨 CTA 隐藏与单 CTA 熄火 | 4070（M=16 最快）vs 5090 D（M=4 最快）跨卡排序反转 | **实验原型已验证（方向 B）**（[subcore_model.py](../../experiments/grouped/subcore_model.py)：零拟合，T6 36 点 MAPE `40.04% → 20.87%`，5090 D `11.24%`，联合方向 `98.31%`） |
| **GPGPU-Sim**（`src/gpgpu-sim/scoreboard.cc`、`src/abstract_hardware_model.cc` `generate_mem_accesses`）+ **Accel-Sim**（`trace_driven.cc` Opcode 分类） | 静态 SASS Scoreboard 扫描提取 K-loop 真实 `LDG` 并发宽度（MLP）；按 `LDS/STS` 指令计 Wavefront（保底 ≥1）替代唯一字节 ÷ 128 B | T6 同 FLOP 实现差 2.82×；Shared Memory `24 vs 9` wavefront 偏差；V3 向量化加载 | **实验原型已验证（方向 B）**（[subcore_model.py](../../experiments/grouped/subcore_model.py)：V3 向量化 MAPE `65.43% → 29.00%`，`vector < scalar` 方向 `6/6`） |
| **SimGrid**（`src/kernel/lmm/maxmin.cpp`） | `SharingPolicy::NONLINEAR` 动态并发折损表、`FATPIPE` 非竞争上限、分段时延/带宽因子与时间序列故障 Profile | 拥塞退化、混部带宽干扰、小消息时延主导与 v0.5 容灾 | **规划中（方向 C）** |
| **ASTRA-sim v2.0**（`Sys.cc`、`Workload.cc`） | 多维集合通信分层分解（RS→AR→AG）+ Chunk 流水 + 防死锁半队列切分；Chakra ET 混合 Trace/解析回放 | 多机 TP/EP 通信模板与 v0.2B 反事实混合轨迹对齐 | **规划中（方向 C / v0.2B）** |
| **云原生混部**（Koordinator / C-Koordinator / ColocationSim / Llumnix） | 多级 QoS 延迟遥测闭环压制（`Snapshot` + `SetCapacity`）；干扰放大乘子；两阶段 KV 在线迁移（Pre-copy + Stop-and-copy） | PD 混部 vs 分离、Strata 争用与 v0.5 故障切流 | **规划中（v0.5）** |

## 三、明确回避的边界

1. **周期级执行与动态指令 trace 回放**：gem5 / GPGPU-Sim / Accel-Sim 依赖已编译二进制或运行期 `.tracez`（`accel-sim/dev` 最高仅至 Hopper，无 Blackwell `sm_120` NVFP4 标定），不支持未实现前的 DSE。
2. **纯黑盒回归替代物理先验**：Vidur 的 RF 回归无法外推未见实现与未见硬件；如需标定仅采纳「物理先验 × 残差倍率」结构。
3. **宿主驱动黑盒停顿**：WSL2 `libcuda.so` ~75 ms on-CPU 等待与偶发尾部毛刺不在上述模拟器覆盖内，继续由 v0.2B 实机轨迹对齐隔离。

## 四、已落地的方向 A 与方向 B 结果摘要

见 [SUFFICIENCY.md#host-backpressure](SUFFICIENCY.md#host-backpressure) 与 [SUFFICIENCY.md#subcore-model](SUFFICIENCY.md#subcore-model)。核心命令：

```powershell
python -m infrarig.library spec_serving_batcher@1
python -m infrarig.library command_ring_buffer@1
python -m experiments.qwen.host_backpressure
python -m experiments.grouped.subcore_model
```
