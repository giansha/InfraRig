# Prefill 与 CTA 分块诊断

本次分析是事后诊断。保留冻结预测和首轮评分。没有据此标定模型。

## 服务配置与采集

2026-12-19，在 campus-target RTX 5090 D、WSL2 上启动仅绑定 127.0.0.1:10072 的隔离服务。SGLang 工作树 HEAD 为 `8f304aa56a51ce6bedacc4461ce5a2f2082794c3`，但有 4 个已有未提交修改，基线 diff SHA-256 为 `52e43073245dec46bf76698f9628b476db275c31947bf7c48639ff33f578298e`。配置为 FP4 KV、FP16 PV、DFLASH、HiCache、2048 Token Prefill，禁止 Prefill CUDA Graph。通过 SGLang PyTorch profiler 采集 CPU 与 GPU。运行前服务和 WSL 停止，结束后恢复停止。

两次 10240 Token 请求中，第一条命中 2048 Token 前缀，第二条改变前缀后 cached_tokens=0。第二条记录 TTFT 1.142 s、端到端 1.167 s，均为开启详细采样条件下的一次观测。服务日志显示五个 Prefill 块。此次使用输入 ID，服务是否进行了 decode 和 retokenize 以日志为准，不能据此比较未插桩的纯 GPU 时间。

冷请求轨迹位于 Git 忽略目录 `dist/infrarig-1797676434.0305812.gz`，SHA-256 为 `4a5f07a8a45cd4ceb0d221b394de142d61cfeef9955dd6114eb0367987032ae`。带前缀命中的轨迹为 `dist/infrarig-1797676394.3491015.gz`。用以下命令重新提取：

```powershell
python review/profile_trace_summary.py dist/infrarig-1797676434.0305812.gz
```

Profiler 标注的五次 `scheduler.get_next_batch_to_run` 为 3.210、1.858、1.800、1.776、1.775 ms。对应 `scheduler.run_batch` 为 238.712、234.527、236.186、243.984、160.707 ms，其内部 `sglang.vlm.language_model_prefill` 为 231.100、228.327、229.605、236.352、154.500 ms。前者包含 GPU 前向和等待，不能视为纯 CPU 开销。采集开启 Python 栈和形状记录，扰动未经量化，不适合当作原始延迟。

**这份 PyTorch 轨迹的关联问题仍未解决。** 17387 个 GPU kernel 中，有 12271 个找到相同 correlation 值的 CUDA runtime 事件，其中 11918 个的 GPU 区间在所有同 ID runtime 调用结束前就已结束。这可能涉及时钟、关联 ID 域或采集缺陷。不能按这些字段计算 CPU 提交到 GPU 启动的延迟、GPU 空泡或 15 ms 的实际暴露比例。2026-12-20 另用 Nsight Systems 采集并检查了时间顺序，结果见下文。

源码 `event_loop_overlap` 确定批次选择、发射与上次结果处理允许交叠。模型的 `prefill_fixed_host_ns=15 ms` 是前向之前的显式固定串行假设。实际可暴露时间依赖线程调度、提交、阻塞和 GPU 队列，需要可核验时钟的同次 CPU/GPU 轨迹。

## 分块编译与已有计数器

使用已保存的 T6 诊断源码在同一台机器 WSL 下编译 `-O3 -std=c++17 -arch=sm_120 -Xptxas=-v`。复核 `/usr/local/cuda/bin/nvcc --version` 显示实际编译器为 **CUDA 13.0.88**。上一版将其误写为 13.3。预取实现 M=4/8/16 均为 40 寄存器每线程，共享内存 1280/1536/2048 B，零寄存器 spill。二进制 SHA-256 `2699e46165cc7ce94617638d0de35b11fb58c23744600d6662a8dcc0317d5627`。Windows CUDA 13.3 cuobjdump 导出的静态 SASS 保存在 `dist/t6-sm120-linux.sass`。

预取版 M=4/8/16 的静态 LDG 指令数分别为 18/12/9，LDS 均为 40，FFMA 均为 32。静态数量包含展开和分支，不等于动态执行量。不能将 M=4 更快简单解释为静态指令更少。实际动态行为应对同一编译产物另测。

[既有 5090 D NCU 数据](../../../experiments/grouped/diagnosis.json)是之前的 Windows 原生采集，非这次 WSL 编译二进制的新计数器。均衡预取 M=4/8/16 的 issue-active 为 18.43%/16.61%/16.29%，eligible warp 为 0.21/0.18/0.22，long-scoreboard 为 29.63%/37.65%/30.10%。每配置单样本，重放可能改变状态，不能单独证明吞吐排序的根因。三种 M 预取的共享读取 wavefront 总数分别为 473088/479232/491520。不能将它们按静态指令线性折算耗时。

后续应在不更改服务负载的前提下取得能验证统一时钟与关联范围的 CUDA runtime/driver 轨迹，对同一 WSL 二进制做逐 M 的重复计数器对照。运行时速率、缓存、发射与频率需要实测或明确情景，源码、编译参数、静态寄存器和布局可以从实现及编译产物获得。

## 2026-12-20 · Nsight 关联与同步对照

采用同一脏工作树和隔离服务配置，使用 Nsight Systems 2026.1.3 Linux 版。向隔离进程注入[轻量 NVTX 适配](../../../review/nvtx_shim/nvtx.py)，启用 SGLang 已有 scheduler 标记。两次 10240 Token 请求均为冷前缀，分别产生五个 2048 Token Prefill 块。开启 CPU 采样的复测另外包含两次冷请求。只统计第一批五个 Prefill，Decode 单列。

三个 SQLite 中，按 CUDA correlation ID **和进程身份**匹配分别得到 33118、34480、33214 个 Kernel。它们均未早于对应 API 的进入时间。少数 Kernel 开始早于 API 退出，这是异步调用允许的情况。另在独立合成程序中用 NVTX 标记 CUDA 操作并显式同步，15/15 个 Kernel 均位于对应的 CPU 标记内。此控制支持本次 Nsight 口径，不能证明所有轨迹或事件都准确。

| 条件 | 两个请求中各 Prefill 的 get_next_batch_to_run，ms | 同期最长 cudaStreamSynchronize，ms |
|---|---|---|
| 原始路径，NVTX | 3.415、1.271、1.986、1.262、1.111；2.522、1.249、1.310、1.197、1.181 | 115.744、0.059、0.031、75.411、0.013；0.013、73.537、0.031、0.024、74.400 |
| 原始路径，CPU 采样 | 2.040、1.155、1.175、1.286、1.136；1.975、1.200、1.237、1.316、1.235 | 131.825、0.012、75.020、0.024、0.017；0.024、0.029、74.049、0.024、0.022 |
| 候选路径，NVTX | 3.191、1.127、1.256、1.220、1.134；1.930、1.234、1.199、1.317、1.192 | 1.123、0.038、0.021、0.021、0.022；0.037、0.020、0.011、0.046、0.015 |

CPU 采样中两个约 75 ms 的长同步，调度线程分别约 75.0、74.0 ms 处于 on-CPU，采样主要落在 WSL `libcuda.so` 的未解析地址。采样和调度记录有自身覆盖限制，不能由此判定内部等待机制。同期无已记录 Kernel、memcpy 或 memset 的区间接近 75 ms，不代表 GPU 物理空闲。其他长同步期间 GPU Kernel 仍有活动，例如 131.8 ms 的同步几乎全程有已记录设备活动，不能把整段同步计为额外主机成本。

在旧 PyTorch CPU 栈中，[提取脚本](../../../review/torch_qsa_trace.py)找到 QSA `_forward_extend` 内 50 次 `torch.tensor`，各自包含一次 `cudaStreamSynchronize`。其中四次为 67.46～73.60 ms。实际工作树中该函数用 CPU `sequence_lens` 创建 `torch.tensor(..., device=q.device)`。源码表明存在构造和依赖，具体是否阻塞及阻塞多少取决于运行时。

为区分机制，在独立工作树重放原有四个未提交修改，仅将上述构造改为 `forward_batch.seq_lens.to(device=q.device, dtype=torch.int32)`。准备方式见[脚本](../../../review/qsa_ab_prepare.sh)，原工作树没有改动。候选路径的长 StreamSynchronize 消失，但两个 `cudaLaunchKernelExC` 仍分别耗 66.05、38.55 ms，另有两个 `cudaMemcpyAsync` 超过 20 ms。等待位置发生变化，不能声称所有等待已消失，也不能把原同步时间全部归因于长度 Tensor 的复制。

在两组各 5 个 Prefill 块中，原始路径的每块 `cudaStreamSynchronize` 次数为 15/13/13/13/13，候选均为 5/3/3/3/3。两组都减少 10 次每块，与该模型的 10 个 QSA 层和前述逐层 Tensor 构造相符。原始路径各块总同步时长为 279.68/0.12/75.16/0.15/0.14 ms 与 0.18/0.16/74.18/0.17/0.14 ms，候选为 1.25/0.05/0.04/0.04/0.04 ms 与 0.09/0.04/0.02/0.07/0.03 ms。原始路径记录了 CPU 采样，候选追踪虽请求 CPU 采样，但导出的 SQLite 不含采样或调度表，只能比较其 NVTX 和 CUDA 事件。这是本次采集下的函数调用数量和时长，不是长时间收益的统计分布。

四组相同合成输入、各 10240 Token、缓存命中均为零，基线 TTFT 为 985.2/649.0/620.4/543.9 ms，候选为 525.2/447.5/511.6/434.0 ms。四组各 16 个生成 Token ID 相同，属于有限的功能核验。两组按不同服务启动顺序执行，未随机交错且预热历史不同，样本不足以确定稳定收益或证明全部模式正确，**不能直接部署此候选**。[去敏数值](../../../experiments/qwen/data/qsa_seq_lens_ab.json)保留配对与来源摘要。

为控制服务重启和请求顺序，随后在同一个隔离进程中用信号在两种路径间切换，均通过相同的 NVTX 包装，每次请求前成功清理该隔离服务的缓存。10 对相同 10240 Token 合成输入中，基线先执行和候选先执行各 5 对，缓存命中均为零。未主动采集 Nsight 的情况下，候选减基线的配对 TTFT 中位数为 −192.9 ms，6 对为负、4 对为正，范围为 −1928.1～+1092.3 ms。请求前后 `nvidia-smi` 是边界采样，20 个请求中有 11 个请求后的读数缺失，其余读数也不能代表请求期间的频率。相同进程减少了启动差异，但波动过大，不能据此确定稳定的收益。

输出检查也限制了性能结论。10 对中 9 对的 16 个 Token ID 相同，1 对不同。对该输入分别重复基线和候选各 4 次，两种路径各自都出现了相同的两种输出序列，频数为 1/3 与 3/1。由此不能把单次差异直接归因于候选，也不能据此证明候选数值等价。数据见[交错样本](../../../experiments/qwen/data/qsa_toggle_interleaved.json)与[同路径重复样本](../../../experiments/qwen/data/qsa_toggle_repeat.json)。

在同一进程中，另对各两次冷请求采集 Nsight。隔离工作树对原始和候选操作均添加了同样的 `infrarig.qsa.*` NVTX 范围。[关联摘要](../../../experiments/qwen/data/qsa_toggle_trace.json)显示，原始的 100 个范围含 100 次 `cudaMemcpyAsync`，每次关联 4 字节设备拷贝，并含 100 次 `cudaStreamSynchronize`，累计 171.79 ms，其中两次约 74 ms。候选的 100 个范围内没有流同步，改为 100 次 `cudaLaunchKernel` 及 100 个 `unrolled_elementwise_kernel`，设备 Kernel 时长累计 0.106 ms。实际代码中设备 `seq_lens` 为 int64，候选需转为 int32，因此不能把转换工作当作零成本。异步 Kernel 的设备时间可能与其他工作重叠，不能直接和 CPU 同步时间相减。

这些同进程证据更明确地表明，每层长度 Tensor 的构造方式改变了 CUDA 调用与依赖。候选在本次追踪中避免了标记范围内的同步，但真实加速、数值等价、不同并发与缓存状态仍未证实。受控工具和候选均只用于研究。目标机实验工作树已恢复到单一候选版本，原始工作树未改。

研究模型中的 15 ms 属于每个 Prefill 前的固定串行假设。本次数据支持将批次选择、前向内同步与其他提交等待分别建模，并将变化集中在会改变决策的场景。它不支持把 15 ms 简单替换为某个样本均值。后续的拆分主机开销与有限深度命令队列背压离线原型（复现同步等待向 `ring_backpressure` 转移，并消除 `15 ms` 对 `8192` 的伪偏好）见 [host_backpressure.py](../../../experiments/qwen/host_backpressure.py) 与 [模型充分性研究](SUFFICIENCY.md#host-backpressure)。

## 2026-12-20 · CTA 重复采集

WSL 运行 Linux 版 NCU 返回 `ERR_NVGPUCTRPERM`，未修改驱动权限。改在 Windows 对原有 `diagnostic2.exe` 追加三轮采集，二进制 SHA-256 为 `abe4e848ff855d0b0c31f163748d46e443dfa6099b08f5f8ebaa31dd3e97e98c`，与 13.0 编译的 WSL ELF 是不同产物。每种配置一轮中采一个 NCU replay，关闭缓存刷新与锁频。三次各配置的计数器样本和摘要见[数据](../../../experiments/grouped/data/cta_ncu_repeat.json)。

| 均衡、预取 | M=4 | M=8 | M=16 |
|---|---:|---:|---:|
| 网格 CTA 数 | 616 | 312 | 160 |
| CTA 总 Warp 数 | 1232 | 1248 | 1280 |
| 活跃 Warp 占理论峰值 | 14.78% | 15.30% | 16.63% |
| Issue active | 18.43% | 16.53% | 15.95% |
| Long scoreboard | 29.56% | 38.12% | 31.61% |
| 每调度器活跃周期可发射 Warp | 0.21 | 0.18 | 0.22 |
| 已执行 Warp 指令总数 | 1130896 | 1065632 | 1051840 |
| 共享读取 wavefront 总数 | 473088 | 479232 | 491520 |
| NCU 内 Kernel 时长中位数，μs | 5.376 | 5.408 | 4.896 |

同一 Windows 二进制在无 NCU 的三次独立进程复跑中，两个热窗口中位数的均值分别稳定为 4.064/4.224/4.320 μs，输出、时钟探针与样本见[摘要](../../../experiments/grouped/data/cta_retime_repeat.json)。因此第一组 NCU 指标中的计时改变了排序，不能直接用于断言未插桩耗时。

另以相同 NCU 设置、同一二进制采集三次 SM 级指标，结果见[逐次数据](../../../experiments/grouped/data/cta_ncu_placement.json)。M=4 每个 SM 接到 3～4 个 CTA，M=8 为 1～2 个，M=16 为 0～1 个。设备有 170 SM，M=16 的 160 个 CTA 在这次 replay 中分布于 160 个 SM。三者的 SM throughput 中位数约 52.00%/45.16%/42.12%。此套指标下的 NCU 时间中位数为 4.736/4.800/4.896 μs，与无 NCU 排序一致。两套 NCU 指标的计时排序不同，说明采集方式会影响短核的绝对耗时与排序。

三个配置的读取 wavefront 除以 CTA 数、Warp 数和 16 个 K 块后均为 24。M=16 的空间覆盖受限已在 replay 中观察到，M=4 的 issue-active 和 SM throughput 更高也被反复观察到。这些证据支持空间覆盖与发射利用率是竞争解释，无法从相关性单独分配哪一项造成了时长反转。

从源码可以进一步得到，M=4 的每个 CTA 有 2 个 Warp，M=16 有 8 个 Warp，`__syncthreads()` 的作用域是各自的 CTA。NCU 记录 M=4 向同一 SM 派发多个独立 CTA，而 M=16 每个被使用的 SM 仅派发一个。派发计数是累计值，本身不证明同时驻留。多个驻留 CTA 可能提供更细的独立就绪工作，从而隐藏加载和同步等待；这是有源码和放置数据支持的候选机制，实际同时驻留、Warp 就绪和发射还受编译器、内存层次及硬件仲裁影响。下一次成本模型对照应分别表达 SM 覆盖、每 SM 的独立 CTA 数及其 Warp，就绪率与延迟先作为显式情景，待独立实验检验后再决定是否新增公共模型接口。

## 预测时可获得哪些信息？

| 信息 | 可在什么条件下获得 | 当前不能直接推导的内容 |
|---|---|---|
| 逻辑工作、CTA 网格、线程与 Warp 数、CTA 内屏障 | 算法、具体源码、输入形状和编译参数已知 | 实际调度顺序与 Warp 就绪情况 |
| 寄存器、共享内存、SASS 与静态合法驻留上限 | 已有目标架构编译工具及对应二进制，编译器版本明确 | 稳态活跃 Warp、缓存命中和动态等待 |
| QSA 中 CPU 列表向设备 Tensor 的转换与调用路径 | 源码和实际分支已确定 | 该调用在目标运行时是否同步及其暴露时间 |
| SM 派发、发射活跃度、长等待与设备时钟 | 在目标运行条件下测量，或按范围给出情景 | 由有限样本直接推断全部架构或负载 |
| 从单核到服务决策的收益 | 已知调用次数、依赖和共享资源时先做条件性推演 | 实际批次、共享缓存、等待转移和端到端因果收益仍需独立检验 |

重跑与原始捕获位置：

```powershell
python review/nsys_prefill_summary.py dist/infrarig-prefill-nvtx.sqlite
python review/nsys_prefill_summary.py dist/infrarig-prefill-sampling.sqlite
python review/nsys_prefill_summary.py dist/infrarig-qsa-candidate.sqlite
python review/ncu_cta_summary.py dist/infrarig-ncu-win-1.csv dist/infrarig-ncu-win-2.csv dist/infrarig-ncu-win-3.csv
python review/ncu_cta_summary.py --placement dist/infrarig-ncu-placement-1.csv dist/infrarig-ncu-placement-2.csv dist/infrarig-ncu-placement-3.csv
python review/cta_retime_summary.py dist/infrarig-cta-retime-1.csv dist/infrarig-cta-retime-2.csv dist/infrarig-cta-retime-3.csv
python review/qsa_ab_summary.py dist/infrarig-qsa-baseline.jsonl dist/infrarig-qsa-candidate.jsonl
python review/qsa_toggle_summary.py dist/infrarig-qsa-toggle-untraced.jsonl
python review/qsa_toggle_repeat_summary.py dist/infrarig-qsa-toggle-repeat.jsonl
python review/qsa_toggle_trace.py dist/infrarig-qsa-toggle.sqlite
```

完整 SQLite、Nsight 报告和原始输出保存在被 Git 忽略的 `dist/`。样本摘要包含原始文件 SHA-256。隔离工作树保留在目标机 `/opt/qwen4/work/infrarig-qsa-ab` 供复核，服务与 WSL 已恢复停止。
