# Prefill 与 CTA 分块诊断

本次分析是事后诊断。保留冻结预测和首轮评分。没有据此标定模型。

## 服务配置与采集

2026-12-19，在 campus-target RTX 5090 D、WSL2 上启动仅绑定 127.0.0.1:10072 的隔离服务。SGLang 工作树为 `8f304aa56a51ce6bedacc4461ce5a2f2082794c3`，FP4 KV、FP16 PV、DFLASH、HiCache、2048 Token Prefill，禁止 Prefill CUDA Graph。通过 SGLang PyTorch profiler 采集 CPU 与 GPU。运行前服务和 WSL 停止，结束后恢复停止。

两次 10240 Token 请求中，第一条命中 2048 Token 前缀，第二条改变前缀后 cached_tokens=0。第二条记录 TTFT 1.142 s、端到端 1.167 s，均为开启详细采样条件下的一次观测。服务日志显示五个 Prefill 块。此次使用输入 ID，服务是否进行了 decode 和 retokenize 以日志为准，不能据此比较未插桩的纯 GPU 时间。

冷请求轨迹位于 Git 忽略目录 `dist/infrarig-1797676434.0305812.gz`，SHA-256 为 `4a5f07a8a45cd4ceb0d221b394de142d61cfeef9955dd6114eb0367987032ae`。带前缀命中的轨迹为 `dist/infrarig-1797676394.3491015.gz`。用以下命令重新提取：

```powershell
python review/profile_trace_summary.py dist/infrarig-1797676434.0305812.gz
```

Profiler 标注的五次 `scheduler.get_next_batch_to_run` 为 3.210、1.858、1.800、1.776、1.775 ms。对应 `scheduler.run_batch` 为 238.712、234.527、236.186、243.984、160.707 ms，其内部 `sglang.vlm.language_model_prefill` 为 231.100、228.327、229.605、236.352、154.500 ms。前者包含 GPU 前向和等待，不能视为纯 CPU 开销。采集开启 Python 栈和形状记录，扰动未经量化，不适合当作原始延迟。

**关联问题仍未解决。** 17387 个 GPU kernel 中，有 12271 个找到相同 correlation 值的 CUDA runtime 事件，其中 11918 个的 GPU 区间在所有同 ID runtime 调用结束前就已结束。这可能涉及时钟、关联 ID 域或采集缺陷。不能按这些字段计算 CPU 提交到 GPU 启动的延迟、GPU 空泡或 15 ms 的实际暴露比例。

源码 `event_loop_overlap` 确定批次选择、发射与上次结果处理允许交叠。模型的 `prefill_fixed_host_ns=15 ms` 是前向之前的显式固定串行假设。实际可暴露时间依赖线程调度、提交、阻塞和 GPU 队列，需要可核验时钟的同次 CPU/GPU 轨迹。

## 分块编译与已有计数器

使用已保存的 T6 诊断源码在同一台机器 WSL CUDA 13.3 下编译 `-O3 -std=c++17 -arch=sm_120 -Xptxas=-v`。预取实现 M=4/8/16 均为 40 寄存器每线程，共享内存 1280/1536/2048 B，零寄存器 spill。二进制 SHA-256 `2699e46165cc7ce94617638d0de35b11fb58c23744600d6662a8dcc0317d5627`。Windows CUDA 13.3 cuobjdump 导出的静态 SASS 保存在 `dist/t6-sm120-linux.sass`。

预取版 M=4/8/16 的静态 LDG 指令数分别为 18/12/9，LDS 均为 40，FFMA 均为 32。静态数量包含展开和分支，不等于动态执行量。不能将 M=4 更快简单解释为静态指令更少。实际动态行为应对同一编译产物另测。

[既有 5090 D NCU 数据](../../experiments/grouped/diagnosis.json)是之前的 Windows 原生采集，非这次 WSL 编译二进制的新计数器。均衡预取 M=4/8/16 的 issue-active 为 18.43%/16.61%/16.29%，eligible warp 为 0.21/0.18/0.22，long-scoreboard 为 29.63%/37.65%/30.10%。每配置单样本，重放可能改变状态，不能单独证明吞吐排序的根因。三种 M 预取的共享读取 wavefront 总数分别为 473088/479232/491520。不能将它们按静态指令线性折算耗时。

后续应在不更改服务负载的前提下取得能验证统一时钟与关联范围的 CUDA runtime/driver 轨迹，对同一 WSL 二进制做逐 M 的重复计数器对照。运行时速率、缓存、发射与频率需要实测或明确情景，源码、编译参数、静态寄存器和布局可以从实现及编译产物获得。
