# 固定长度 Prefill Graph 实机验证协议

## 冻结目标

三臂使用同一份 Qwen/Qwen3-4B BF16 权重（`1cfa9a7208912126459214e8b04321603b3df60c`）、同一张 RTX 5090 D 和 EvoEngine `5ab02e98c8e6e06452df409c43460bf6a6223231` 的同一 `GraphDecoder`。输入为 64 个已在 GPU 上的 token ID，batch 1，输出到首个 greedy token。该计时边界与 EvoEngine 的 `time_prefill` 对齐到模型调用，省略 HTTP、分词和后续 Decode。覆盖的是 SM100 公开 Qwen3 结果到 SM120 的迁移。原 6～8 次边界来自另一套 APXInf/RTX 4090 测量。

[冻结预测](frozen_live.json)将公开 SM100 上的 64-token Eager／热重放代价用作先验，并把 APXInf 两个公开锚点的无量纲比值 $C/(E-G)$ 映射到这组节省量。模型预期 6～8 次开始持续减少总服务时间。预计两种 Graph 在 5 次均没有收益，8 次均有收益。这个迁移假设和 [既有离线诊断](README.md) 都在目标测量前记录，不用目标耗时选参数。

## 采样

- 枚举三臂的六种进程启动顺序。一个顺序为一个配对区组，每臂重新加载权重并创建 CUDA 上下文。区组内输入序列相同，每进程三条独立 Eager 预热和 16 条测量请求，预热与测量的 leading token 各异。每次 Prefill 重新计算全部输入，固定 KV 输出缓冲可以复用，历史 KV 内容不参与下一请求。
- 三臂同步完成同一 Eager 预热后，预先捕获臂调用 EvoEngine 的捕获函数再宣布 ready，按需臂在首请求中进入同一个捕获函数。Eager 沿用同一个优化 Eager forward。Graph 捕获自己的内部预热计入捕获耗时。启动预捕获不额外做一次 Graph 重放，首重放可能发生的初始化计入首请求。
- 启动到 ready 从父进程创建工作进程之前记录。捕获包围上游捕获函数并同步。请求分别从进入模型调用开始计时，等待首 token 与 GPU 工作完成。稳态取第 2 至 16 条的中位数。另记 PyTorch 的 allocated／reserved 高水位，按模型加载和公共预热前后分别读数。它们不包括 PyTorch 之外的所有驱动开销。
- 同区组只有在 GPU、精度、后端、输入摘要和所有首 token 一致时才进入评分。只有一次明确的捕获能进入每个 Graph 臂。未通过的区组保留日志，不用其它区组替换。

## 评分

对每个区组，计算前 $H$ 条请求的配对累计时间差。Eager 和按需均累加实际 TTFT，预捕获另加一次测得的捕获耗时。这样按需首请求里的捕获只计一次，公共模型加载不进入回本公式。启动到 ready 与峰值显存独立报告。

持续反转定义为位于 1～16 内、此后每个已测请求数都保持正节省的最小 $H$。两种 Graph 臂的配对节省中位曲线须在 6～8 内持续反转，且 5 次时至少四个区组不胜、8 次时至少四个区组胜出，才判为支持冻结区间。只在测量窗口内判定，不将无交点解读为无限期无收益。

[启动脚本](../../review/evoengine_prefill_live.py) · [冻结与评分入口](live_score.py) · [上游 timing harness](https://github.com/infinigence/EvoInf-EvoEngine/blob/5ab02e98c8e6e06452df409c43460bf6a6223231/enginetailor/models/qwen3/time_prefill.py)
