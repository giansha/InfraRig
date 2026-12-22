# Qwen4 多桶实验规划独立对照

固定现有 campus-target RTX 5090 D、本地 Qwen4-35B-A3B-NVFP4-Abliterated 和 DFLASH 权重。沿用已记录的 SGLang 源码、FP4 KV、Exact-V、DFLASH、HiCache 策略。固定一个在途请求、一次生成一个 greedy token、禁用 overlap。

三臂为全 Eager、启动预捕获 1536、首次需求捕获 1024。两种 Graph 都只准入精确长度。原生较大桶会接受部分短输入并补齐，功能检查中 1536 Graph 实际重放了 1280 和 1024。隔离 runner 在原有准入检查之前检查实际 token 长度，仍使用原生 capture 和 replay。三个 1280-token 冷前缀请求完成共同 Eager 预热。

基准以共同预热完成后的客户端时间轴发出同一批请求。绝对偏移整体平移到首条到达为零点。32 条 1536-token 输入同时到达，6 秒后 48 条 1024-token 请求开始按 250 ms 间隔到达。一个在途请求，其余在调用方 FIFO 等待。TTFT 从冻结的到达时间到 Engine API 返回第一个 token，包含等待与按需捕获。预捕获发生在请求窗口前，单独记录 capture 和进程启动到 Ready。启动约束采用预捕获区间 1,800 ms，板卡增量显存不超过同区组 Eager 的 500 MiB。前者不使用两次进程重启的 Ready 差值，后者以 200 ms 采样估计板卡高水位，并保留 PyTorch allocated／reserved 供核对。

三组独立进程按循环顺序轮换三臂。冻结时使用合成代价情景给出 InfraRig **1536 预捕获**和 Profile 净忙时代理 **1024 按需**的优先级。冻结预测为预捕获平均 TTFT 相对 1024 按需改善 **30.67%～35.74%**。功能探针用于确定路径，日志中的启动及捕获信息未用于改写此前的代价情景和预算。完整运行以冻结文件和 runner 摘要为准。

候选须三组都优于 Profile 首选和 Eager，三组都满足 capture 与显存限制，且所有 240 个配对首 token 一致。实际 replay 与回退必须逐请求匹配。预测区间命中另行报告。实验计时与 EvoEngine 内部受信任验收分别记录。规划层只接受绑定当前计划的外部建议，本轮 SGLang 对照是外部诊断证据。
