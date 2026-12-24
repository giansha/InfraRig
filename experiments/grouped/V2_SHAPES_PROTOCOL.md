# V2 · Grouped GEMM 未见行分布盲测协议（`V2-new-shapes`）

**状态：已冻结待独立实测揭晓（Freeze-before-reveal）。** 本协议对应 [holdout_manifest.json](../validation/holdout_manifest.json) 中预先隔离的 `V2-new-shapes` 候选，检验 `v0.2A` 新增的 `subcore_analytical` 提供者（通过 `execution_device` DES 重放）在**未见专家行分布与填充边界**上的预测泛化能力。

## 一、冻结任务与隔离边界

- **数学任务**：四专家连续分组 FP32 SIMT GEMM，固定总行数 $300$、$N=128$、$K=256$、分块 $M \in \{4, 8, 16\}$。
- **未见行分布（严禁与 T6 已揭晓的 `[79, 77, 73, 71]`、`[263, 19, 11, 7]` 重叠）**：
  - `v2_graded`：`[113, 89, 59, 39]`（梯度分布，检验非均匀尾块与跨专家 CTA 分布）
  - `v2_extreme`：`[281, 9, 7, 3]`（极端长尾倾斜，检验小专家高填充浪费下的 `M=4/8/16` 排序）
- **目标实现与设备**：冻结版 `benchmark.cu`（标量实现，静态寄存器 38、静态驻留上限 `24 / 12 / 6` CTA/SM），目标设备为 RTX 4070 Laptop（`36 SM`、名义 `1.98 GHz`、4 sub-core/SM）。本测试检验**已知设备与已知实现下的未见形状迁移（V2）**，不代表新硬件（V4）结论。
- **冻结前零泄漏核查**：在当前仓库历史与可访问切片中，上述两组行分布不存在任何历史计时、计数器或轨迹记录。

## 二、允许输入与对照模型

冻结预测仅使用静态硬件规格、静态编译驻留上限（`24 / 12 / 6`）与静态循环指令摘要，**禁止使用任何目标形状实测耗时或计数器**：

1. **主模型（`subcore_des`）**：[infrarig/library/subcore.py](../../infrarig/library/subcore.py) 的 `subcore_analytical()` 经 `execution_device` DES 物化与确定性重放（同时校验零代码 Model JSON 的 `sha256`）。
2. **基线一（`physical`）**：[sufficiency.py](sufficiency.py) 的物理分块 + L2 + 共享内存吞吐下界（无子核屏障隐藏与 Scoreboard 串行加载链）。
3. **基线二（`pipeline`）**：[sufficiency.py](sufficiency.py) 原有静态依赖链模型（无子核 CTA 隐藏与统一 LSU Wavefront）。

三组显式情景（非概率置信区间）：
- `central`：`1.98 GHz`、`32 B/SM/cycle` L2、`256` 周期加载延迟、`1000 ns` 发射；
- `fast`：`2.40 GHz`、`64 B/SM/cycle` L2、`128` 周期加载延迟、`500 ns` 发射；
- `slow`：`1.20 GHz`、`16 B/SM/cycle` L2、`512` 周期加载延迟、`3000 ns` 发射。

## 三、测量、并列与验收规则

- **测量口径**：同一进程内交错轮换 `2 负载 × 3 M`，使用与原 T6 / V3 相同的 CUDA Graph（每样本连续 64 次启动，除以 64），预热 6 轮、有效采样 21 轮，且每组合先通过独立 CPU 逐元素数值校验。
- **波动与弃权规则**：
  - 任一配置相对 MAD 超过 `10%` 时标记该负载不稳定（保留观测但不计入方向与首选得分）；
  - 预测并列带为 `3%`；实测可判定带为 `max(3%, 2 * max(relative_MAD))`；跨 `central/fast/slow` 三情景唯一胜者一致时给出唯一首选，否则弃权（弃权不计为零损失，单独报告覆盖率）。
- **预定验收门槛（揭晓后不修改）**：
  - 绝对误差：中心情景 6 点 MAPE $\le 20\%$（同时报告相对 `physical` 与 `pipeline` 的改善）；
  - 方向准确：可判定对中方向命中率 $\ge 80\%$；
  - 唯一推荐 / 集合筛选：推荐最大损失 $\le 10\%$，3% 保留集合最大损失 $\le 5\%$；单点离线求解预算 $\le 30\text{ s}$。

## 四、复核与冻结重算入口

```powershell
python -m experiments.grouped.v2_shapes_study --verify
```
