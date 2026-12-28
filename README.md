# 部件与事件条件编码

**G48–G53 全部止于四秒样片。** 原生参考在 G50 第二代带来 **3/3 对方向响应**，接触、车损和时序的联合门仍为 **0/3 对通过**。G53 第四代的四支点向量确实注入了正确的目标序列行，独立模型盲审仍为 **0/3 对证明局部受力改善**。

本仓提供可离线复用的 G53 部件条件算子和真实结果复算。条件描述和实验目标来自原创三维镜头，同一段翻滚到倒扣滑行。运行代码只需要 NumPy。

[校正后的第四代同种子原速对照](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-24-g53/compare-g4/g4-seed2-base-vs-jflux-original.mp4) · [G52 回弹开关原速对照](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-24-g52/review/g52-pair-s1-full.mp4)

## G48–G53 的实际分支

| 轮次 | 被检验的条件 | 结果 |
| --- | --- | --- |
| G48 | 部件时空适配器、残差引导、时间打乱、零更新 | 零更新三条各 14 步，原始文件与各自同种子基础文件字节相同，复现基础模型的失败。全族停止。G49 更正了旧记录的翻滚方向，旧的方向通过字段作废。 |
| G49 | 显式有符号翻滚、查询变形与稀疏限制 | 两代均 0/9 合格。第二代前五步在每步 50 层生效，作用通道为每头 25%，仍出现重影、方向和承重点错误。 |
| G50 | 有序多视图与原生视频的正向、反向、零参照 | 两代各 0/9 合格。第二代正反方向 3/3 对分离，首触和回弹均无法确认，零参照三条也失败。 |
| G51 | 源参考接地火花开关 | 两代各 0/6 合格。第二代下沿火花有无区分 6/6，接地时序、对应承力点和车顶形变仍不可判。84 条数值保护记录全部零触发。 |
| G52 | 同种子对照，移除源视频的车顶局部回弹 | 新生成 3/3 回收（667–675 秒）。与三条已有控制配对，6/6 屋顶局部回弹均不可判，0/3 对证实响应。 |
| G53 | 冻结去噪轨迹并改动指定部件行 | 第一代出现前段漂移，第二代几何登记后仍未证明接触，第三代有真实连续振幅但遗漏第 4 支点，第四代解决重叠支点与打包索引后，盲审继续否决。 |

[主仓 G48](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-24-g48/) · [G49 含方向勘误](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-24-g49/) · [G50](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-24-g50/) · [G51](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-24-g51/) · [G52](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-24-g52/) · [G53](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-24-g53/)

## 复用算子

- **G53 第三代**　`donor_force` 计算增益 3 × 注册振幅 ×（引导轨迹 − 基础轨迹）。同格以最大振幅或同一时刻最近点指派到独占支点，真实登记结果见 `g3-registered-cells.csv`。振幅来自按部件分别应用的门控循环单元（Gated Recurrent Unit，GRU）。留出的材料增益上，相对全零预测器的均方根误差为 0.402，反转时间基准为 0.996。留出发生在同一模拟模板内。
- **G53 第四代**　`signed_coefficients` 从物理力序列提取两个 token 起点之间最大绝对值的有符号增量，并乘当前时刻的预测幅值和接触史门。每 17 帧的 token 起点为 0、1、5、9、13，物理以 120 Hz 采样，视频为 24 fps。`registered_flux` 取基础特征沿图像向上的中心差分，并减去该差分的通道均值。每个支点只在本身投影和已登记轮廓相交处写入。重叠点按真实覆盖数归一，同一格可以保留多支点贡献。旧伤格以及允许时段外的格均置零。
- **真实打包行**　`inject_packed` 先用目标索引表把视频局部行映到真实打包行再执行增量。`lock_packed` 保留所选行的原生更新并恢复其他行。第四代 v2.1 曾混用局部与打包索引。v2.2 的三条正式收据为相同的打包范围 36678–68933，另两条错用参考位置的对照范围为 36686–68941。错参对照有真实注入，配对条件不成立。

`conditions.py` 接受本机数组。力和预测形状为 `[物理时刻, 部件]`，接触史为 `[token, 部件]`。特征为 `[token, y, x, 通道]`，支点投影为 `[部件, token, y, x]`，注册和旧伤遮罩为 `[token, y, x]`，允许时段为 `[token]`。原实验用 4 支点、32 × 24 × 42 个格和 96 通道，显式允许 token 13–16。通用函数也可处理对齐的小数组。

## 离线复跑与证据

Python 3.10+，安装 NumPy 后下列命令可断网运行。

```sh
python -m pip install -r requirements.txt
python -B -m unittest -v
python -B audit.py
```

首次本地验证使用 Python 3.15.2 和 NumPy 2.5.5，**7 项通过**。合成测试检验算子在未来输入变化、反号、事件切断、常量特征、旧伤保护及打包前缀下的行为。真实数据复算使用如下记录。

- **G53 第三代逐步力与登记行**　三个种子 63、76、74 行。13 个有历史依赖的去噪步中，逐步力与运行日志最大误差约 `3.81e-6`。将每个支点的 L2 范数平方后跨步求和，得到第 4 支点 c3 三组均 0 行、0 能量。以相同登记行比较去接触史门的振幅，三组均 0 行变化。实际投影的旧伤保护区与登记行交集同样为零。第一步无可用前态，故总计 14 步中的有效复算是 13 步。离线回放从历史逐步范数和稀疏登记表重算统计，未重载去噪轨迹。
- **G53 第四代离线消融与运行收据**　校正后每步 14、13、8 行非零。c3 单支点消融分别改变 13、13、8 行。带符号力增量反号后的向量和为零，切断物理事件后 0 行残余。运行收据的非零行数与离线一致，力 L2 可复核至 `1e-6`。这些是数值控制证据。
- **提前分叉**　G53 第一代原始解码差异在 F25/F17/F21 出现，早于拟保护前缀结束。第三代以平均绝对像素差超过 0.1 为阈值，首差为 F17/F11/F9，分别比直接支持 F43 早 26/32/34 帧。G52 源参考 F0–36 解码相同，F37 首次解码差异，物理外凸自第 201 个物理步开始。物理步、源视频帧与生成视频帧分别计数。生成结果的 F0–36 每帧平均约 19,513、65,646、42,065 个像素差超过 24，配对前缀已出现显著差异。

[第三代逐支点历史审计](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-24-g53/evidence/g3/attribution-counterfactual-audit.json) · [第四代数值反例](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-24-g53/evidence/g4/offline-reverse-tests.json) · [第四代盲审](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-24-g53/review/director-g4-final.md) · [G52 物理和解码时钟纠错](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-24-g52/FINAL_REPORT.md)

## 验收边界与重开条件

像素首差只能定位分叉时刻。局部受力仍需在同一根顶梁上辨认加载、卸载和残余，旧伤还需跨遮挡重新对应。独立模型盲审保留了翻滚、倒扣长滑和湿路摄影的大体结构，局部接触与旧伤均没有通过。跨模板和真人验收待验证。

下一轮先选能同时看清同一根顶梁与接地点的机位，冻结前缀一致性门、可读的部件追踪、同种子零与符号反例，再检验另一条模板的保持性。
