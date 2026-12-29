# 逐项验收与两轮自动反馈

当前方案合并为 12 项，静态六角和原生单车跟拍通过限定检查，最早缺口为 P3。自动选机位有正向指标，但匿名复核仍无法可靠辨认打轮方向和车速变化。完整性失败必须退回，不能让后续阶段覆盖。执行过两代自适应相机搜索，没有通用自主算法改写或持续进化证据。

独立运行 python3 -B loop/test_gates.py 可测试检查逻辑。主仓含全部素材及文件指纹，复核或生成需在[主仓实验目录](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-recheck)运行。专项仓中直接执行 gates.py 会报告素材缺失。详见 [复核方法](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-recheck/loop) 和 [匿名复验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-recheck/pace-review)。跨模板待验证。
