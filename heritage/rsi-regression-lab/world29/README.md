# 训练难例反馈与多目标回退

[实验与基础训练](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-world) · [二次留出](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-world/second) · [自动返工](code/revise.py)。完成基础训练并在当前工作目录保留 fit.npz 和 out/factor32.pt 后，运行 python code/revise.py 3，另复跑种子 4 和 5。

每一轮按开发误差和已尝试次数选择训练目标，每 100 步更新训练集难例权重。三路各三代均被位置或车损保护条件否决。开发组被反复使用，不能当作独立留出。新算法由编程代理提出，未达到自主修改源码的递归自我改进。
