[P1 R113 的完整实验、输入依赖与复跑说明](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-rig112/adapt)

独立训练命令为 python loop.py 1122，种子还包括 1123、1125、1126、1127。需 CUDA 与 PyTorch。public-input.json 只含训练所需的数据。真实侧面标签隔离在主仓，集中评估时需恢复到主仓实验目录 adapt/ 下运行 score.py。两种候选均被否决，原因见主仓记录。
