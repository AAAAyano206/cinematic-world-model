# WM4 学习与推理
继承动力学仓公开快照 46e796ed 中的训练脚本、分组、验证分数、权重和反例，媒体仍在[主仓报告](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-world)。运行推理优先使用本仓 SDK，校验 records/weights/factor32.pt 后读取前八帧。历史批处理训练需动力学包和 PyTorch，训练脚本使用工作目录相对路径，需要先按主报告生成数据。禁止将测试结果输入预测。
