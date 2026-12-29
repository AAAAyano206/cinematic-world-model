# 源码与数据来源

保留冻结权重的网络参数名与推理语义，分离训练依赖。稀疏条件核可独立运行，当前影片链路不消费该核。

- [冻结车辆网络对应代码](https://github.com/AAAAyano206/cinematic-vehicle-dynamics/blob/46e796ed5671d341575773e609a9fbc5eecf42c8/worldmodel/code/train.py)
- [版本化检查点记录](https://github.com/AAAAyano206/cinematic-vehicle-dynamics/blob/46e796ed5671d341575773e609a9fbc5eecf42c8/worldmodel/frozen.json)
- [稀疏事件条件编码](https://github.com/AAAAyano206/event-condition-encoder/blob/84cab5963a2cf53c034bfdcf0cc11cb1112e9135/conditions.py)

CPU 样例只使用项目生成的合成场景。Python、FFmpeg 和模型权重沿用各自的分发条款。
