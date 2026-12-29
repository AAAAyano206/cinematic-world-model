# 多车追逐参考条件实验

保留历史 H3 实验的三套原始文字模板和四种道路描述。只替换环境变量，冻结每条提示词，避免复跑时改写输入。项目包含实验准备和对照结果，模型与远端提交器另行配置。

## 从零复核

Python 3.10 以上，仅标准库。运行 `python3 prepare.py take city --template front`，检查 take/prompts/city.txt。场景支持 sunset、city、bend、night。模板支持 wide、front、endpoints。运行 `python3 verify.py` 输出 12 个组合的散列，可与 [冻结表](hashes.json) 比对。复核通过，含重复输入、同名异文和非法路径测试。12 个组合只代表可构建输入。

## 如何读结果

|实验|控制方式|实际观察|
|---|---|---|
|[R01](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-14-h3-vehicle-baseline)|文字、首帧、首尾帧分别登记|初始纯文字 0/3 达到方位和可见性要求，选片仍有裁切|
|[R02](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-14-vehicle-transfer)|冻结正面调度，换城市、弯道、夜景|三条首跑都解决黑车出画，能读出反超的为 2/3|
|[R05](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-14-curve-reference)|首尾锚点与完整预演视频参考|目标 3 秒追平，估计时点从 1.13 接近到 2.54 秒，左边缘风险从 0 增至 56 帧|

文字、首帧、首尾帧和视频参考需要分开记录实际媒体。模板名不能证明送入了相应的参考图。下一步固定相机、模型版本和种子，成对复查追平时点和全车边界。不能拿一个时点抵消出画。
