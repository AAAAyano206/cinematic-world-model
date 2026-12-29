# 证据边界

输入八帧车辆状态及五个已知参数，通过 factor32 预测余下 472 帧。本例接近倒扣。临界场景失败，不能取代接触求解器。

[控制与结果](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-refit/shot) · [CPU 联调](https://github.com/AAAAyano206/epic-scene-replication/tree/main/contracts)。原始素材与底层运行条件见主仓。审片属于代理判断。跨模板待验证。

[四秒全程双车实验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-register) · 保留同一驾驶输入的有无双车接触、有无路墩、禁用顶棚塑性成对反事实。只用于诊断，任一去除接触均丢失翻转。轮心失真，禁止当作合格监督或训练集。本轮未训练世界模型。 P1 退回，跨模板待验证。

[四秒摄影纠偏 · Cosmos](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe)　Cosmos3-Nano-Sim-Transfer 完成六次同种子条件对照。机盖多出器材，部分条件提前冒火星，物理因果未过。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe/trace/cosmos-jobs.json)。P1 退回，跨模板待验证。

[四秒摄影纠偏 · H3](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe)　H3 三组测时记录及每步去噪速度检查。42 步没有一行触发三倍中位数限幅，不能把外观变化归功于限幅。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe/trace/h3-jobs.json)。P1 退回，跨模板待验证。

[四秒摄影纠偏 · Timing](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe)　同种子对照 Street、Clock、Load 的生成时钟与局部接触提示。前轮与墩投影相交仍晚于参考载荷事件。世界模型尚未学到逐帧接触。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe/timing/normal.mp4)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Joint](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　同种子空操作复现 Full，局部预测潜变量速度正时与错时对照。未证实车顶承力压溃可控。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/review/original.json)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Field](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　84 条局部条件正时和错时，解码区域对照。正时投影顶框变化 1.35，错时 1.40，无法确认结构压溃。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/review/fuse-local.json)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Load](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　低机位空操作与末步单因素对照，223 行被写入。投影区响应与结构变形分开评判。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/review/driven-local.json)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Pressure](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　同时输入四个轮心和顶框，锁定噪声与速度写入时段。验证写入与最终可见作用分开。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/review/pressure-local.json)。P1 退回，跨模板待验证。
