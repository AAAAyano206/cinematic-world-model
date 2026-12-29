# 电影世界模型

**复用冻结的车辆状态预测网络。** [五引擎四秒预演与实跑记录](https://github.com/AAAAyano206/epic-scene-replication/tree/main/contracts) · [宽机位画面](https://github.com/AAAAyano206/epic-scene-replication/blob/main/contracts/evidence/wide/preview.mp4)

## 架构

```mermaid
flowchart LR
    A["八帧观测与已知参数"] --> B["对象注意力与递归分支"] --> C["472 帧状态与接触概率"]
```

## 安装与快速开始

Python 3.10+、NumPy。学习模型需要安装 `.[torch]` 并提供校验过的 PyTorch 权重。

```bash
python -m pip install ".[test]"
cwm examples/input.json --out output
python -m pytest -q
python examples/reproduce.py --out output
```

默认样例用独立的匀速基线，输出 5 个未来样本。学习模式使用 `method:checkpoint` 并绑定权重 SHA-256，输出完整 472 帧及三类接触概率。 [输入示例](examples/input.json) · [实际输出示例](examples/output.json)

### 冻结检查点实跑

安装 `python -m pip install ".[torch]"`。以相邻车辆仓中的检查点为例，先确认权重已从 Git LFS 取回，再执行以下命令。观察输入来自主仓实际重算的前 8 帧，权重字节散列随输入绑定。

```bash
python examples/reproduce.py --checkpoint ../cinematic-vehicle-dynamics/worldmodel/records/weights/factor32.pt \
  --out output/checkpoint
```

[实际观测窗口](examples/checkpoint-observed.json) · [实际模型评价](https://github.com/AAAAyano206/epic-scene-replication/blob/main/contracts/evidence/evaluation-model.json)

## Python SDK

`inertial(history, parameters, horizon)`、`predict(history, parameters, checkpoint, expected_sha256)`、`pack_solver_history(result, config)`。稀疏部件条件提供 `signed_coefficients`。 输入输出字段及坐标轴遵循[主仓协议](https://github.com/AAAAyano206/epic-scene-replication/tree/main/contracts)。命令执行失败时返回退出码 2，评价结果中的 fail 是实验结论，仍会写出报告。

## 技术边界

复跑项目教师检查点属于单一驾驶模板四秒外推。模型有 8 帧前缀限制，历史记录存在临界翻滚外推失败。检查点只做 CPU 推理。训练、MiniMax H3、NVIDIA Cosmos、WorldMax、外部生成或部件条件控制的视频支路在本轮均未执行。

## 来源与研究迁移

保留冻结权重的网络参数名与推理语义，分离训练依赖。稀疏条件核可独立运行，当前影片链路不消费该核。 历史由项目归档入口管理。 [可追溯来源](docs/sources.md) · [许可证状态](LICENSE)

## 同工程仓库

[项目主仓](https://github.com/AAAAyano206/epic-scene-replication) · [车辆动力学](https://github.com/AAAAyano206/cinematic-vehicle-dynamics) · [神经渲染](https://github.com/AAAAyano206/cinematic-neural-rendering) · [制作](https://github.com/AAAAyano206/cinematic-production-engine) · [世界模型](https://github.com/AAAAyano206/cinematic-world-model) · [评价](https://github.com/AAAAyano206/cinematic-evaluation)

## 研究交接 · 2026-12-29
[日报](research/2026/12/29) · [知识库](knowledge) · [接力计划](roadmap) · [验收基准](baselines) · [同刻视频、慢放与消融](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-refit/shot)

输入八帧车辆状态及五个已知参数，通过 factor32 预测余下 472 帧。本例接近倒扣。临界场景失败，不能取代接触求解器。 [五引擎集成验证](https://github.com/AAAAyano206/epic-scene-replication/tree/main/contracts)。下图来自主仓实跑的对照镜头，独立 CPU 示例的能力见上文。

![四秒抽帧](research/2026/12/29/eight.jpg)

### 保留原提交的研究来源

- [world-model-controls](heritage/world-model-controls) · a886029d04fa10a196f26089b8d1bd11493b4a8c
- [event-condition-encoder](heritage/event-condition-encoder) · 84cab5963a2cf53c034bfdcf0cc11cb1112e9135
- [chase-generation-protocol](heritage/chase-generation-protocol) · a52472bb7294220f1021b23b429dc80d222e9935
- [rsi-regression-lab](heritage/rsi-regression-lab) · b49b079310efac995bd0f9692d386115603740dc

旧脚本按当时环境保存，不随 SDK 执行。原路径和失效引用用[跨仓映射](https://github.com/AAAAyano206/epic-scene-replication/tree/main/docs/refit/migration)查找。原文件许可没有改变。

[epic-scene-replication](https://github.com/AAAAyano206/epic-scene-replication) · [cinematic-evaluation](https://github.com/AAAAyano206/cinematic-evaluation) · [cinematic-neural-rendering](https://github.com/AAAAyano206/cinematic-neural-rendering) · [cinematic-production-engine](https://github.com/AAAAyano206/cinematic-production-engine) · [cinematic-vehicle-dynamics](https://github.com/AAAAyano206/cinematic-vehicle-dynamics)

### 测试边界
默认 pytest 发现范围是当前发行包的 tests。首次整合的远端流水线误收集了历史实验的同名模块、外部包与独立工作目录测试，未能完成。旧环境按各自的说明在 heritage 子目录复现，不计入 SDK 的通过数。归档的完整性另由主仓逐文件、提交和媒体校验。
