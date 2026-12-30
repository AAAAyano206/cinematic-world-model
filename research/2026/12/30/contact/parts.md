# 四秒 H3 部件条件

[导出器](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/parts.py) 在同一 Cushion 冻结主机位上，从一份 120 帧/秒、480 帧的运动包生成 MiniMax H3 `field` 配置。验收点是前胎、顶框与冻结门伤各有可定位的投影，投影物理帧落在所属 token 窗内，原 worker 能消费配置。无条件时输出 `mode: empty`。无需人工标帧。

```bash
python3 research/2026-12-30-contact/parts.py \
  research/2026-12-30-contact/solver/new/motion.npz \
  /tmp/new-parts.json
```

`name` 取输出文件 stem，传入 `new-parts.json` 得到 `new-parts`。输入使用 NumPy 运动数组、同目录 `solve.json`、Coupled 主镜标定、扫描顶框节点和已有原生 token 表。读取 `solve.json` 的短墩高度、平面细分和 `witness`。旧包缺 `surface` 时从上一物理窗口的末态恢复，只有永久量时使用 `cap`。缺少门伤 `witness` 或首个增长没有前窗侧碰载荷时，跳过门条件。导出使用 Python、NumPy 和 Coupled 见证模块所需的 OpenCV。 [旧主机位](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/camera.py) · [画面与物理时钟](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-retake/physics.md)

## 时钟和筛选

物理帧 `P` 为 120 帧/秒，交付帧 `F` 为 24 帧/秒，同刻 `P = 5F`。沿用原生半开窗 `[a,b)` 和 `frame = 5a`，另记录实际投影的 `sample_frame`，保证 `5a ≤ sample_frame < 5b`。离线运动包允许选择块内采样点。延迟为零，目标 token 限 1–27。画面位置换算到 `42 × 24` 网格，去掉镜头后方、出画、位移过小和无法命中 worker 内部单元的事件，位移上限为 0.8 格。去噪步号为 6–12，`strength=0.85`，`bound=0.22`。 [原生布局](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/ablation/offline.json) · [原 worker](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/worker/field.py)

| 部件 | 选择和投影 |
| --- | --- |
| A 车前胎 | 既有轮墩峰值为正，且相应前胎的有限宽度胎面与短墩支撑面有负间隙。每轮每块取一个可投影的胎面点，沿活动支撑面投到路面以上，拒绝超过 117 mm 的校正。正峰值是整车量，左右轮由支撑面几何区分。 |
| A 车顶框 | 首顶载之后，使用各物理帧窗首的总形变。只保留至少 6 mm 压缩、压后节点在路面上方、顶面或外缘朝向镜头的点。权重取前 20 个物理窗的节点冲量。 |
| A 车左门 | 使用与 `register.py` 相同的首个永久增量前一帧及 `door.frame_start_witness`。取见证的 `x`、面板 `y=0.84 m`、`z=point[2]+0.56 m`，沿车长布置中心与左右各偏 0.24 m 的三点。两侧点取中心位移的 65%。只有整块门伤稳定、无新车间载荷且左面朝向镜头才导出，三点都从同一个车身锚点跟随位姿。 |

Cushion 和 `solver/new` 的门伤见证均在 **P110**，首次永久增量在 **P111**。面板中心均为 `[-1.160136431, 0.84, 0.580742005] m`，门伤在 P114 达到 **9.95248 mm**。验证逐事件核对 `register.py` 的原始见证坐标、静态面板锚点和后续保持幅度。 [门伤注册](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/register.py) · [接触见证计算](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/door.py)

## 实测

| 输入 | 前胎 | 顶框 | 左门 | Worker 合成张量写入 |
| --- | --- | --- | --- | --- |
| Cushion | 2 条，token 11。右前 P183、左前 P190 | 36 条，token 21–27，P355–450 | 15 条，token 17–21，P280–345 | 212 行，目标外 0 |
| `solver/new` | 2 条，token 11。右前 P183、左前 P190 | 39 条，token 21–27，P354–468 | 15 条，token 17–21，P280–345 | 225 行，目标外 0 |

两次导出各约 0.21 秒，重复输出逐字节一致。批查 Coupled 的 83 个顶层工况运动包，全部通过 JSON 与时钟检查。最小旧格式测得前胎和顶框条件，无载合成包进入空操作。原 `field.py` 使用 `32256 × 96` 的固定种子合成张量实跑，步骤 6 下三类单独调用均有目标行变化，步骤 5 不写入。首次尝试复查 `trial-control` 时，其路径已撤下，同轮改用仍可读取的 `solver/new` 完成验证。

两份包首顶载同为 P339。有效顶框投影最早在 P355 和 P354，分别晚 **133.3 ms、125 ms**。方向与画幅筛选只提供几何候选，主镜逐像素遮挡、Full 对应点和 H3 生成后的实际效果均待验证。本轮完成条件导出及接口实跑，成片联合验收和跨模板待验证。 [Cushion 输入](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/cushion/motion.npz) · [新解输入](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/new/motion.npz)
