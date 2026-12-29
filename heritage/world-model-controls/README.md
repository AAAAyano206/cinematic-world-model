# 世界模型同镜控制对照

同一四秒镜头分别给 Cosmos 深度、实例分割和图像边缘，三个版本均保留了翻滚的大致时刻，**联合验收 0/3，合格 0 秒**。后续 Forge W1–W3 追查深度通道和局部增强。边缘分数最高的 W1 实际提交了对象编号，真深度分数最高的 W3 又引入了警车尾部的假结构。

[Cosmos 六格同步对照](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-22-cosmos/outputs/compare.mp4) · [Forge W1–W3 同屏](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-23-forge/world3/outputs/w1-w2-w3.mp4)

## 同镜比较

项目原创《双索》的相机、提示词、种子 9652242 和四秒裁法固定。每次给 `nvidia/Cosmos3-Nano-Sim-Transfer` 一路控制。模型修订 `3af18a4b0fd3dad879b7010c6145f01f5e25723e`，四步采样，30 fps。每四个 120 Hz 底片时刻取一张控制图，共 120 帧。1344 × 624 装入 832 × 480，缩成 832 × 386，上下各 47 像素留边。尾帧额外复制 9 次供推理对齐。审片只看裁去尾部及留边的 120 帧。

| 控制 | 警车边缘覆盖 | 金库边缘覆盖 | 画面诊断 |
| --- | ---: | ---: | --- |
| 深度 | 97.19% | 92.04% | 路墩有体积，翻滚大致对时。远端车轮像圆盘，底盘新增蓝色管件。 |
| 分割 | 96.67% | 89.53% | 保住外轮廓，路墩变成路面标线，牵引车涂装串改。 |
| 边缘 | 79.69% | 80.70% | 街景、光线和皮卡更容易认出，金库侧面材质和门框细节失真。 |

五次推理提交中，两次技术失败或中止，三次成功回收。深度、分割、边缘从提交到下载分别为 45.47、42.38、15.19 秒。边缘复用了已预热服务，耗时只作运行记录。H3、C3 和 D 是旧版参照，其输入和制作方式有差别。逐物体边缘覆盖衡量投影附近线条，背景纹理与假结构也会抬高读数。Canny 阈值 25/65、三像素邻域、每 1/6 秒取样一次，内边界短于 25 像素的样本跳过。

## 真深度分支

| 分支 | 实际条件 | 边缘覆盖均值 | 审片 |
| --- | --- | ---: | --- |
| W1 | 第 0 通道对象编号误作深度 | 0.963293 | 金库为空白箱体，对象编号误接保留为失败对照。 |
| W2 | 第 2 通道米制相机深度 | 0.937404 | 金库出现锁盘，牵引车、双索和损伤仍未过。 |
| W3 | 真深度局部增强 | 0.959563 | 肋条与一根索更明显，警车新增假竖条，联合拒绝晋级。 |

W2 的米制深度由可见缓冲的第三个通道恢复。街区远景使用解析地面和地平线。W3 的高频残差限在 ±6 灰度，随后另在钢索的一像素邻域做最大值膨胀。两步组合后，索带的总变化可以超过 6。W1–W3 都是四秒、同种子、同镜头，合格均 0 秒。

## 离线复核

Python 3.10+、NumPy、OpenCV。先安装依赖，以下测试与历史表复算可断网运行。测试用合成小数组校验变换，用历史数据复算分数。

```sh
python -m pip install -r requirements.txt
python -B -m unittest -v
python -B evaluate.py archive data/boundary.csv
python -B branches.py data
```

`controls.py` 接受 NumPy `.npy` 单帧。深度输入为正米制光轴距离，分割是 0–12 编号，边缘输入为 OpenCV 的 BGR 彩帧。W2 输入为 `uint8` 四通道 Rebar 缓冲，顺序为对象编号、部件类、量化相机深度、可见性。W3 接收 W2 深度灰度图和同尺寸 Rebar 对象编号。可用 `--fit` 处理原生 1344 × 624 图像的留边。分割控制输出为 RGB，验收用无损编号图。

```sh
python -B controls.py depth depth-metres.npy encoded-depth.npy --fit
python -B controls.py w2 earlier.npy metric-depth.npy --right later.npy --fraction 0.8
python -B controls.py w3 metric-depth.npy enhanced.npy --ids rebar-ids.npy
python -B evaluate.py video ids.npz depth.mp4 seg.mp4 edge.mp4
```

最后一条从文件解码复测，需要同一素材目录下的控制编号与已裁好的四秒视频。评测器以视频文件名为分支名，每条 24 或 30 fps，取这两种帧率共同的时刻。首次本地验证使用 Python 3.15.2、NumPy 2.5.5、OpenCV 5.1.0，**6 项通过**。另复测主仓原有的三条成片，警车覆盖依次 **97.24%、96.63%、79.07%**，金库 **92.12%、89.61%、80.60%**。与归档值有差异，重测保留三组排序。公开原始表与当前版本重测应分别引用。

[历史编号图与控制说明](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-22-cosmos/controls) · [历史已裁四秒成片](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-22-cosmos/outputs)

## 重开条件

真深度在同一模板上的结论限于宏观动作及部分结构。输出没能同时保住双车双索、接触、旧伤和材质。审片来自执行代理及独立代理，跨模板和真人验收待验证。下一轮先引入可分别追踪的实例与部件身份，对轮组、索和车身永久变形预先定门槛，再做留出模板和同种子对照。

[Cosmos 原始实验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-22-cosmos/) · [W1 通道勘误](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-23-forge/world/) · [W2 真深度](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-23-forge/world2/) · [W3 局部增强](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-23-forge/world3/)
