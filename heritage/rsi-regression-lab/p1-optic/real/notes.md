# P1｜3DRealCar 同车实扫与实拍配准

**结论。** 样本 `2024_06_04_08_27_51` 的原始 OBJ 和 10 台位的 ARKit 相机共用同一世界坐标，无需平移、缩放或拟合。可以作为同一辆大众 SUV 的外形、机位、车轮与车身连接处，以及视角变化下外观的实拍对照。车窗、镜面高光和偏离采样方向较大的机位存在明显缺口，现有结果适合诊断，还达不到完整可重打光的车辆资产标准。

## 坐标与调用

- `results/cameras.json` 给出每个机位的原图路径与原尺寸、像素内参 `K`、`camera_to_world_arkit`、OpenCV 正 Z 相机的互逆位姿，以及可直接用于投影的 3×4 `projection_opencv`。顶点世界坐标用列向量 `[X,Y,Z,1]` 左乘投影矩阵，再除第三分量。`mesh_to_world` 是单位矩阵。
- 原始 OBJ 与 `results/vehicle_world.obj` 都保持 ARKit 右手、+Y 向上、名义米制世界。后者是用四个源帧的代理手工粗轮廓相交并滤去近地面构件后保存的三角网格，保留 15,096 面，未经补洞、平滑或重建。原始 23,808 顶点、44,910 面，含地面和部分邻车。未用实物尺寸测量验证绝对尺度。
- 原始 `cameraPoseARFrame` 按行优先重排为 `camera_to_world_arkit`，使用 OpenCV 时取 `diag(1,-1,-1,1) @ inverse(camera_to_world_arkit)`。10 帧旋转行列式距 1 的最大误差为 4.2e-7。用 JSON 的 4×4 `projectionMatrix` 和原 JPG 尺寸独立还原 `K`，含半像素约定，最大差 5.4e-5 px。该数值验证的是元数据约定。实际空间对齐另外由下方留出图评估。 [Apple 相机位姿](https://developer.apple.com/documentation/arkit/arcamera/transform.md) · [Apple 相机内参](https://developer.apple.com/documentation/arkit/arcamera/intrinsics.md)
- Blender 相机的局部相机约定可直接使用 `camera_to_world_arkit`。若工程采用 Z 向上，把网格顶点和相机外参同时左乘同一个绕 X 轴 +90° 的世界变换，并保留各帧原图的内参与画幅。

从实验目录运行，传入本地原始数据与额外视图目录。依赖 Python 3.9+、NumPy 和 OpenCV，全部在 CPU 执行，输出约数 MB。

```sh
python3 real/register_capture.py \
  --capture /path/to/capture/3drealcar-2024_06_04_08_27_51 \
  --extra /path/to/additional_views \
  --annotations real/regions.json \
  --out real/results
```

4 个补充帧和相机 JSON 取自官方分卷，已核对 CRC。已保存样本直接复跑无需联网。试验划分与代理手工轮廓在 `real/regions.json`，更换车辆时需给出本车的源帧轮廓，并检查脚本的近地面条件。

## 真实留出视角

用 `00000 / 00184 / 00391 / 00594` 四张实拍作源。对每个留出机位先用裁剪后的三角网格生成 z-buffer，再把可见点投到源相机，仅接受落在源车轮廓且与源深度相差不超过 4.5 cm 的投影，按视线角选像素最接近的来源。留出帧只提供相机位姿和最终对照照片，代理手工留出轮廓只计算指标。四张新增照片从同一采集目录提取。原始网格来自整个扫描序列，因此这个实验检验的是**未用该照片取色时的跨视角外观**，不用于估计独立重建误差。

| 留出帧 | 最近源方向差 | 轮廓 IoU | 网格沿世界 X 偏 25 cm 后的 IoU | 实拍车身区域着色率 | PSNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 00806 正前 | 4.8° | 0.806 | 0.692 | 77.2% | 14.65 dB |
| 01013 正后 | 10.3° | 0.846 | 0.744 | 82.5% | 10.68 dB |
| 00291 对侧后四分之三 | 63.1° | 0.792 | 0.728 | 59.9% | 11.21 dB |
| 00529 侧门近摄 | 70.2° | — | — | — | — |
| 00765 前四分之三 | 4.1° | 0.836 | 0.753 | 84.5% | 15.91 dB |
| 01000 后四分之三 | 2.0° | 0.822 | 0.739 | 81.0% | 12.18 dB |

方向差以裁剪网格中心为基点。IoU 以 480 像素宽的代理手工粗轮廓为基准，平移对照仅验证实测位姿优于该固定偏移。着色率的分母是代理手工标出整车区域，PSNR 仅在有预测且落入参考轮廓的像素上计算，无曝光或白平衡补偿。近摄车身越出画幅，只做视觉对照，其几何投影内有 90.4% 像素可从源取色。

本地复跑生成的对照图 `results/holdout_comparison.jpg` 从左到右是实拍、网格叠加与代理手工边界、跨视角重投影、取色覆盖。各帧另有横排大图。正前格栅与正后车灯位置能辨认，对侧车轮、玻璃、高光出现缺色、错位和边缘破碎。PSNR 范围 10.68–15.91 dB，不能把该结果当材质贴图或新视角成片。驾驶舱、独立轮组几何、轮胎胎面和车底未在本轮获得充分证据。

## 授权与来源

发布方明确声明数据集采用 Apache-2.0 并允许商业使用。公开分发样本、重投影图或裁剪 OBJ 时，随资产保留许可文本、适用的原始声明和来源，标注对 OBJ 及照片所做的修改，随附源数据的 NOTICE 如存在也应保留。Apache-2.0 不授予商标使用权。这里使用已公开脱敏的原帧做技术对照，未核得车辆品牌或街景标识的独立许可。 [发布方许可声明](https://github.com/xiaobiaodu/3DRealCar_Toolkit#free-commercial-usage) · [Apache-2.0 条款](https://www.apache.org/licenses/LICENSE-2.0) · [数据目录与下载](https://xiaobiaodu.github.io/3drealcar/download.html) · [官方 600–800 分卷](https://drive.google.com/file/d/1pRkrOaJTKEZgV_0B47_wDDxdo711kZzJ/view)
