# P7 · 解码、构图反馈和重新生成

[原速、慢放与各轮失败对照](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-inversion) · [运行依赖、输入与复跑顺序](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-inversion/engine) · [终版量测](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-inversion/refine/settled.json)

保留 P6 首次侧击的受力反馈与旧伤，比较转向避让、右侧斜面、四点车顶和地面摩擦。初始几何重叠、左右命名错误和步长敏感均计入失败记录。60–63 号才使用更新后的四组细步长，翻滚、滑距与受力代理可复验。仅验证同一四秒实验，未获实车标定和电影级视觉验收。

本目录为专项代码与数据摘录，需要按主仓目录和对应上游输入复跑。不要将 31–46 号的早期列标签直接用于火星定位。跨模板待验证。

## 复核

[retake.py](engine/retake.py) 支持本地 GPU 和已测数据两种回放，决策限定在机位参数内。已复算两个分支，轨迹选择和指标与原日志一致。[continuity.py](engine/continuity.py) 在主仓的 engine 目录运行，核对 6c 相对 6b 的双车运动状态。复跑详见[主仓说明](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-inversion/engine)。
