# 部件反馈与相机路由回归

两代按分区差距调节潜变量更新并训练。invalid 为相机误选导致的无效记录，revised 为相同权重纠正后的复算。开发集分数改善不能替代整片验收。控制程序仍由代理改写。

[主仓完整实验、运行上下文与全部录像](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-radiance) · [3DRealCar 数据来源](https://github.com/xiaobiaodu/3DRealCar_Toolkit#free-commercial-usage) · [许可](LICENSE-2.0.txt)

文件为专项摘录，按主仓目录结构复跑。同车实拍素材经过深度解投影、三维训练与虚拟相机重渲。对照页中有缩小的原始照片。

过滤异常机位后又跑两代。第二代全图分数上升，车壳误差却增加，自动退回第一代。
