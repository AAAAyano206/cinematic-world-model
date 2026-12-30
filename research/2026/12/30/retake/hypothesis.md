# 四秒 H3 假设 · 让短墩在碰前就成为可追踪的同一物体

**待验证假设**　只增强英文提示词对短墩的物件身份约束，要求它是有两个明确端面的独立短墩，且从首次出现到绊轮始终固定在同一处。这样能否让 MiniMax H3 在四秒原速主镜里拍清「可见间隙、同一短墩绊轮、轮心随后抬升」，并保住 Full 的湿路摄影与倒扣长滑？

## 历史对照与单变量

Coupled 第四批匿名审片 **0/4**。Full 在零基 **F042–043** 最能看清独立短墩端面和前轮下缘，F044 前轮抬起。Driven 在 F038–039 已出现短端面，随后却被车头挡住，亮条与前轮投影相叠。Passive 和 Pressure 使用同一 Cushion 引导，在 F042 才与斜长条相交，审片未确认局部位移场改善了绊轮。历史证据把问题缩小到短墩能否在触发前后被认作同一实体。单看火花、像素差或前轮抬起都无法回答这一点。 [第四批盲审](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/review/blind4.md) · [解盲](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/review/key4.json) · [同输入对照](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/README.md#第四轮--把数值改进送回摄影机)

**A** 使用原版 [action.txt](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/inputs/action.txt)。**B** 只替换其中以 `At 1.53` 起头的短墩句，增加有限端面和同一物件的空间连续性。每对 A、B 共用 Full 的引导、首尾图、H3 版本、采样配置和随机种子，使用关闭局部场的空操作路径。首对沿用历史种子。四秒成片统一取原生 **24 fps 的 F000–095**，静音原速，五倍慢放使用同一画面序列。Full 和 Echo 作为历史复现记录，单对结果的结论限于该种子。原文字的右前轮称谓作为既有条件保留，审片按同一只实际可见前轮的时序判断。Cushion 机械见证的左前胎面记录只用于解释该版本的几何，不能替 H3 画面认定具体轮位或接触点。 [Full 引导](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/inputs/full.mp4) · [首图](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/inputs/hero.png) · [末图](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/inputs/landing.png) · [输入与配置](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/method.md#同输入生成) · [Cushion 几何见证](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/audit/cushion-review.md)

## B 组完整英文提示词

```text
A single uninterrupted live action aerial tracking shot of a practical full-speed car stunt filmed on a closed wet industrial boulevard. Precisely two real sedans moving fast to the right. Follow the guide video ONLY for the blocking, camera, timing and direction of the roll. Use the first photograph for all vehicle materials and weather. The nearer midnight blue sedan is the only car that rolls. The far graphite silver car stays upright on four wheels the entire time. 0 to 0.85 seconds: both are already racing at speed, spinning rims, spray trailing. At 0.88 seconds the silver car's front corner sideswipes the navy car's rear door, pushing it sideways. At 1.53 the navy car's front right wheel physically strikes one compact, freestanding diagonal concrete divider with two distinct end faces and wet tarmac visible beyond both ends; it is the same short block, fixed in the same spot on the road from its first appearance through the wheel strike. A heavy kick, suspension bottoms, car tips once sideways onto its flank, undercarriage exposed as it rolls through 90 degrees. By 2.85 seconds it lands heavily UPSIDE DOWN ON ITS ROOF with a burst of safety glass, roof edge buckling. Keep all four tires in air for the FINAL FULL SECOND as the car skids on its crushed roof without stopping; a few short sparks scrape from the actual roof contact point, wet spray streams back. The silver sedan overtakes to the right, completely separate and still upright. Real dirty steel exhaust, dark wheel wells, reflections of warehouse windows sliding across curved glass, rotating spokes, subtle road streaks. Overcast afternoon. Smooth fast camera matched to reference motion, no cuts, no camera occlusion, no transition, no floating, no extra vehicles, no graphics. Maintain correct identities all the way to the final frame.
```

## 反证标准

1. **先盲看原速，再用慢放定位。** 匿名随机排放 A、B。原速先完整看四秒，再各自复述哪辆车碰了谁、哪只可见前轮被什么绊住、哪辆车翻滚和滑行。慢放逐帧核对 **F035–045**，记录短墩首次可辨帧、最后明确间隙、首次可读绊阻和轮心开始上移的帧。画面重叠只记重叠。 [冻结审片标准](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/review/criteria.md)
2. **局部通过要求 B 严格优于 A。** 碰前至少三个连续源帧能追踪同一短墩，其中至少一帧能看到两个端面及端外路面。随后能按顺序读出该前轮被同一端面绊阻，下一步才见轮心抬升。若 B 仍像横跨车道的长条、出现第二墩、墩随车滑走、先翻再绊，或接触被遮住而无法作上述判断，本对否决。A、B 若都读得清且表现持平，也不支持本变量带来增益。
3. **四秒整片仍按联合门槛裁决。** B 若靠机位突变、遮挡、掉轮、轮墩互穿、身份混淆、提前变形或缩短可追踪滑行才显出短墩，整片退回。保留湿路反射、车身明暗、连续单次翻滚、另一车直立和蓝车在 **F060–095** 相对车道线的可追踪滑移。若能看见驾驶舱，同查驾驶位与方向盘、座椅和中控的相对位置。即使短墩局部通过，侧碰受力面或顶盖首触、残余压溃仍不可判时，整片也不通过。 [第四批失败依据](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/review/blind4.md) · [四秒联合门槛](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/review/criteria.md)

本稿为文字预登记，未执行生成或审片。
