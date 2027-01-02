# TouchLab

[Tissue 1.11 宽底深抓](interaction/宽底深抓.md) 移除底盘，调整半球轮廓和抓握力度，附 Blender 工程与两条实录。

[Tissue 1.10 用力抓握与指腹贴合](interaction/用力抓握.md) 新增握紧控制、实际掌移显示和食指截面慢放。

[Tissue 1.9 抓揉与自重](interaction/抓揉与自重.md) 该版本包含整体抓揉、自由回摆、底座升降和重力沉降测试。

[Tissue 1.8 平滑过渡](interaction/平滑过渡.md) 降低指腹边缘隆起，提供压痕圆滑与外扩范围控制。

[Tissue 1.7 局部挤压](interaction/局部挤压.md) 提供指腹挤压、周围隆起和接触承力调节。

[Tissue 1.6 三档手感](interaction/三档手感.md) 提供超柔、柔软、厚实三档与同步对照视频。

[Tissue 1.5 哑光半球](interaction/哑光半球.md) 提供两种组织手感与横揉、拍打、食指戳压、牛奶喷溅四个可编辑场景。

[Tissue 1.4 固定半球](interaction/固定半球.md) 支持自重沉降、手掌深压、指腹横揉与释放回弹。

Blender 4.5 的两个独立插件，用于直接编辑手部接触和液体交互。

| 用途 | 安装文件 | 工程 | 3D 视图侧栏 |
| --- | --- | --- | --- |
| 手部接触 · Fixed 2.5.1 | [touchlab_fixed.py](hand/touchlab_fixed.py) | [TouchLab_Fixed.blend](hand/TouchLab_Fixed.blend) | TouchLab |
| 碗、液体与弹性软球 · Flow 1.12.0 | [touchlab_flow_ball.py](touchlab_flow_ball.py) | [Bowl.blend](deliverables_1_9_v19/Bowl.blend) | Flow Ball |

## 安装和升级

1. 从发行包解压两份 Python 文件。若已经安装同名旧版，先停用旧版，保留一份原项目副本。
2. 在 Blender 的「编辑 → 偏好设置 → 插件」中选「从磁盘安装」，分别选择需要的单个 `.py` 并启用。打开工程或从空场景开始，3D 视图按 **N**。
3. 只试用配套工程时，也可以在 Scripting 中选择对应的同名内嵌脚本，光标放在文本编辑器里按 **Alt + P** 运行一次。使用已安装的插件时跳过此步骤。每次启动渲染进程都要能加载对应插件。
4. 两份插件可以同时启用。它们各自创建、驱动自己的手和接触面，使用同一文件中的独立场景即可。若场景同时带有两种插件标记，求解会跳过，避免同时改同一套对象。

[手部操作](hand/README.md) · [液体操作](deliverables_1_9_v19/使用说明.md) · [修复与复测](REPAIR.md) · [回归测试](tests/blender_regression.py)

推荐直接打开 [清水实时实验台](deliverables_1_9_v19/ClearWater.blend)，用 G X 轻移碗再松手，观察水面回摆。[水体改动与原生 FLIP 对照](WATER.md)

为保持旧链接，水工程仍放在 `deliverables_1_9_v19/`。工程、插件和使用说明已更新到 1.12.0，目录里的视频和 `evidence/` 属于早期 v19 验收存档。原手部系列和下方的 Blocks 2.9 也保留供对照。

## TouchLab Blocks 2.9 ｜ 分段结构手

Blender 4.5 分段结构手与实时接触演示。移动手腕，观察手指自动适配硬物、按压软体和划过水面。

[下载可编辑工程](TouchLab_Blocks.blend) · [60 秒演示](TouchLab_Blocks_Blender.mp4) · [脚本源码](touchlab_blocks.py)

![连续蒙皮与独立关节对比](comparison.jpg)

## 快速开始

掌块和每个指节均独立绑定，拇指通过根部球关节旋转，不使用连接虎口的连续皮肤。接触面仍保留局部贴合。

用新的 Blender 4.5 窗口打开 TouchLab_Blocks.blend。在 Scripting 中选 touchlab_blocks.py，鼠标放在文本编辑区，按 Alt+P 运行一次。回到 Layout，按 N → TouchLab。小键盘 0 进出相机。可切换灰模、指骨和 IK。

1–120 杯子，121–240 苹果，241–360 香蕉，361–480 软圆柱，481–600 软球，601–720 水盘。每件物体用一个固定机位，水面两种手势共用机位。正式片前后各 30 秒，对应同一套动作。

前三段固定物体与手势，只改腕高。可在第 55、175、295 帧暂停，选 TL.Skin，按 G Z 测试。

软球段：掌心落下、沿球面往返、抬手。第 491–591 帧只改变手腕的位置和倾角，掌压和指腹响应由实时接触计算。可在第 503 帧暂停，按 G Z 小幅提起再落下，观察侧栏掌心贴合状态与球面回弹。已有输入曲线会在换帧时重读，修改动作请给输入插帧并另存。回弹和波纹请正向顺播。

本版针对场景中既定物体与摆放。侧握针对主体外形，不含杯把、内壁、果梗和叶片。掌心向下用于软球和水盘。弹性和水面阻力为交互近似。

## 手、水与软球联动

[联动使用说明](interaction/使用说明.md) · [三段工程](interaction/TouchLab-Trio.blend) · [入水半速对照](interaction/TouchLab-Entry.mp4) · [清水求解与复测](WATER.md)

Tissue 1.3 安装包内含 Fixed 2.5、Flow 1.12 和来自 jelly-simulator 4.2.1 的边长与体积约束。[三档对照](interaction/Tissue-Jelly.mp4) · [干手触压工程](interaction/Tissue-Press.blend)。只需启用一套插件，避免和单独安装的副本重复注册。
