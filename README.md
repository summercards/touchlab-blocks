# TouchLab

Blender 4.5 实时接触插件与工程仓库，三个互相独立的插件：

| 位置 | 插件 | 版本 | 面板（N 侧栏） | 内容 |
| --- | --- | --- | --- | --- |
| `touchlab_blocks.py` + `TouchLab_Blocks.blend` | TouchLab Blocks ｜ 分段结构手 | 2.9 | `TouchLab` | 原始演示：杯子、苹果、香蕉、软圆柱、软球与水盘，灰模 / 指骨 / IK 显示 |
| `hand/` | TouchLab Fixed ｜ 固定表面贴合（及 1.0–2.4） | 2.4.0 | `TouchLab` | 手部接触插件系列：香蕉抓握、波浪板、软垫与水面。1.0 烘焙版到 2.4 实时版、各版工程与视频、构建脚本 `hand/src/` |
| `touchlab_flow_ball.py` + `deliverables_1_9_v19/` | **TouchLab Flow ｜ 弹性软球**（水插件） | 1.9.19 | `Flow Ball` | 六种彩色液体、弹性软球、分段手实时接触；单球戳压握揉、斜向喷溅、掌心接水，以及碗内搅动 / 翻掌捞水 / 倾碗倒球（满碗 600 mL） |

三者互不 `import`，注册的操作符、对象命名和场景标记都不重叠，可以同时启用；打开哪份工程，只有对应的那个求解在工作（Blocks 的 `tl_blocks_v29`、手插件 `tl_fixed_v24`、水插件 `ballflow_ready`）。不要把不同场景的对象和标记混进同一份工程。详见 [`hand/README.md`](hand/README.md) 和 [`deliverables_1_9_v19/使用说明.md`](deliverables_1_9_v19/使用说明.md)。

## 水插件 · Flow 1.9 v19 快速开始

交付物在 `deliverables_1_9_v19/`：插件 `touchlab_flow_ball.py`、工程 `Bowl.blend`（三个可编辑场景，各自 6 种液体 × 144 帧）、六条单液体视频与一条带 6 章节的总视频 `TouchLab-1.9-v19-Bowl.mp4`、`使用说明.md` 和 `evidence/`。

1. 用新的 Blender 4.5 窗口打开 `deliverables_1_9_v19/Bowl.blend`，在 Scripting 文本中选 `touchlab_flow_ball.py`，按 **Alt + P** 运行一次（或偏好设置里从磁盘安装 `touchlab_flow_ball.py`）。
2. 3D 视图按 **N → Flow Ball**。`碗 · 手动实时实验台` 可拖手腕、调滑条（`force / open / pad_soft / cup`）、直接旋转碗；`新建独立实验场景` 生成六种液体的碗三动作或单球场景。
3. 碗内装量由 `BOWL_PREFILL`（搅动 / 捞水）与 `BOWL_POUR`（倒球）决定，v19 为 600 mL（液面 ≈ 47.4 mm，离内壁碗沿 48 mm 约 0.6 mm，满碗会随手指推挤溢出，溢出计入 `out`）。手与液体在同一求解器内耦合，手指姿态是输出，关键帧只打在手腕、碗与输入滑条上。

## 手插件 · hand/ 快速开始

最新版 **TouchLab Fixed 2.4**（24 fps，1–720 帧 / 30 秒）：新的 Blender 4.5 窗口打开 `hand/TouchLab_Fixed.blend`，Scripting 选 `touchlab_fixed.py` 按 **Alt + P**，回 Layout 按 **N → TouchLab**。段落：1–192 香蕉固定只移 Z；193–336 波浪板固定只移 X；337–480 软垫按滑；481–720 水盘（单指绕圈 / 双指拨水 / 展指横扫）。手是 `TL.Skin`（输入），隐藏的 `TL.Hand.R` 是输出，不要打关键帧。完整面板说明与 1.0–2.4 版本对照见 [`hand/README.md`](hand/README.md)。

---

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
