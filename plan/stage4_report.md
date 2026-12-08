# Stage 4 · 天工三代参考动作读取与运动学回放

已从用户指定的 Retarget_X Stage 1 目录读取 **124 个 session、129,785 段动作、47,610,649 帧**。全部参考文件为 50 Hz。正式 MotionLib 保留每段的完整帧数，CUDA 训练环境通过 FK、速度与动作边界验证。原始动作中存在关节超速、穿地和自穿透，逐片段结果可按文件名、帧号和接触几何体定位。[全库结果 CSV](../results/tienkung3_stage4/library.csv)

## 运动学回放

视频使用训练模型、SDK 足底圆柱和平面，将 MotionLib 的根姿态和 29 个关节角逐帧写入 MuJoCo 做正运动学。共 **1,872 帧，50 FPS，37.44 s**。画面给出源文件、当前帧、片内时间及当帧最大穿深。四段均完整播放，根高度和关节角保留源值。该回放检查参考姿态，未运行策略或 PD 跟踪。[播放四段参考动作](../results/tienkung3_stage4/replay.mp4)

| 视频起点 | 动作 | 帧数 | 最大穿地 | 最大自穿透 |
|---:|---|---:|---:|---:|
| 0.00 s | 倒走 · 220720/walk_backward_loop_001__A029 | 688 | 44.54 mm | 0 |
| 13.76 s | 转身起跑 · 220714/turn_start_jog_0090_002__A028_M | 166 | 29.26 mm | 0 |
| 17.08 s | 起跳落地 · 210531/jump_and_land_heavy_001__A001_M | 609 | 35.17 mm | 0 |
| 29.26 s | 转向爬行 · 230301/crawl_ff_loop_180_R_002__A233_M | 409 | 32.17 mm | 84.22 mm |

## 读取、关节顺序与坐标系

正式训练和评估的默认目录为 `/data/LZP/retarget/Retarget_X/output/bones_seed_tienkung3_stage1/motions`。天工 loader 递归查找 NPZ，按文件的 `fps` 读取导出的时间基准。源捕捉的 `source_fps` 仅作元数据。`qpos` 的 36 列依次为世界系骨盆 xyz（m）、骨盆 wxyz 四元数、29 个铰链角（rad）。世界 Z 轴向上。loader 将四元数单位化，并使片内相邻四元数保持同半球。全库原始根四元数相邻帧符号翻转计数为零。[天工动作加载器](../src/partymimic/tienkung3/tienkung3_constants.py)

Stage 1 按 `joint_names` 映射，要求 29 个名称各出现一次。目标顺序与 Retarget_X 的 YAML 及固定头 MJCF 一致，依次为左腿 6、右腿 6、腰 3、左臂 7、右臂 7。Stage 2 的 `conditioned_ref` 未保存关节名，沿用其导出 MJCF 的关节顺序。另用关节列逆序、交替使用 q 和 −q、带已知平移和旋转速度的测试片段，验证列重排和四元数处理。对零四元数、非有限值、重复关节名、无效 FPS 及单帧输入均验证了拒绝行为。

## FK 与速度

从每个 session 按文件名排序选取中间一段，加上四段回放，得到 **128 段 Stage 1、56,596 帧**。另读取四段对应的真实 **Stage 2、1,872 帧**。逐帧比较 PartyMimic 在 CUDA 上的 14 个跟踪刚体与独立 MuJoCo 模型的世界位姿，并用各刚体原点的 MuJoCo Jacobian 核对其线速度和角速度。Stage 2 另与文件内按 link 名称选择的导出位姿对照。[采样文件、跟踪顺序与误差](../results/tienkung3_stage4/kinematics.json)

| 最大坐标分量绝对误差 | Stage 1 | Stage 2 |
|---|---:|---:|
| 跟踪刚体世界位置 vs MuJoCo | 2.63×10⁻⁶ m 以内 | 2.30×10⁻⁶ m 以内 |
| 跟踪刚体旋转矩阵 vs MuJoCo | 5.40×10⁻⁷ 以内 | 4.21×10⁻⁷ 以内 |
| 刚体原点线速度 vs Jacobian | 1.22×10⁻⁵ m/s 以内 | 2.92×10⁻⁶ m/s 以内 |
| 刚体角速度 vs Jacobian | 6.21×10⁻⁶ rad/s 以内 | 4.03×10⁻⁶ rad/s 以内 |
| 根世界角速度 vs 独立旋转差分 | 1.40×10⁻⁵ rad/s 以内 | 8.07×10⁻⁶ rad/s 以内 |

两个导出的 `qvel` 约定不同。Stage 1 保存中心差分，首尾单边差分，旋转增量用差分起点的根局部轴表示。Stage 2 的 DTMR 文件保存后向差分和世界角速度，首样本复制第一个区间速度。两种格式分别按其约定复算。PartyMimic 始终从当前片段的参考姿态计算关节速度、根世界线速度及根世界角速度。Stage 2 四段动作的 14 个跟踪点与文件自带 FK 的最大位置分量差为 1.91×10⁻⁶ m 以内。

## 时间同步与边界

- 修正了原有同频重采样的浮点向下取整问题。按全库实际片长复算，原公式会使 **13,645 段**少一个末帧。50 Hz 输入现在直接保留原帧，30 Hz 和 60 Hz 测试片段按 20 ms 间隔重采样后，逐帧核对了平移、转动和关节角。完整库通过正式的 `MotionLib.from_dir` 在 CPU 构建，逐片段核对长度、首末帧、首尾速度和末帧前瞻，并检查所有根和关节参考状态为有限值。[全库构建与边界检查](../results/tienkung3_stage4/full_library.json)
- CUDA 上的一个 policy step 对应 4 个 5 ms 物理步。4 段实际动作共完成 12 次显式 reset，涵盖首帧、中间帧和倒数第二帧，各次根姿态、关节角和速度均与选中的参考帧相符。到达片尾时返回 done，评估环境继续步进时参考索引停在该片末帧。正式训练的自动 reset 在 4 次末帧试验中均回到有效片段内，可继续下一步。片尾前瞻也保持在同一片段内。

## 全库动作质量

按训练模型的关节角限位和 Retarget_X 天工 URDF 的单关节速度限值检查全库。角度容差 10⁻⁵ rad，速度使用各自限值的 1.0001 倍作为判定阈值。接触统计对每一帧运行 MuJoCo 运动学及碰撞查询，地面使用训练场景的平面，机器人保留原碰撞掩码、显式自碰撞对和排除项。批量扫描仅省去无接触掩码、无显式配对的视觉 mesh。四段回放同时用完整视觉模型和源 qpos 复核 1 mm、10 mm 计数及峰值。[扫描汇总](../results/tienkung3_stage4/library.json)

| 条件 | 涉及动作数 | 涉及帧或区间数 |
|---|---:|---:|
| 关节角超限 | 0 | 0 |
| 中心差分关节速度超限 | 41,821 | 1,413,879 帧 |
| 相邻帧区间关节速度超限 | 44,284 | 1,525,581 个区间 |
| 穿地 >1 mm | 127,310 | 36,234,821 帧 |
| 穿地 >10 mm | 97,312 | 13,290,921 帧 |
| 自穿透 >1 mm | 29,995 | 3,029,074 帧 |
| 自穿透 >10 mm | 24,706 | 2,419,623 帧 |

速度峰值为上限的 **1.1083 倍**。例如 `210531/jump_and_land_heavy_001__A001.npz` 第 264 帧右肩俯仰约 8.00 rad/s，对应限值 7.2183 rad/s。以下帧号从 0 开始。

- 最大穿地 **579.0 mm** 出现在 `230120/turn_crawl_360_004__A131.npz` 第 226 帧，涉及左脚中央圆柱。将原始 qpos 直接放入 Retarget_X 原碰撞模型，同帧左脚胶囊穿地 **585.3 mm**。
- 最大自穿透 **154.6 mm** 出现在 `230112/freezing_cold_003__A117_M.npz` 第 43 帧，涉及右手与下躯干。直接用源姿态和 Retarget_X 原模型复现相同部件与深度。

这些统计衡量固定参考姿态下的几何重叠。原始姿态可以直接复现上述峰值，穿深的具体数值也受采用的足底碰撞几何影响。加载与回放过程保留了这些参考姿态。

## 本机复查

从 PartyMimic 根目录运行。第一条命令使用本地 C 编译器和项目锁定版本的 MuJoCo 生成临时批量碰撞扫描函数。第二条命令使用完整动作库，第三条在 CUDA 训练环境检查 FK、速度和 reset，第四条重新导出视频。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/audit_tienkung3_motions.py --workers 24
OMP_NUM_THREADS=2 .venv/bin/python tools/check_tienkung3_motion.py --full-library
OMP_NUM_THREADS=2 .venv/bin/python tools/check_tienkung3_motion.py --device cuda:0
MUJOCO_GL=egl .venv/bin/python tools/replay_tienkung3_motions.py
```
