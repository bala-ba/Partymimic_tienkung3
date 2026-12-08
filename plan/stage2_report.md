# 天工三代 Stage 2 零动作站姿实测

**正式训练默认 PD 在平地向前跌倒。只调整双侧踝和膝的俯仰位置 PD 后，同一个 home 目标可以连续自由站立 10 s。** 第二组增益由自查脚本的 `--standing-pd` 开启。正常启动训练仍使用阶段 1 的 Retarget_X 增益。该对照验证了平地静态站姿，未评估动作跟踪训练或实机表现。

## 工况与控制

使用 PartyMimic 的 `TrackingSim(make_sim(robot), ...)`、mjlab 平面和 MuJoCo Warp CUDA 后端。天工三代质量 65.817756 kg，重力取 9.81 m/s²，整机重量 645.67 N。训练场景使用 SDK 足底圆柱、自由骨盆、29 个内置位置伺服、5 ms 物理步长及 50 Hz 控制频率。禁用域随机化、噪声、推力与自动重置，全程核对外加广义力和外加刚体力为零。

每个阶段独立初始化。阶段 2.1 关闭重力，在 home 高度基础上抬高 0.30 m，运行 1 s。阶段 2.2 和 2.3 启用正常重力，分别从地面 home 运行 1 s、10 s。初始关节速度为零。固定 home 参考序列供环境计算奖励和终止标志。每次调用正常策略入口 `TrackingSim.step(zeros(1, 29))`，训练代码计算目标、下发到执行器并完成四个物理步。长测记录了全部 500 次动作，即使环境判失败也继续步进。核对了模拟时钟、步数以及每个物理步的实际 ctrl。

| 双侧关节 | 默认 Kp / Kd | 站姿 Kp / Kd | 力矩上限 |
|---|---:|---:|---:|
| 踝俯仰 | 55 / 3.75 | 660 / 12.9904 | ±55 N·m |
| 膝俯仰 | 350 / 15 | 1,050 / 25.9808 | ±400 N·m |

Kp 单位为 N·m/rad，Kd 为 N·m·s/rad。站姿对照沿用同一模型、home 姿态、力矩上限及其余 25 个关节的增益。上述增益由仿真站姿对照选取。执行器实测力矩逐步对照 `clip(Kp × (target − q) − Kd × q̇, −limit, +limit)`，两组长测中最大绝对差均低于 0.00001 N·m。各关节的实际广义驱动力也与执行器输出一致。

## 三项实测

| 工况 | 正式训练默认 PD | 站姿 PD 对照 |
|---|---|---|
| 2.1 无重力悬空，1 s | 通过。骨盆高度 1.30037 m，无接触，最大关节误差小于 2×10⁻¹² rad，峰值力矩小于 10⁻⁶ N·m | 通过，同等数值精度 |
| 2.2 有重力平地，1 s | 双脚正常承重。0.05–0.25 s 左右脚平均 322.68 / 323.06 N。1 s 时骨盆高 0.98294 m，已前倾 10.76° | 左右脚同期平均 322.70 / 323.09 N。1 s 时骨盆高 0.99875 m，倾角 3.74° |
| 2.3 连续自由站立，10 s | 失败。1.50 s 触发训练失败判据，1.785 s 躯干和手部开始承重，10 s 时骨盆高 0.10661 m、倾角 89.01° | 通过。最低骨盆高度 0.99863 m，10 s 时 0.99960 m。最大倾角 3.94°，末态 2.29°，全程由双脚承重 |

清单未指定数值容差。本次短测以早期双脚均承重、合力相对体重误差 ≤5%、最大足底穿深 <1 mm、承重点切向速度 <0.01 m/s 验收。10 s 站立以骨盆相对初始高度偏差 ≤5 cm、倾角 ≤5°、其他部位垂直地面反力 ≤1 N 且训练终止标志全程为假验收。倾角为骨盆竖轴与世界竖直方向的夹角。训练自带的失败判据独立计算，默认高度容差 0.25 m。

## 跌倒过程与足底检查

- 默认 PD 的长测中，0.10 s 时质心投影在承力足底区域内，距边界 94.3 mm。0.75 s 时仍在边界内 79.8 mm。1.00 s 时已越界 4.2 mm，骨盆前移 167 mm。1.00 s 左右踝俯仰各输出约 11.1 N·m，低于 55 N·m 限幅。此时前倾已形成，力矩饱和发生在之后的撞地阶段。
- 首秒内默认 PD 的足底最大穿深约 0.24 mm。跌倒冲击使全程峰值达到 3.93 mm，承重点峰值滑速约 0.994 m/s。9–10 s 双足合计仅承担约 124.77 N，其他部位承担约 520.91 N。所有自碰撞接触计数均为零。
- 站姿 PD 的 10 s 长测中，从 5 ms 开始每个采样点都有足底承重，质心投影距支撑边界至少 **93.5 mm**。双踝水平位移最大 0.034 mm，受力点最大切向滑速 0.00078 m/s，最大足底穿深 0.241 mm。9–10 s 左右脚平均反力为 322.62 / 323.05 N。最大关节偏差 0.03496 rad，峰值力矩达到限幅的 42.0%，末秒最大关节角变化量 0.000163 rad。
- 所有力直接读取自 Warp 求解器。在世界系中统一取地面对机器人的反力，按左右足底及其他几何体分别累加。支撑区域取垂直反力大于 1 N 的足底接触点在地面的凸包，保留退化的线或点。正裕量表示质心投影在区域内，悬空时裕量无定义。滑速取承重材料点相对静止地面的水平速度。视频由记录的 qpos 回放，曲线和日志来自实际物理步。

## 记录与复现

| 产物 | 正式训练默认 PD | 站姿 PD 对照 |
|---|---|---|
| 三阶段仿真录像 | [默认 PD 视频](../results/tienkung3_stage2/stand.mp4) | [站姿 PD 视频](../results/tienkung3_stage2/standing_pd/stand.mp4) |
| 骨盆位置、姿态及线角速度 | [骨盆曲线](../results/tienkung3_stage2/pelvis.png) | [骨盆曲线](../results/tienkung3_stage2/standing_pd/pelvis.png) |
| 29 关节位置、目标、速度和实际力矩 | [关节曲线 PDF](../results/tienkung3_stage2/joints.pdf) | [关节曲线 PDF](../results/tienkung3_stage2/standing_pd/joints.pdf) |
| 地面反力、足底穿深、滑移及质心裕量 | [接触曲线](../results/tienkung3_stage2/contacts.png) | [接触曲线](../results/tienkung3_stage2/standing_pd/contacts.png) |
| 质心投影与支撑区域快照 | [默认支撑区域](../results/tienkung3_stage2/support.png) | [站姿支撑区域](../results/tienkung3_stage2/standing_pd/support.png) |
| 200 Hz 原始数据 | [悬空](../results/tienkung3_stage2/air.npz) · [短测](../results/tienkung3_stage2/short.npz) · [长测](../results/tienkung3_stage2/long.npz) | [悬空](../results/tienkung3_stage2/standing_pd/air.npz) · [短测](../results/tienkung3_stage2/standing_pd/short.npz) · [长测](../results/tienkung3_stage2/standing_pd/long.npz) |

从 PartyMimic 根目录运行。默认 PD 的命令会保存全部三阶段数据，并以状态码 1 报告 10 s 站立失败。站姿对照通过时返回 0。视频回放使用本机 OSMesa 和 ffmpeg。

```bash
.venv/bin/python tools/check_tienkung3_stand.py --device cuda:0
.venv/bin/python tools/check_tienkung3_stand.py --device cuda:0 --standing-pd
.venv/bin/python tools/plot_tienkung3_stand.py results/tienkung3_stage2
.venv/bin/python tools/plot_tienkung3_stand.py results/tienkung3_stage2/standing_pd
```
