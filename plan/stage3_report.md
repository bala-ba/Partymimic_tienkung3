# Stage 3 · 天工三代单关节控制实测

**29 个关节全部通过双向映射、初始 PD 力矩和动态响应检查。** 自由悬空与平地接触各做 58 次单关节动作测试，另外逐关节验证了正、负两个力矩饱和边界。每次只改变指定关节的目标角，所有未选关节的实际 ctrl 相对其 home 的最大变化为 **0 rad**。[正负向映射图与左膝响应](../results/tienkung3_stage3/mapping.png)

## 环境与输入

使用正式训练的 `TrackingSim.step(action)`、mjlab 位置执行器、MuJoCo Warp CUDA 后端和天工三代原 PD。控制频率 50 Hz，物理步长 5 ms，根节点自由，测试期间关闭随机化、推力和自动重置。Retarget_X 的 `configs/robots/tiangong3.yaml` 提供独立的关节顺序、Kp 和 Kd 基准，固定头场景提供 home 关节角、关节范围、原 motor 限幅和 gear。逐项核对了 RobotSpec、mjlab、编译后的 MJCF 和实际送入求解器的 ctrl。

| 工况 | 次数 | 初始状态与用途 |
|---|---:|---|
| 无重力悬空 | 29 × 2 | 每次重置至 home，抬高 0.30 m，初速度为零。单通道阶跃保持 2 s，以 200 Hz 记录 29 个关节。全部 58 次均无接触，用于检查运动方向、跟踪和收敛 |
| 正常重力平地 | 29 × 2 | 每次重置至地面 home，初速度为零，单通道阶跃保持 0.10 s。全部 58 次均发生接触，用于复核负载下的目标路由和力矩 |
| 执行器双向饱和 | 29 × 2 | 每次独立重置，目标和位置均为 home。仅给被测关节设置瞬时速度，由阻尼项请求同方向限幅的 115%。调用同一求解器的 forward 读取限幅后的力矩，仿真时间保持零 |

两组动作测试都使用 `target = home + scale × action`。每个方向的阶跃取三者中较小的角度，即 0.5 个 action 对应的角度、0.08 rad、该方向剩余行程的一半。编译限位均与源模型一致。所有测试目标距最近硬限位至少 0.04363 rad，实测关节位置也全部在范围内。

**双膝的负向 action 需要特别留意。** 两膝 home 均为 0，scale 为 0.285714 rad/action，负向硬限位为 −0.0872665 rad。正式训练的目标计算直接应用偏移，因此从 home 起的负向 action 边界为 **−0.30543275**。例如输入 −1 会生成 −0.285714 rad 的目标。该例是按控制公式推算，本次负向测试实际采用 −0.152716。完整 CSV 列出了各通道将目标保持在硬限位内的 action 区间。[逐关节映射与 action 区间](../results/tienkung3_stage3/mapping.csv)

## 实测结果

| 检查 | 结果 |
|---|---|
| Action offset 和 scale | 29 个通道的 offset 均与 home 一致，scale 均等于 0.25 × 力矩上限 / Kp，范围 0.056875–0.5 rad/action。两种工况下，实际 ctrl 与理论目标之间的最大绝对误差低于 9×10⁻⁹ rad |
| 初始力矩和 Kp | 从静止开始的第一物理步，指定关节实测力矩与 Kp × 目标增量的最大绝对差低于 2×10⁻⁶ N·m |
| 运动中的 Kd 和实际关节力矩 | 对每个方向用未饱和样本的速度及阻尼力矩拟合 Kd，与参考值最大差低于 6×10⁻⁶ N·m·s/rad。全部物理步的实测力矩与含限幅 PD 公式之差低于 6×10⁻⁶ N·m |
| Gear 与饱和 | 29 路均为单位 gear。执行器输出与对应关节广义力矩的最大差为 0 N·m。58 次静态探针分别达到对应的正、负上限（绝对值 40–400 N·m）。常规阶跃峰值只占限幅的 12.5% |
| 动态响应 | 58 次悬空试验的首步运动方向全部正确。2 s 末最大选中关节误差 0.00245 rad，出现在左腕俯仰正向。末 0.5 s 内，跨全部关节的最大速度为 0.00220 rad/s，最大角度峰峰值为 0.00092 rad。所有状态和力矩均为有限值 |
| 动力学耦合 | 悬空测试中，未选关节最大运动 0.01194 rad，最大补偿力矩 5.30 N·m。平地短测中相应峰值为 0.03693 rad 和 10.73 N·m。两组未选通道的目标角均逐物理步保持 home |

动态验收对每次悬空试验检查指定关节的首步方向、末态位置误差（容差取 0.006 rad 与阶跃幅值 12% 的较大值），以及全部关节在末 0.5 s 的速度和角度峰峰值（分别小于 0.05 rad/s 和 0.002 rad）。平地 0.10 s 仅作带载控制链路复核。

左膝正向示例中，`action[3] = +0.28`，实测 `ctrl[3] = +0.080000006 rad`，首步力矩为 **+28.000002 N·m**。右膝 `ctrl[9]` 全程为零，右膝实际角度受耦合的最大偏移约为 0.000788 rad。反向命令左膝时，其目标为 −0.0436333 rad，首步力矩为 −15.2716 N·m。右膝通过独立的索引 9 正、负向测试。

## 29 个通道

索引从 0 起。动作列与 ctrl ID 相同，MuJoCo joint ID 为动作列加 1，qpos 地址为动作列加 7，qvel 地址为动作列加 6。下表列出每个动作的实测传动目标及原 PD 参数，完整地址、上下限及饱和值见 CSV。

| Action / ctrl | 关节名 | joint ID | Home (rad) | Scale (rad/action) | Kp / Kd | 力矩上限 (N·m) |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `hip_pitch_l_joint` | 1 | 0 | 0.195833 | 300 / 15 | ±235 |
| 1 | `hip_roll_l_joint` | 2 | 0 | 0.195833 | 300 / 15 | ±235 |
| 2 | `hip_yaw_l_joint` | 3 | 0 | 0.25 | 150 / 7.5 | ±150 |
| 3 | `knee_pitch_l_joint` | 4 | 0 | 0.285714 | 350 / 15 | ±400 |
| 4 | `ankle_pitch_l_joint` | 5 | 0 | 0.25 | 55 / 3.75 | ±55 |
| 5 | `ankle_roll_l_joint` | 6 | 0 | 0.361842 | 38 / 2.1 | ±55 |
| 6 | `hip_pitch_r_joint` | 7 | 0 | 0.195833 | 300 / 15 | ±235 |
| 7 | `hip_roll_r_joint` | 8 | 0 | 0.195833 | 300 / 15 | ±235 |
| 8 | `hip_yaw_r_joint` | 9 | 0 | 0.25 | 150 / 7.5 | ±150 |
| 9 | `knee_pitch_r_joint` | 10 | 0 | 0.285714 | 350 / 15 | ±400 |
| 10 | `ankle_pitch_r_joint` | 11 | 0 | 0.25 | 55 / 3.75 | ±55 |
| 11 | `ankle_roll_r_joint` | 12 | 0 | 0.361842 | 38 / 2.1 | ±55 |
| 12 | `waist_yaw_joint` | 13 | 0 | 0.056875 | 400 / 7.5 | ±91 |
| 13 | `waist_roll_joint` | 14 | 0 | 0.056875 | 400 / 15 | ±91 |
| 14 | `waist_pitch_joint` | 15 | 0 | 0.056875 | 400 / 15 | ±91 |
| 15 | `shoulder_pitch_l_joint` | 16 | 0 | 0.15 | 150 / 7.4 | ±90 |
| 16 | `shoulder_roll_l_joint` | 17 | 0.15 | 0.15 | 150 / 7.4 | ±90 |
| 17 | `shoulder_yaw_l_joint` | 18 | 0 | 0.0961538 | 130 / 5.9 | ±50 |
| 18 | `elbow_pitch_l_joint` | 19 | -0.2 | 0.0961538 | 130 / 5.9 | ±50 |
| 19 | `elbow_yaw_l_joint` | 20 | 0 | 0.2 | 50 / 5 | ±40 |
| 20 | `wrist_pitch_l_joint` | 21 | 0 | 0.5 | 20 / 2 | ±40 |
| 21 | `wrist_roll_l_joint` | 22 | 0 | 0.5 | 20 / 2 | ±40 |
| 22 | `shoulder_pitch_r_joint` | 23 | 0 | 0.15 | 150 / 7.4 | ±90 |
| 23 | `shoulder_roll_r_joint` | 24 | -0.15 | 0.15 | 150 / 7.4 | ±90 |
| 24 | `shoulder_yaw_r_joint` | 25 | 0 | 0.0961538 | 130 / 5.9 | ±50 |
| 25 | `elbow_pitch_r_joint` | 26 | -0.2 | 0.0961538 | 130 / 5.9 | ±50 |
| 26 | `elbow_yaw_r_joint` | 27 | 0 | 0.2 | 50 / 5 | ±40 |
| 27 | `wrist_pitch_r_joint` | 28 | 0 | 0.5 | 20 / 2 | ±40 |
| 28 | `wrist_roll_r_joint` | 29 | 0 | 0.5 | 20 / 2 | ±40 |

## 记录与复查

- [116 次动作测试逐项结果](../results/tienkung3_stage3/trials.csv) · [完整通道映射](../results/tienkung3_stage3/mapping.csv)
- [悬空轨迹](../results/tienkung3_stage3/air.npz) · [平地轨迹](../results/tienkung3_stage3/ground.npz) · [双向饱和原始记录](../results/tienkung3_stage3/saturation.npz)
- 两组动态 NPZ 按动作索引排列，每个关节先正向再负向。`action` 保存输入，`entity_target` 与 `ctrl` 保存实体目标及求解器目标，`qpos`、`qvel` 含自由根和全体关节，`motor_torque`、`joint_torque` 保存执行器及关节实际力矩。力矩对应每个物理步开始时的位置和速度，轨迹另外含结束状态。

测试结束时在正常重力环境重置至 home，核对零速度、home 目标及重力。训练环境代码、天工三代配置和训练 MJCF 的文件哈希在测试前后一致。从 PartyMimic 根目录可复查全部工况。[测试脚本](../tools/check_tienkung3_joints.py)

```bash
.venv/bin/python tools/check_tienkung3_joints.py --device cuda:0 --retarget-x /data/LZP/retarget/Retarget_X
```
