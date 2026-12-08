# 天工三代 Stage 6 随机化参数表

此表对应当前天工三代的 extended 配置，动作库沿用 Stage 5 的 64 条动作。物理步长 5 ms，每个策略步含 4 个物理子步。区间为均匀分布的上下界，± 表示以零为中心的均匀扰动。“建环境”表示对每个并行世界独立抽取一次，贯穿该世界随后的多个回合。当前配置对 pelvis 施加质心偏移，全身刚体采用标称质量与主惯量，腕部单独叠加载荷。[当前天工配置](../src/partymimic/tienkung3/tienkung3_constants.py)

## 动力学与控制

| 项目 | Stage 6 变化强度 | 采样时机与方式 | 作用对象 / ξ 位置（从 0 起，右端不含） | 调整入口 |
|---|---|---|---|---|
| 地面滑动摩擦系数 | 0.30～1.20 | 建环境，每世界一个标量 | 机器人几何体共享。地面系数取范围下界，足底碰撞优先级使实际接触采用机器人值。显式自碰撞对沿用 MJCF 的 pair 值。ξ[0:1] | friction_range，friction_geoms |
| 关节零偏 | ±0.01 rad（±0.57°） | 每次 Reset，29 个关节独立 | 观测的关节位置减去零偏，位置 PD 目标加上同一零偏。ξ[1:30] | joint_offset，按关节名正则指定半宽 |
| 躯干质心偏移 | x ±25 mm，y、z 各 ±50 mm | 建环境，三个局部坐标轴独立相加 | pelvis 的局部 body_ipos。ξ[30:33] | EXTENDED_DR.com_body、RobotSpec.com_range |
| 全身刚体质量与转动惯量 | 当前关闭，恢复范围为 (0.8, 1.2) | 当前使用标称值。启用时在 Startup 按世界、按刚体独立采样，跨 Reset 保留 | 启用时覆盖 39 个正质量刚体，质量与三个质心主惯量同倍率缩放，叠加腕部负载后完整重算物理常量 | EXTENDED_DR.startup_body_mass_range，当前为 None |
| 左右腕部负载 | 两腕同时空载的概率 25%。其余世界每腕独立 0～2 kg | 建环境，一次空载抽签，再分别抽取左、右质量 | wrist_roll_l_link、wrist_roll_r_link 的标称质量上分别叠加位于腕部质心的点质量。ξ[33:35]，顺序为左、右 | --wrist_payload、--payload_p0 |
| 足底接触 Solref 时间常数 | 0.010～0.020 s | 每次 Reset，每世界抽一次，左右脚共用 | 14 个 SDK 足底圆柱。MJCF 写入的标称值为 0.005 s，当前步长下求解器的正时间常数下限为 0.010 s。显式自碰撞对保留其设置。ξ[35] | solref_geoms、solref_timeconst |
| 足底接触 Solref 阻尼比 | 0.80～1.20 | 每次 Reset，与时间常数独立，14 个圆柱共享 | 接触求解参数。ξ[36] | solref_dampratio |
| 转子等效惯量 armature | 每关节标称值 × 0.80～1.20 | 每次 Reset，29 个关节独立，从编译后的原值计算 | 仅驱动关节的 dof_armature。ξ[37:66] 存倍率 | armature_range |
| 关节被动阻尼 | 每关节标称值 × 0.80～1.20 | 每次 Reset，逐关节独立，与 armature 独立 | 仅驱动关节的 dof_damping。ξ[66:95] 存倍率。位置伺服的原始 Kp、Kd 保持标称 | damping_range |
| 动作控制延迟 | 1、2、3、4 个子步等概率，即 5、10、15、20 ms | 每个策略步、每个世界独立抽取。该世界的 29 个关节共享一个延迟 | 本拍先保持上一目标，延迟结束后执行当前目标。Reset 后第一拍立即执行。世界模型输入上一 action，逐步延迟为隐变量 | --act_lag，单位为物理子步 |

ξ 为提供给世界模型和 Critic 的 95 维物理上下文，策略接口保持 99 维单帧观测与 29 维 action。两个相邻策略步可抽到不同延迟。4 子步延迟时，本策略步的四个子步均执行上一目标。

## 初态、观测与数据增强

| 项目 | Stage 6 变化强度 | 采样时机与方式 | 调整入口 |
|---|---|---|---|
| 初始根位置 | x、y ±0.05 m，z ±0.01 m | 训练 Reset，相对采样参考帧逐轴叠加 | reset_pos |
| 初始根旋转 | 三轴旋转向量分量 ±(0.10, 0.10, 0.20) rad | 训练 Reset，转成旋转矩阵后左乘参考姿态 | reset_rot |
| 初始根线速度 | ±(0.5, 0.5, 0.2) m/s | 训练 Reset，叠加到世界系参考速度 | reset_lin_vel |
| 初始根角速度 | ±(0.52, 0.52, 0.78) rad/s | 训练 Reset，叠加到世界系参考角速度 | reset_ang_vel |
| 初始关节角 / 角速度 | 角度 ±0.10 rad，角速度扰动为 0 | 训练 Reset，逐关节独立。角度随后裁到 MJCF 限位 | reset_joint_pos、reset_joint_vel |
| 关节观测噪声 | 位置 ±0.01 rad，速度 ±0.5 rad/s | 每次训练观测，在零偏修正后的信号上独立加噪 | SensingCfg.noise_joint_pos、noise_joint_vel |
| 根角速度、投影重力、参考姿态观测噪声 | ±0.20 rad/s、±0.05、±0.05 | 每次训练观测，各分量独立均匀噪声。后两项加在相应观察分量上 | noise_ang_vel、noise_gravity、noise_ref_ori |
| Mirror 世界模型数据增强 | 每个 WM 批次的 50% 窗口 | 对同一转移窗口一致变换状态、动作、上一动作及 ξ。每关节的惯量与阻尼倍率只交换左右，带符号的关节零偏还要变号 | --wm_mirror |

扩展配置位于 [tienkung3_constants.py](../src/partymimic/tienkung3/tienkung3_constants.py) 的 EXTENDED_DR，可在那里覆盖继承的随机化字段。采样实现见 [dr.py](../src/partymimic/dr.py)，观测噪声默认值见 [sensing.py](../src/partymimic/sensing.py)，命令行参数集中在 [训练脚本](../scripts/train_tienkung3_stage6.sh)。本次未启用 PD 增益随机化、外部推力、IMU 安装误差、传感器滤波或观测延迟。启动时固定一次的量需重建环境后才会重新采样。质心偏移范围和观测噪声分别取自 RobotSpec 和 SensingCfg。

当前配置使用 7 类物理参数，世界模型和 Critic 的上下文止于 ξ[94]。腕部的 2 维实际载荷仍参与预测。将 `EXTENDED_DR.startup_body_mass_range` 设回 `(0.8, 1.2)` 即可重新采样各刚体密度，并为世界模型和 Critic 追加 39 维质量倍率。[当前物理验证](../results/tienkung3_stage6/dr_pelvis_fixed_mass.json) · [当前镜像验证](../results/tienkung3_stage6/mirror_pelvis_fixed_mass.json)

`--resume` 会读取断点保存的 DR 快照。之前 `pelvis_mass_smoke` 的完整断点会恢复开启质量随机化的 134 维世界模型。原第 4,000 轮检查点使用 95 维上下文，当时的质心偏移目标为 waist_pitch_link。[原 4,000 轮配置](../results/tienkung3_stage6/train/args.json)

## 曾启用全身质量随机化的实验

该次实验将质心偏移施加在 pelvis，每个世界独立采样 39 个刚体的密度倍率，实测范围为 0.800023～1.199986。12 轮训练使用 134 维物理上下文。原第 4,000 轮策略在该实验的 256 次回放中全部完成，平均归一化回报 0.92697。[实验参数](../results/tienkung3_stage6/pelvis_mass_smoke/args.json) · [物理验证](../results/tienkung3_stage6/dr_pelvis_mass.json) · [训练日志](../results/tienkung3_stage6/pelvis_mass_smoke/train_log.csv) · [世界模型回读](../results/tienkung3_stage6/pelvis_mass_smoke/world_model.json) · [策略评估](../results/tienkung3_stage6/pelvis_mass_stage6_4000_dr61.json)
