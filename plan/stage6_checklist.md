# Stage 6 天工三代自查

2026-12-03，使用 Stage 5 的同一套 64 条动作。[训练与评估报告](stage6_report.md) · [DR 参数表与调整入口](stage6_dr.md)

下面的 24 项记录对应此前的 4,000 轮训练。当前配置使用 pelvis 质心偏移、标称刚体质量和 95 维世界模型物理上下文。[当前物理检查](../results/tienkung3_stage6/dr_pelvis_fixed_mass.json) · [当前镜像检查](../results/tienkung3_stage6/mirror_pelvis_fixed_mass.json)

## Mirror

- [x] 29 个关节的镜像配对和符号正确。用 MuJoCo 世界系关节轴独立验证 13 对左右关节和 3 个腰关节。
- [x] 状态、关节、物理上下文双重镜像恢复输入。
- [x] FK 几何镜像测试通过。64 组限位内姿态、14 个跟踪刚体，最大位置误差 1.303 mm，最大旋转误差 0.154°。
- [x] 动力学镜像测试通过。悬空和接地各 16 对镜像轨迹，100 ms 内骨盆最大偏差分别为 0.0071 mm 和 0.073 mm。
- [x] Action 和 Previous Action 使用相同置换及符号，映射到实际位置目标后仍满足镜像关系。
- [x] 全部 7 类 ξ 字段支持镜像，包括非对称负载、零偏和逐关节正倍率。[镜像映射和误差](../results/tienkung3_stage6/mirror.json)

## Domain Randomization

- [x] 摩擦随机化改变实际接触与滑移。两组足底 Solref 条件下，调高摩擦均减小了踝部相对地面的水平位移。
- [x] CoM 偏移只施加到 waist_pitch_link，已对其余刚体回读比对。
- [x] 关节零偏在无噪观测中按关节相减，在实际 PD 目标中按关节相加。
- [x] Solref 写入左右脚 14 个碰撞体，并在真实足底接触缓冲中回读两个分量。
- [x] Armature 与被动阻尼按各关节的编译标称值独立缩放，逐回合重采样。
- [x] 256 个并行世界中 95 维 ξ 与实际物理参数和控制目标一致。定点 Reset 和掩码 Reset 均检查了受选及未受选世界。
- [x] 将区间缩为定值后，归一化仍有限，最小分母为 1e-6。[物理参数回读和滑移对照](../results/tienkung3_stage6/dr_physics.json)

## 负载与延迟

- [x] 左右腕部负载映射正确。实测增量与各腕 body_mass 一致，骨盆子树质量增量等于左右之和。
- [x] 非对称腕部负载镜像正确，左右质量交换。
- [x] Action Lag 执行时序正确。逐个读取送入仿真的 4 个子步目标，覆盖 0～4 子步延迟及从零到非零的切换。
- [x] Reset 清除上一动作并重置物理目标，首拍使用新目标，其他世界继续执行各自的目标。
- [x] World Model 接收与转移记录相同的 Previous Action。单步关节预测对上一动作的梯度有限且非零。[时序实测](../results/tienkung3_stage6/dr_physics.json) · [世界模型对照](../results/tienkung3_stage6/world_model.json)

## 联合训练

- [x] 在正式训练采集图中同时启用 Mirror、扩展 DR、腕部负载和控制延迟，完成 4,000 轮。
- [x] World Model 的 160 ms 开环预测误差为 5.76 mm / 0.65°，同窗口恒速基线为 28.74 mm / 2.53°。
- [x] Policy 训练稳定。160 条日志的数值均有限，策略非有限更新计数为 0。第 500 轮有回报回落。
- [x] 名义环境归一化回报 0.9422 → 0.9440，均完成 64/64。
- [x] 随机化环境平均回报 0.9204 → 0.9287，两组种子均提高，均完成 512/512。52 条动作提高，12 条下降，爬行动作退化见报告。
- [x] 正常保存和加载 checkpoint。第 2,000 轮完整断点已用于续训。第 4,000 轮策略已加载回放，世界模型已加载预测，完整断点已回读核对。[评估汇总](../results/tienkung3_stage6/comparison.json) · [最终完整断点](../results/tienkung3_stage6/train_continued/last.pt)
