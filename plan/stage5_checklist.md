# Stage 5 · 物理仿真学习验收

## 训练框架适配

- [x] 消除当前训练路径中的机器人名称硬编码
- [x] Observation 维度和坐标系正确
- [x] Reward 各分项计算正确
- [x] 足部接触阈值完成适配
- [x] Reference State Initialization 正确
- [x] Termination 正确

## World Model 与 Policy

- [x] Replay Buffer 状态转移正确
- [x] World Model loss 能够下降
- [x] 多步预测误差合理
- [x] BPTT 梯度能够正常传播
- [x] Policy、World Model、Critic 正常更新
- [x] 无持续 NaN 或数值发散

## 实际训练

- [x] 完成训练启动测试
- [x] 成功跟踪至少一条简单动作
- [x] 实际仿真跟踪误差下降
- [x] 完成多条动作的小规模训练
- [x] Checkpoint 能够保存和重新加载
- [x] 训练后的 Policy 能够独立运行并预测 Action

逐项方法、误差、失败动作和复现命令见 [Stage 5 实测报告](stage5_report.md)。
