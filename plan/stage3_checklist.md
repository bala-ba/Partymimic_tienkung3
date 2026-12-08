# Stage 3 · 单关节控制检查

- [x] 29 个关节均完成正向和负向测试
- [x] Action index 与 joint name 一一对应
- [x] Action offset 与 home pose 一致
- [x] Action scale 与理论计算一致
- [x] 初始 PD 力矩与理论计算一致
- [x] Kp、Kd 正确生效
- [x] Actuator gear 与关节力矩转换正确
- [x] 关节限位正确
- [x] 力矩饱和限制正确
- [x] 无非预期的持续高频振荡或数值发散
- [x] 记录全部关节的位置、速度和力矩
- [x] 测试结束后恢复正式训练配置

原始 PD 下，悬空和地面各 58 次正负向动作测试均通过，另完成 58 次双向饱和探针。双膝从 home 起允许的负向 action 下界为 −0.30543275。[实测报告与 29 路完整映射](stage3_report.md)
