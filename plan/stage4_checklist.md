# Stage 4 · 参考动作读取与回放

## Motion Loader

- [x] 正确读取 Stage 2 NPZ
- [x] 正确提取 36 维 qpos
- [x] 正确读取 FPS
- [x] 动作文件搜索路径正确
- [x] 参考关节顺序映射正确

## 运动学验证

- [x] PartyMimic FK 与 MuJoCo FK 一致
- [x] 跟踪刚体名称及顺序正确
- [x] Root 坐标系正确
- [x] 四元数格式和连续性正确

## 速度与时间同步

- [x] Joint velocity 计算正确
- [x] Root linear/angular velocity 正确
- [x] 不同动作之间不存在错误差分
- [x] 参考帧与 policy step 时间对齐
- [x] Motion reset 和结束边界正确

## 动作回放与数据质量

- [x] 完成多种动作的运动学回放
- [x] 检查关节角度超限
- [x] 检查关节速度超限
- [x] 检查穿地和自碰撞
- [x] 区分数据质量问题与读取错误
- [x] 无 NaN 或 Inf

全库的角度、速度和碰撞检查已完成，超速和穿透计数见报告。
[实测报告](stage4_report.md) · [50 FPS 运动学回放](../results/tienkung3_stage4/replay.mp4)
