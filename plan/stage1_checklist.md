## MJCF 模型

- [x] 所有 mesh 正常加载
- [x] 训练模型不包含重复地面
- [x] 保留原始关节轴与关节限位
- [x] 保留原始质量、惯量和质心
- [x] 原始 motor 正确移除

## 碰撞配置

- [x] 视觉 mesh 不参与碰撞
- [x] 左右脚能够与地面碰撞
- [x] 两只脚各 7 个足底圆柱逐一对照 SDK URDF，中央圆柱在 20 mm 宽的支撑块上产生法向力
- [x] 非足部身体能够与地面碰撞
- [x] 所需自碰撞对正确保留
- [x] 无非预期的严重自碰撞（接入层面逐帧对照；参考动作已有穿透，见实测结果）
- [x] 摩擦与接触参数已核对

## RobotSpec 与执行器

- [x] tienkung3 配置包能够动态加载
- [x] 29 个关节名称和索引映射正确
- [x] 根节点、脚部、腕部名称正确
- [x] 跟踪刚体名称有效
- [x] 29 个关节的 PD 参数正确
- [x] 力矩上限与 gear 已核对
- [x] Armature 正确
- [x] Action scale 正确

## 初始状态与静态验证

- [x] Home 站姿正确
- [x] 根四元数格式正确
- [x] 初始速度为零
- [x] 左右足底贴地
- [x] 原始模型与训练模型 FK 一致
- [x] PartyMimic 实际仿真模型成功编译
- [x] 最终模型无 NaN 或 Inf

## 检查依据与配置取值

- 训练资产位于 `assets/tienkung3/`。机器人使用 xGMR 的固定头部模型，共有 39 个视觉 mesh 和 53 个解析碰撞体。左右脚各从 `Xmimic_sdk3/xmujoco/urdf/tiangong2dex_evt_mujoco.urdf` 对应的 `ankle_roll` link 复制 7 个轴线沿脚长方向的圆柱，包括前掌 2 个、中段 2 个、纵向长条 3 个。MJCF 使用相同的踝局部位置与方向，圆柱尺寸为半径和半长。
- xGMR 的 102 个显式接触对包含 39 个地面接触对和 63 个自碰撞对。训练模型中，31 个非足部碰撞体与 14 个 SDK 足底圆柱使用 `contype=2, conaffinity=1`，匹配 mjlab 平面的 `1/1`。原来的 8 个脚部胶囊使用 `0/0`，仅由 xGMR 显式自碰撞对调用。视觉 mesh 使用 `0/0`。63 个显式自碰撞对和 20 个身体排除项均按焊接后的刚体复核。
- 地面接触使用三维摩擦接触，解析碰撞体的 `priority=1` 高于平面。继承滑动摩擦系数 1、`solref=(0.005, 1)` 和 `solimp=(0.99, 0.999, 0.001, 0.5, 2)`。显式自碰撞对逐对继承 xGMR 的接触维度和参数。训练场景使用 PartyMimic 的 5 ms 物理步长。
- PD 增益来自 Retarget_X 的 `configs/robots/tiangong3.yaml`，29 个伺服由 mjlab 构建。齿比为 1，输出限制、armature、被动阻尼和关节摩擦沿用 xGMR MJCF。腰 yaw / roll / pitch 在硬件 `tiangong3.urdf` 的力矩上限分别为 200 / 150 / 150 N·m，本次均采用重定向仿真的 91 N·m。动作缩放取 `0.25 × 力矩上限 / Kp`。质心扰动对象选 `waist_pitch_link`，扰动范围沿用 RP1 配置。
- `home` 的姿态来自 Retarget_X 的 `assets/tiangong3/scene_mjx_torque_tracking_headless.xml`。按 SDK 足底最低点将根高度从 0.99914 m 上调 1.23 mm 至 1.00037 m，根的水平位置为零，四元数为 `(1, 0, 0, 0)`（wxyz）。左右肩 roll 分别为 +0.15 / −0.15 rad，两肘 pitch 均为 −0.2 rad，其余关节角和速度均为零。
- 14 个跟踪刚体中，根为 `pelvis`，躯干为 `waist_pitch_link`。两侧分别跟踪 hip_roll、knee_pitch、ankle_roll、shoulder_roll、elbow_pitch、wrist_roll 对应的 link。11 个固定 link 保留在 MuJoCo 模型中，PartyMimic FK 跳过它们。两个 toe 是无质量的固定参考点。
- 以 0 起始的动作列按左腿 0–5、右腿 6–11、腰 12–14、左臂 15–21、右臂 22–28 排列。对第 `i` 列，MJCF joint ID 为 `i+1`，qpos 和 qvel 地址分别为 `i+7` 和 `i+6`，ctrl 地址为 `i`。自查脚本向实际 `TrackingSim.step` 传入 29 个不同的动作值，逐列核对最终 ctrl。

## 实测结果

- 环境采用仓库锁定的 mjlab 1.6.0、MuJoCo / MuJoCo Warp 3.11.0、Warp 1.16.0 和 Torch 2.9.0。一个 CUDA 环境通过 `TrackingSim` 完成编译、初始化、策略动作下发和物理步进。CPU 与 GPU 分别验证了双脚触地、骨盆触地和交叉小腿的显式自碰撞。
- 机器人本体 `nq=36, nv=35, nu=0`，接入场景后 `nq=36, nv=35, nu=29`。实际场景只有一个平面。质量合计 **65.817756 kg**；逐刚体质量、局部质心、惯量主值和主轴方向与源模型一致。所有有质量刚体的惯量为正且通过三角不等式检查。
- 校正后的 home 左右足底最小离地间隙均为 **0.004857 mm**。下移 2 mm 后，原生 MuJoCo 在平地生成 20 个接触点，全部由 SDK 足底圆柱产生。在每只脚中央各放一个长 90 mm、宽 20 mm 的支撑块，两脚中央圆柱均产生正向法向力。
- 固定 home 关节目标 1 秒后，骨盆高 **0.982932 m**。在 xGMR 参考模型中换入相同的 SDK 圆柱，使用显式地面接触对、相同的 PD 和求解器，逐步对照了 200 个物理步的广义位置。
- 下表的 FK 误差为 14 个跟踪刚体的 PartyMimic FK 与 Stage 2 导出位置之间的最大坐标绝对误差。所有 1,510 帧的刚体朝向、原始与训练模型的 FK、自碰撞几何体配对及穿透深度均已对照。未观察到由接入新增的严重自碰撞，受检物理参数及仿真状态为有限值。

| Stage 2 样本（省略 `_50Hz.npz`） | 帧数 | FK 最大误差（m） | 最大自穿透（mm） |
|---|---:|---:|---:|
| `210531/jump_and_land_heavy_001__A001_M` | 609 | 3.58e-7 | 0 |
| `220714/turn_start_jog_0090_002__A028_M` | 166 | 1.43e-6 | 0 |
| `230301/crawl_ff_loop_180_R_002__A233_M` | 409 | 7.15e-7 | 84.17 |
| `230120/turn_crawl_360_003__A133` | 326 | 3.58e-7 | 0 |

爬行样本有 205 帧产生自碰撞。按 0 起始计数，第 137 帧的 `right_tcp_link_collision` 与 `torso_lower_collision` 穿透最深。xGMR 与训练模型在同一姿势上重现此结果，手和躯干的自碰撞对保留。该片段应在训练数据筛选时单独处理。

## 本机复查命令

从 PartyMimic 根目录运行，使用 `uv.lock` 对应的项目环境。

```bash
motion_root=/data/LZP/retarget/Retarget_X/output/bones_seed_tienkung3_stage2/conditioned_ref
.venv/bin/python tools/check_tienkung3.py \
  --xgmr-assets /data/LZP/retarget/xGMR/assets/tienkung3 \
  --retarget-x /data/LZP/retarget/Retarget_X \
  --sdk-urdf /data/LZP/sdk/Xmimic_sdk3/xmujoco/urdf/tiangong2dex_evt_mujoco.urdf \
  --device cuda:0 \
  --motion "$motion_root/210531/jump_and_land_heavy_001__A001_M_50Hz.npz" \
           "$motion_root/220714/turn_start_jog_0090_002__A028_M_50Hz.npz" \
           "$motion_root/230301/crawl_ff_loop_180_R_002__A233_M_50Hz.npz" \
           "$motion_root/230120/turn_crawl_360_003__A133_50Hz.npz"
```
