# G1 F3 实验室首日部署指南

本包固定任务为：`Rear 4.2 m -> Q1 -> Right 0.7 m -> Q2 -> Rear 3.0 m`，目标箱体位姿为 `(7.2, 0.7, 0)`，任务位置容差 `0.15 m`。

本指南只允许按阶段推进。默认模式是 `MOCK`/Shadow，默认不创建或发布 `LowCmd`。没有现场负责人、急停、防摔保护和明确授权时，不得执行真实运动。

## 0. 解压和校验

```bash
unzip G1_F3_Deployment_V3_FINAL.zip
cd G1_F3_Deployment
sha256sum -c SHA256SUMS.txt
PYTHON_BIN=python3 ./install.sh --check-only
```

如果校验失败，停止，不要修改模型或配置后继续。联网安装使用：

```bash
G1_F3_ALLOW_NETWORK_INSTALL=1 ./install.sh
# 如需要本地 MuJoCo 仿真，再加：
G1_F3_ALLOW_NETWORK_INSTALL=1 G1_F3_INSTALL_SIM=1 ./install.sh
```

实验室已有 wheelhouse 时，不使用网络：先按批准的 wheelhouse 安装
`requirements-deploy.txt`，然后执行：

```bash
G1_F3_SKIP_INSTALL=1 ./install.sh
python3 tools/self_check.py
python3 tools/offline_validation.py
```

预期：`OFFLINE_PACKAGE_PASS=YES`，且所有真实硬件状态为 `NOT_RUN`。

## 1. 离线软件回归

```bash
python3 -m g1_box_push_deploy self-check
python3 -m g1_box_push_deploy offline-validation
python3 -m g1_box_push_deploy shadow --mode full --samples 20
python3 -m g1_box_push_deploy straight-walk-shadow --samples 20
python3 -m g1_box_push_deploy p-control-shadow
python3 -m g1_box_push_deploy f3-supervisor-shadow
python3 -m g1_box_push_deploy shadow --mode full --samples 20 --fault-test
```

这些命令只使用离线样本。`PASS_INTERFACE_ONLY` 只证明软件接口、维度、历史和故障停机路径，不证明真实行走或推箱性能。

## 2. 配置现场 UWB

复制模板并只填写现场实测值：

```bash
cp config/hardware_config.example.yaml config/hardware_config.lab.yaml
cp config/hardware_profile.yaml config/hardware_profile.lab.yaml
```

填写以下项目：串口路径、机器人 Tag ID、两个箱体 Tag ID、两个箱体 Tag 在箱体坐标系的实际位置、`robot_tag_offset_root_m`、UWB 到 `WORLD` 的平移和 yaw、网卡名、DDS domain，以及已经编译的只读 bridge 路径。不要把 `PENDING_*` 留在现场配置中。

箱体两个 Tag 应固定在长轴顶面，记录实际间距和相对箱体几何中心的位置。一个机器人 Tag 不能提供绝对机器人 yaw；机器人 yaw、yaw rate 和 projected gravity 必须来自 G1 LowState IMU。

先只启动 UWB：

```bash
python3 -m g1_box_push_deploy uwb-monitor \
  --config config/hardware_config.lab.yaml --duration 30 --max-samples 300
```

确认输出持续包含三个 Tag 的 ID、箱体中心、箱体 yaw/速度，并记录有效率、重复包和丢包。该监视器输出的 `robot_position_m` 是 Tag 位置，不是 Root；Root 转换只在 UWB+IMU Shadow 链中执行。

## 3. 人工移动箱体

机器人保持静止。依次人工让箱体静止、沿长轴直移、侧移、旋转，再按 F3 路线移动。保存 UWB 日志，检查箱体中心和 yaw 是否连续、时间戳是否递增、两个 Tag 是否同时出现。若 yaw 跳变超过 `pi` wrap 规则、中心偏移或 Tag ID 错误，停止并重新检查安装偏移和世界标定。

## 4. G1 LowState 只读监控

先构建官方 SDK2 只读 bridge。SDK 源码不随 ZIP 内置：

```bash
G1_F3_ALLOW_NETWORK_INSTALL=1 ./scripts/fetch_unitree_sdk2_pinned.sh
UNITREE_SDK2_ROOT="$PWD/vendor/unitree_sdk2" \
  UNITREE_SDK2_SOURCE_DIR="$PWD/vendor/unitree_sdk2" \
  ./scripts/build_g1_sdk2_official.sh
```

如果实验室使用审核过的外部 SDK2 安装前缀，可直接设置 `UNITREE_SDK2_ROOT`。构建输出必须明确为 `SDK2_OFFICIAL_DDS_BUILD=PASS`；没有 SDK 时只能得到 no-SDK smoke，不是 DDS 验证。

机器人必须处于受保护的非自主状态。只读命令：

```bash
python3 -m g1_box_push_deploy g1-readonly-monitor \
  --profile config/hardware_profile.lab.yaml --duration 30 --max-samples 300
```

确认 `q/dq` 为 29 DoF、IMU quaternion/gyro/accelerometer 有限、CRC 有效、`mode_machine` 和 `mode_pr` 与配置一致，并查看 `accepted_samples` 与 `effective_update_rate_hz`。重复 LowState tick 不计为新样本。该程序不会创建 LowCmd publisher、不会释放 motion service、不会发送电机命令。

## 5. 真实状态 Shadow

现场配置完成后，先运行只记录、不输出的统一链：

```bash
python3 -m g1_box_push_deploy shadow --mode full --live \
  --profile config/hardware_profile.lab.yaml --duration 30 \
  --output results/live_shadow.json
```

现场版 Shadow 接收 UWB 三标签和 LowState/IMU，执行：UWB Tag→Root 外参转换、原始 C4 Observation Builder、320D×10 历史、Normalizer、D-zero Contact、冻结 C4、原命令映射、FALCON 575D×5 和 29D joint target 记录。任何断流、重复、CRC 错误、非有限状态或推理异常都会锁存 `SAFE_STOP`；不会发送目标。

## 6. 真实运动（另行授权）

只有完成机械检查、独立急停、防摔保护、控制权检查和现场负责人确认后，才可以在另一个明确授权步骤中测试：

1. 无箱短距离直走 `(0.3, 0, 0)` 和受控停止；
2. P-Control waypoint 路线；
3. Rear 短推，再做 Right 短推和真实换面；
4. 最后才考虑完整 F3。

本发布包默认 `publish_lowcmd: false`，本指南不会自动解除此门控。不要把发送全零力矩当成通用安全停止；停止动作必须遵循现场 G1 模式、急停和操作流程。

## 7. 故障处理

- `PENDING_*`：现场配置未完成，回到第 2 或第 4 步。
- `UWB_DUPLICATE_OR_OUT_OF_ORDER`：检查接收器时间、串口拆包和 Tag/Anchor 配置。
- `LOWSTATE_INVALID_DUPLICATE_OR_OUT_OF_ORDER`：检查 SDK2 DDS、CRC、网卡和重复快照。
- `SAFE_STOP`：保持机器人不动，保存 JSON/终端日志；未经明确恢复许可不得继续。
- `MODE_MISMATCH`：只记录并停止，不修改电机模式或直接尝试发布命令。

真实 UWB 精度、真实 LowState 接收、真实行走、真实推箱和真实 F3 在本离线发布中均为 `NOT_RUN`，必须由现场测试单独记录。
