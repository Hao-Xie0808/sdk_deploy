# go2_rl_gym S10 策略部署

新增 `s10_policy_runner_2.hpp`，类名 `S10PolicyRunner2`，接口与本项目
`PolicyRunnerBase::getRobotAction(const RobotBasicState&, const UserCommand&)` 一致。
现有 `s10_policy_runner.hpp` 和状态机选择未修改。

依据本地 `go2_rl_gym` 的 `s10_config.py`、`s10_env.py`、基础 CTS 配置及
`utils/exporter.py`：

- 默认 5 帧历史，每帧 57 维，输入 `[1,285]`，输出 actions `[1,16]`。
- 历史按角速度、重力、命令、位置、速度、上一动作六组拼接，各组从旧到新。
- 策略和机器人默认均按 FL/FR/HL/HR，每腿 hipx/hipy/knee/wheel 排列。
- 前腿默认角度 `[0,-0.4,0.8,0]`，后腿 `[0,0.4,-0.8,0]`。
- 角速度缩放 0.25，关节速度 0.05；轮位置观测置零。
- 保留 SDK 手柄速度范围 `[1.5,0.5,0.6]`，得到物理速度后，再按训练的
  `[2,2,0.25]` 缩放形成观测；可用 max_cmd_vel_ 调整范围。
- 腿位置目标 `default+0.25*action`，kp=40、kd=1。
- 轮速度目标 `20*action`，kp=0、kd=0.4，前馈力矩为零。
- 观测、动作截断到 ±100；不沿用旧 runner 的启动增益/动作渐变。
- SDK 的 `time_init(5)` 为 5 ms，decimation=4，对应训练的 20 ms 策略周期。
- MoE 的 weights、latent 辅助输出无需传入控制器；只读取 actions。
- OnEnter 清零观测历史与上一动作；检查关节数量、模型尺寸和非有限值。

切换 `state_machine/quadruped_wheel/rl_control_state.hpp` 时，将 include 改为
`s10_policy_runner_2.hpp`，成员类型和 make_shared 类型改为 `S10PolicyRunner2`。
构造示例：

```cpp
s10_policy_ = std::make_shared<S10PolicyRunner2>("s10_policy",
    "/home/xiehao/git/go2_rl_gym/logs/s10_moe_cts/exported/policies/policy.onnx");
```

也可将对应模型放到现有 `policy/policy.onnx`，沿用原模型路径。
启动策略线程前先调用 `policy_ptr_->OnEnter()`，避免重置历史与推理并发执行。
训练参数直接放在类成员和构造函数中，写法与 CC1 runner 一致。
如使用单帧 PPO，将 frame_stack_ 改为 1；历史拼接偏移会随帧数变化。
关节顺序通过 robot_order、policy_order 名称表配置，自动生成双向映射。
历史仍按观测类型拼接，符合 S10 ONNX 导出器，不能照搬 CC1 的逐帧拼接。
下层需执行 PD 并保证力矩限幅与训练一致；本 runner 输出 PD 目标，未运行实机。

## 验证

在 S10_sdk_deploy 根目录执行：

```sh
g++ -std=c++17 -Irun_policy -Iinclude/types -Iinclude/utils -Ithird_party/eigen \
  -Ithird_party/onnxruntime/x86/include tests/s10_policy_runner_2_test.cpp \
  -Lthird_party/onnxruntime/x86/lib \
  -Wl,-rpath,"$PWD/third_party/onnxruntime/x86/lib" \
  -lonnxruntime -o /tmp/s10_policy_runner_2_test
/tmp/s10_policy_runner_2_test /home/xiehao/git/go2_rl_gym/logs/s10_moe_cts/exported/policies/policy.onnx
```

测试覆盖腿/轮目标与 PD 增益、关节名称映射、无效映射拒绝、真实模型加载与推理、
独立构造的首帧历史观测与推理输出对照，以及重新进入策略后的历史清零。
未进行完整 ROS 2 工程构建、闭环仿真或实机验证。
