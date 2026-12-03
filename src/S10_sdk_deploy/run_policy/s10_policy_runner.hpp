/**
 * @file s10_policy_runner.hpp
 * @brief m20_dreamwaq S10 ONNX policy deployment
 */

#ifndef S10_POLICY_RUNNER_HPP_
#define S10_POLICY_RUNNER_HPP_

#include "policy_runner_base.hpp"
#include <onnxruntime_cxx_api.h>

#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <deque>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace types;

class S10PolicyRunner : public PolicyRunnerBase
{
private:
    friend struct S10DreamWaQTestAccess;
    std::string model_path_;

    Ort::Env env_;
    Ort::SessionOptions session_options_;
    Ort::Session session_;
    Ort::MemoryInfo memory_info_;

    std::vector<const char *> input_names_ = {"obs"};
    std::vector<const char *> output_names_ = {"actions"};
    // S10_Cfg_Yu: five historical observations followed by the current one.
    const int obs_dim_ = 57;
    const int frame_stack_ = 6;
    const int stacked_obs_dim_ = obs_dim_ * frame_stack_; // 342
    const int act_dim_ = 16;
    std::deque<VecXf> obs_history_;

    VecXf current_obs_;
    VecXf joint_pos_rl, joint_vel_rl;
    VecXf last_action, action, tmp_action;
    VecXf dof_pos_default_robot, dof_pos_default_policy;
    VecXf kp_, kd_;
    Vec3f max_cmd_vel_;
    Vec3f gravity_direction = Vec3f(0., 0., -1.);

    float linear_vel_scale_ = 2.0;
    float omega_scale_ = 0.25;
    float dof_vel_scale_ = 0.05;
    float action_scale_ = 0.25;  // 腿关节位置增量
    float vel_scale_ = 5.0;    // 轮关节目标速度，不再乘 action_scale_
    float clip_obs_ = 100.0;
    float clip_actions_ = 100.0;

    std::vector<std::string> robot_order = {
        "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint", "fl_wheel_joint",
        "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint", "fr_wheel_joint",
        "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint", "hl_wheel_joint",
        "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint", "hr_wheel_joint"};

    std::vector<std::string> policy_order = {
        "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint", "fl_wheel_joint",
        "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint", "fr_wheel_joint",
        "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint", "hl_wheel_joint",
        "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint", "hr_wheel_joint"};

    std::vector<int> robot2policy_idx, policy2robot_idx;
    RobotAction ra;

public:
    S10PolicyRunner(const std::string &policy_name, const std::string &policy_path)
        : PolicyRunnerBase(policy_name),
          model_path_(policy_path),
          env_(ORT_LOGGING_LEVEL_WARNING, "S10Policy"),
          session_options_(),
          session_(nullptr),
          memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
    {
        std::cout << "[ONNX INIT] Loading model: " << model_path_ << std::endl;
        session_options_.SetIntraOpNumThreads(1);
        session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session_ = Ort::Session(env_, model_path_.c_str(), session_options_);

        if (session_.GetInputCount() != 1)
            throw std::runtime_error("S10: expected one observation input");
        Ort::AllocatorWithDefaultOptions allocator;
        auto input_name = session_.GetInputNameAllocated(0, allocator);
        if (std::string(input_name.get()) != "obs")
            throw std::runtime_error("S10: expected input named obs");
        CheckTensor(session_.GetInputTypeInfo(0), stacked_obs_dim_);
        bool found_output = false;
        for (size_t i = 0; i < session_.GetOutputCount(); ++i)
        {
            auto output_name = session_.GetOutputNameAllocated(i, allocator);
            if (std::string(output_name.get()) == "actions")
            {
                CheckTensor(session_.GetOutputTypeInfo(i), act_dim_);
                found_output = true;
                break;
            }
        }
        if (!found_output)
            throw std::runtime_error("S10: expected output named actions");

        dof_pos_default_robot.setZero(act_dim_);
        dof_pos_default_robot << 0.0, -0.55,  1.2, 0.0,
                                 0.0, -0.55,  1.2, 0.0,
                                 0.0,  0.55, -1.2, 0.0,
                                 0.0,  0.55, -1.2, 0.0;

        robot2policy_idx = generate_permutation(robot_order, policy_order);
        policy2robot_idx = generate_permutation(policy_order, robot_order);
        dof_pos_default_policy.setZero(act_dim_);
        for (int i = 0; i < act_dim_; ++i)
            dof_pos_default_policy(i) = dof_pos_default_robot(robot2policy_idx[i]);

        kp_ = Vec4f(40.0, 40.0, 40.0, 0.0).replicate(4, 1);
        kd_ = Vec4f(1.0, 1.0, 1.0, 0.4).replicate(4, 1);
        max_cmd_vel_ << 1.2, 0.6, 1.0; // Training command ranges; reverse limit is 1.0 m/s.

        joint_pos_rl.setZero(act_dim_);
        joint_vel_rl.setZero(act_dim_);
        ra.goal_joint_pos = VecXf::Zero(act_dim_);
        ra.goal_joint_vel = VecXf::Zero(act_dim_);
        ra.tau_ff = VecXf::Zero(act_dim_);
        ra.kp = kp_;
        ra.kd = kd_;

        decimation_ = 4; // SDK 状态机 5ms × 4 = 训练策略周期 20ms
        OnEnter();
        std::cout << "[ONNX INIT] Model loaded successfully." << std::endl;
    }

    std::vector<int> generate_permutation(
        const std::vector<std::string> &from,
        const std::vector<std::string> &to)
    {
        std::unordered_map<std::string, int> idx_map;
        for (size_t i = 0; i < from.size(); ++i)
        {
            if (!idx_map.emplace(from[i], i).second)
                throw std::invalid_argument("S10: duplicate joint name " + from[i]);
        }
        if (from.size() != to.size())
            throw std::invalid_argument("S10: joint order sizes differ");

        std::vector<int> perm;
        for (const auto &name : to)
        {
            auto it = idx_map.find(name);
            if (it == idx_map.end())
                throw std::invalid_argument("S10: missing or duplicate joint " + name);
            perm.push_back(it->second);
            idx_map.erase(it);
        }
        return perm;
    }

    void DisplayPolicyInfo() override
    {
        std::cout << "ONNX policy: " << policy_name_ << "\n";
        std::cout << "path: " << model_path_ << "\n";
        std::cout << "obs_dim: " << obs_dim_ << ", frame_stack: " << frame_stack_
                  << ", action_dim: " << act_dim_ << "\n";
    }

    void OnEnter() override
    {
        run_cnt_ = 0;
        cmd_vel_input_.setZero();
        current_obs_.setZero(obs_dim_);
        last_action.setZero(act_dim_);
        action.setZero(act_dim_);
        tmp_action.setZero(act_dim_);
        obs_history_.assign(frame_stack_, VecXf::Zero(obs_dim_));
    }

    RobotAction getRobotAction(const RobotBasicState &ro, const UserCommand &uc) override
    {
        if (ro.joint_pos.size() != act_dim_ || ro.joint_vel.size() != act_dim_)
            throw std::invalid_argument("S10: expected 16 joint positions and velocities");

        Vec3f base_omega = ro.base_omega * omega_scale_;
        Vec3f projected_gravity = ro.base_rot_mat.transpose() * gravity_direction;
        Vec3f command_scale(uc.forward_vel_scale, uc.side_vel_scale, uc.turnning_vel_scale);
        if (!command_scale.allFinite())
            throw std::invalid_argument("S10: non-finite command");
        command_scale = command_scale.cwiseMax(-1.0f).cwiseMin(1.0f);
        Vec3f cmd_vel = command_scale.cwiseProduct(max_cmd_vel_);
        if (command_scale[0] < 0.0f)
            cmd_vel[0] = command_scale[0]; // asymmetric training range [-1.0, 1.2]
        Vec3f cmd_obs;
        cmd_obs[0] = cmd_vel[0] * linear_vel_scale_;
        cmd_obs[1] = cmd_vel[1] * linear_vel_scale_;
        cmd_obs[2] = cmd_vel[2] * omega_scale_;

        for (int i = 0; i < act_dim_; ++i)
        {
            joint_pos_rl(i) = ro.joint_pos(robot2policy_idx[i]) - dof_pos_default_policy(i);
            joint_vel_rl(i) = ro.joint_vel(robot2policy_idx[i]) * dof_vel_scale_;
            // 轮关节连续转动，训练时不观测轮位置。
            if (robot2policy_idx[i] % 4 == 3)
                joint_pos_rl(i) = 0.0;
        }

        current_obs_ << cmd_obs,
                        base_omega,
                        projected_gravity,
                        joint_pos_rl,
                        joint_vel_rl,
                        last_action;
        if (!current_obs_.allFinite())
            throw std::runtime_error("S10: non-finite observation");
        current_obs_ = current_obs_.cwiseMax(-clip_obs_).cwiseMin(clip_obs_);

        // Chronological history: five previous frames, then the current frame.
        // Commands are visible only in the current observation (s10.py/exporter).
        obs_history_.back().head<3>().setZero();
        obs_history_.pop_front();
        obs_history_.push_back(current_obs_);

        VecXf stacked_obs(stacked_obs_dim_);
        for (int i = 0; i < frame_stack_; ++i) {
            stacked_obs.segment(i * obs_dim_, obs_dim_) = obs_history_[i];
        }

        std::array<int64_t, 2> input_shape{1, stacked_obs_dim_};
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info_, stacked_obs.data(), stacked_obs_dim_,
            input_shape.data(), input_shape.size());
        auto output_tensors = session_.Run(Ort::RunOptions{nullptr},
                                           input_names_.data(), &input_tensor, 1,
                                           output_names_.data(), 1);
        if (output_tensors[0].GetTensorTypeAndShapeInfo().GetElementCount() != act_dim_)
            throw std::runtime_error("S10: expected 16 actions");
        const float *action_data = output_tensors[0].GetTensorData<float>();
        action = Eigen::Map<const VecXf>(action_data, act_dim_);
        if (!action.allFinite())
            throw std::runtime_error("S10: non-finite actions");
        action = action.cwiseMax(-clip_actions_).cwiseMin(clip_actions_);
        last_action = action;

        // 将策略动作转回机器人顺序：腿输出目标位置，轮输出目标速度。
        for (int i = 0; i < act_dim_; ++i)
            tmp_action(i) = action(policy2robot_idx[i]);

        ra.goal_joint_pos.setZero();
        ra.goal_joint_vel.setZero();
        for (int i = 0; i < act_dim_; ++i)
        {
            if (i % 4 == 3)
                ra.goal_joint_vel(i) = tmp_action(i) * vel_scale_;
            else
                ra.goal_joint_pos(i) = dof_pos_default_robot(i) + tmp_action(i) * action_scale_;
        }
        ra.tau_ff.setZero();
        ra.kp = kp_;
        ra.kd = kd_;
        ++run_cnt_;
        return ra;
    }

private:
    void CheckTensor(const Ort::TypeInfo &type, int width)
    {
        auto info = type.GetTensorTypeAndShapeInfo();
        auto shape = info.GetShape();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            shape.size() != 2 || (shape[0] != 1 && shape[0] != -1) || shape[1] != width)
            throw std::runtime_error("S10: incompatible ONNX tensor shape or type");
    }
};

#endif // S10_POLICY_RUNNER_HPP_
