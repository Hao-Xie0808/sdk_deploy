#pragma once

#include "user_command_interface.h"
#include "custom_types.h"
#include <atomic>
#include <cstdio>
#include <functional>
#include <termios.h>

#define AXIS_STEP 0.1

using namespace interface;
using namespace types;

class KeyboardInterface : public UserCommandInterface
{
private:
    std::atomic<bool> start_thread_flag_{false};
    std::thread kb_thread_;
    float max_forward_ = 1.0f;
    float max_side_ = 1.0f;
    float max_yaw_ = 1.0f;

    void ClipNumber(float &num, float low, float up)
    {
        if (low > up) std::cerr << "error clip" << std::endl;
        if (num < low) num = low;
        if (num > up) num = up;
    }

    double GetCurrentTimeStamp()
    {
        static timespec startup_timestamp;
        timespec now_timestamp;
        if (startup_timestamp.tv_sec + startup_timestamp.tv_nsec == 0) {
            clock_gettime(CLOCK_MONOTONIC, &startup_timestamp);
        }
        clock_gettime(CLOCK_MONOTONIC, &now_timestamp);
        return (now_timestamp.tv_sec - startup_timestamp.tv_sec) * 1e3
            + (now_timestamp.tv_nsec - startup_timestamp.tv_nsec) / 1e6;
    }

    void ClearVelocity()
    {
        usr_cmd_->forward_vel_scale = 0.0f;
        usr_cmd_->side_vel_scale = 0.0f;
        usr_cmd_->turnning_vel_scale = 0.0f;
    }

public:
    KeyboardInterface(RobotName robot_name) : UserCommandInterface(robot_name)
    {
        std::memset(usr_cmd_, 0, sizeof(UserCommand));
        std::cout << "Using Keyboard Command Interface (Lite3 style)" << std::endl;
    }

    ~KeyboardInterface() { Stop(); }

    void Start() override
    {
        if (start_thread_flag_) return;
        if (kb_thread_.joinable()) kb_thread_.join();
        ClearVelocity();
        start_thread_flag_ = true;
        kb_thread_ = std::thread(std::bind(&KeyboardInterface::Run, this));
    }

    void Stop() override
    {
        start_thread_flag_ = false;
        if (kb_thread_.joinable()) kb_thread_.join();
        ClearVelocity();
    }

    UserCommand *GetUserCommand() override
    {
        return usr_cmd_;
    }

    void set_max_velocities(float fwd, float side, float yaw)
    {
        max_forward_ = std::abs(fwd);
        max_side_ = std::abs(side);
        max_yaw_ = std::abs(yaw);
    }

    void Run()
    {
        struct termios oldt, newt;
        if (tcgetattr(STDIN_FILENO, &oldt) != 0) {
            std::cerr << "Failed to read keyboard terminal settings" << std::endl;
            start_thread_flag_ = false;
            return;
        }
        newt = oldt;
        newt.c_lflag &= ~(ICANON | ECHO);
        newt.c_cc[VMIN] = 0;
        newt.c_cc[VTIME] = 1;
        if (tcsetattr(STDIN_FILENO, TCSANOW, &newt) != 0) {
            start_thread_flag_ = false;
            return;
        }

        char input;
        std::cout << "Start Keyboard Listening" << std::endl;
        std::cout << "W/S A/D Q/E: adjust velocity; release: hold; Tab/Space: stop" << std::endl;
        while (start_thread_flag_) {
            usr_cmd_->time_stamp = GetCurrentTimeStamp();
            if (read(STDIN_FILENO, &input, 1) > 0) {
                std::cout << "input: " << input << std::endl;
                if (input == 'r') {
                    ClearVelocity();
                    usr_cmd_->target_mode = uint8_t(RobotMotionState::JointDamping);
                    continue;
                }
                if (input == '\t' || input == ' ' || input == 27) {
                    ClearVelocity();
                    if (input == 27) start_thread_flag_ = false;
                    continue;
                }
                switch (msfb_->GetCurrentState()) {
                    case RobotMotionState::WaitingForStand:
                    case RobotMotionState::LieDown:
                        if (input == 'z') {
                            usr_cmd_->target_mode = uint8_t(RobotMotionState::StandingUp);
                        }
                        break;
                    case RobotMotionState::StandingUp:
                        if (input == 'c') {
                            usr_cmd_->target_mode = uint8_t(RobotMotionState::RLControlMode);
                        }
                        if (input == 'x') {
                            ClearVelocity();
                            usr_cmd_->target_mode = uint8_t(RobotMotionState::LieDown);
                        }
                        break;
                    case RobotMotionState::RLControlMode:
                        if (input == 'w') {
                            usr_cmd_->side_vel_scale = 0.0f;
                            usr_cmd_->turnning_vel_scale = 0.0f;
                            usr_cmd_->forward_vel_scale += AXIS_STEP;
                        }
                        else if (input == 's') {
                            usr_cmd_->side_vel_scale = 0.0f;
                            usr_cmd_->turnning_vel_scale = 0.0f;
                            usr_cmd_->forward_vel_scale -= AXIS_STEP;
                        }

                        if (input == 'a') {
                            usr_cmd_->forward_vel_scale = 0.0f;
                            usr_cmd_->turnning_vel_scale = 0.0f;
                            usr_cmd_->side_vel_scale += AXIS_STEP;
                        }
                        else if (input == 'd') {
                            usr_cmd_->forward_vel_scale = 0.0f;
                            usr_cmd_->turnning_vel_scale = 0.0f;
                            usr_cmd_->side_vel_scale -= AXIS_STEP;
                        }

                        if (input == 'q') {
                            usr_cmd_->forward_vel_scale = 0.0f;
                            usr_cmd_->side_vel_scale = 0.0f;
                            usr_cmd_->turnning_vel_scale += AXIS_STEP;
                        }
                        else if (input == 'e') {
                            usr_cmd_->forward_vel_scale = 0.0f;
                            usr_cmd_->side_vel_scale = 0.0f;
                            usr_cmd_->turnning_vel_scale -= AXIS_STEP;
                        }

                        if (input == 'x') {
                            ClearVelocity();
                            usr_cmd_->target_mode = uint8_t(RobotMotionState::LieDown);
                        }

                        // 松键后保持速度，不按时间清零。
                        ClipNumber(usr_cmd_->forward_vel_scale, -max_forward_, max_forward_);
                        ClipNumber(usr_cmd_->side_vel_scale, -max_side_, max_side_);
                        ClipNumber(usr_cmd_->turnning_vel_scale, -max_yaw_, max_yaw_);
                        break;
                    default:
                        break;
                }
            }
            if (msfb_->GetCurrentState() != RobotMotionState::RLControlMode) {
                ClearVelocity();
            }
        }
        ClearVelocity();
        tcsetattr(STDIN_FILENO, TCSANOW, &oldt);
    }
};
