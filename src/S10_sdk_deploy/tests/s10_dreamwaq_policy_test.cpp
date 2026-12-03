#include "s10_policy_runner.hpp"
#include <cassert>
#include <deque>

struct S10DreamWaQTestAccess {
    static types::VecXf observation(const S10PolicyRunner &runner) {
        types::VecXf obs(342);
        for (int i = 0; i < 6; ++i) obs.segment(i*57,57) = runner.obs_history_[i];
        return obs;
    }
    static types::VecXf action(const S10PolicyRunner &runner) { return runner.last_action; }
};

int main(int argc, char **argv) {
    assert(argc == 2 || argc == 3);
    if (argc == 3) {
        bool rejected = false;
        try { S10PolicyRunner incompatible("bad_shape", argv[2]); }
        catch (const std::runtime_error &) { rejected = true; }
        assert(rejected);
    }
    S10PolicyRunner runner("dreamwaq_test", argv[1]);
    const float defaults[] = {0,-0.55f,1.2f,0, 0,-0.55f,1.2f,0,
                              0,0.55f,-1.2f,0, 0,0.55f,-1.2f,0};
    types::RobotBasicState state;
    state.base_rot_mat.setIdentity();
    state.joint_pos = types::VecXf::LinSpaced(16, -0.3f, 0.4f);
    state.joint_vel = types::VecXf::LinSpaced(16, -1.f, 2.f);
    types::UserCommand command{};
    // Independent reconstruction of s10.py observations and exported ONNX inputs.
    for (int episode = 0; episode < 2; ++episode) {
        runner.OnEnter();
        std::deque<types::VecXf> history(5, types::VecXf::Zero(57));
        types::VecXf previous_action = types::VecXf::Zero(16);
        for (int step = 0; step < 9; ++step) {
            command.forward_vel_scale = step % 2 ? -0.4f : 0.3f;
            command.side_vel_scale = -0.2f;
            command.turnning_vel_scale = 0.5f;
            state.base_omega << 0.2f * step, -0.4f, 0.6f;
            // Exercise observation clipping, wheel-position masking and history rollover.
            state.joint_vel[0] = step == 3 ? 3000.f : 0.1f * step;
            types::VecXf obs = types::VecXf::Zero(57);
            obs.head<3>() << (step % 2 ? -0.8f : 0.72f), -0.24f, 0.125f;
            obs.segment<3>(3) = state.base_omega * 0.25f;
            obs.segment<3>(6) << 0, 0, -1;
            for (int j = 0; j < 16; ++j) {
                obs[9+j] = j % 4 == 3 ? 0.f : state.joint_pos[j] - defaults[j];
                obs[25+j] = state.joint_vel[j] * 0.05f;
            }
            obs.tail(16) = previous_action;
            obs = obs.cwiseMax(-100.f).cwiseMin(100.f);
            types::VecXf input_data(342);
            for (int i = 0; i < 5; ++i) input_data.segment(i*57,57) = history[i];
            input_data.tail(57) = obs;
            auto result = runner.getRobotAction(state, command);
            assert(S10DreamWaQTestAccess::observation(runner).isApprox(input_data, 1e-6f));
            previous_action = S10DreamWaQTestAccess::action(runner);
            assert(previous_action.allFinite());
            assert(previous_action.cwiseAbs().maxCoeff() <= 100.f);
            assert(result.ConvertToMat().allFinite());
            for (int j = 0; j < 16; ++j) {
                bool wheel = j % 4 == 3;
                assert(result.kp[j] == (wheel ? 0.f : 40.f));
                assert(result.kd[j] == (wheel ? 0.4f : 1.f));
                assert(std::abs(result.goal_joint_pos[j] - (wheel ? 0.f : defaults[j]+0.25f*previous_action[j])) < 1e-4f);
                assert(std::abs(result.goal_joint_vel[j] - (wheel ? 5.f*previous_action[j] : 0.f)) < 1e-4f);
                assert(result.tau_ff[j] == 0.f);
            }
            history.pop_front();
            obs.head<3>().setZero();
            history.push_back(obs);
        }
    }
    assert(runner.decimation_ == 4);
    std::cout << "DreamWaQ multi-step observation/action/reset checks passed\n";
}
