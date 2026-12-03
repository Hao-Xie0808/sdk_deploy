#include "s10_policy_runner_2.hpp"
#include <cassert>

int main(int argc, char** argv) {
    assert(argc == 2);
    if (argc > 1) {
        S10PolicyRunner2 runner("s10_test", argv[1]);
        types::RobotBasicState state;
        state.base_omega.setZero();
        state.base_rot_mat.setIdentity();
        types::UserCommand command{};
        state.joint_pos = types::VecXf::Zero(16);
        state.joint_vel = types::VecXf::Zero(16);
        state.base_omega << 0.2f, -0.4f, 0.6f;
        state.joint_pos = types::VecXf::LinSpaced(16, -0.3f, 0.4f);
        state.joint_vel = types::VecXf::LinSpaced(16, -1.f, 2.f);
        command.forward_vel_scale = 0.3f;
        command.side_vel_scale = -0.2f;
        command.turnning_vel_scale = 0.5f;
        auto first = runner.getRobotAction(state, command);

        // Independently construct the exporter's first feature-major input.
        types::VecXf expected_obs = types::VecXf::Zero(285);
        expected_obs.segment<3>(12) = state.base_omega * 0.25f;
        expected_obs.segment<3>(27) << 0, 0, -1;
        expected_obs.segment<3>(42) << 0.9f, -0.2f, 0.075f;
        const float defaults[16] = {0,-0.4f,0.8f,0, 0,-0.4f,0.8f,0,
                                   0,0.4f,-0.8f,0, 0,0.4f,-0.8f,0};
        for (int j = 0; j < 16; ++j) {
            expected_obs[109 + j] = j % 4 == 3 ? 0.f : state.joint_pos[j] - defaults[j];
            expected_obs[189 + j] = state.joint_vel[j] * 0.05f;
        }
        Ort::Env env;
        Ort::SessionOptions options;
        Ort::Session session(env, argv[1], options);
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const int64_t shape[] = {1, 285};
        auto input = Ort::Value::CreateTensor<float>(memory, expected_obs.data(), 285, shape, 2);
        const char* in = "obs";
        const char* out = "actions";
        auto outputs = session.Run(Ort::RunOptions{nullptr}, &in, &input, 1, &out, 1);
        types::VecXf expected_actions = Eigen::Map<const types::VecXf>(
            outputs[0].GetTensorData<float>(), 16);
        expected_actions = expected_actions.cwiseMax(-100.f).cwiseMin(100.f);
        for (int j = 0; j < 16; ++j) {
            const bool wheel = j % 4 == 3;
            assert(first.kp[j] == (wheel ? 0.f : 40.f));
            assert(first.kd[j] == (wheel ? 0.4f : 1.f));
            const float pos = wheel ? 0.f : defaults[j] + 0.25f * expected_actions[j];
            const float vel = wheel ? 20.f * expected_actions[j] : 0.f;
            assert(std::abs(first.goal_joint_pos[j] - pos) < 1e-5f);
            assert(std::abs(first.goal_joint_vel[j] - vel) < 1e-4f);
            assert(first.tau_ff[j] == 0.f);
        }
        assert(runner.generate_permutation({"a", "b"}, {"b", "a"}) == std::vector<int>({1, 0}));
        bool rejected = false;
        try { runner.generate_permutation({"a", "b"}, {"a", "a"}); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
        for (int i = 0; i < 7; ++i) runner.getRobotAction(state, command);
        runner.OnEnter();
        auto reset = runner.getRobotAction(state, command);
        assert(first.ConvertToMat().allFinite());
        assert(first.ConvertToMat().isApprox(reset.ConvertToMat()));
        assert(runner.decimation_ == 4);
        runner.DisplayPolicyInfo();
    }
}
