#include "g1_sdk2_bridge.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>

#if defined(G1_USE_UNITREE_SDK2)
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#endif

namespace g1_box_push {

namespace {

bool finite_array(const float* values, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(values[i])) return false;
  }
  return true;
}

}  // namespace

std::uint32_t crc32_core(const std::uint32_t* words, std::uint32_t length) {
  unsigned int crc = 0xFFFFFFFFu;
  constexpr unsigned int polynomial = 0x04c11db7u;
  for (std::uint32_t i = 0; i < length; ++i) {
    unsigned int xbit = 1u << 31;
    const unsigned int data = words[i];
    for (unsigned int bit = 0; bit < 32; ++bit) {
      if (crc & 0x80000000u) { crc <<= 1; crc ^= polynomial; }
      else { crc <<= 1; }
      if (data & xbit) crc ^= polynomial;
      xbit >>= 1;
    }
  }
  return crc;
}

bool valid_joint_contract() {
  // Official G1 29-DoF order: legs [0:12], waist [12:15], left arm
  // [15:22], right arm [22:29].  This is intentionally identity-mapped.
  return kG1MotorCount == 29;
}

bool official_lowcmd_slot_contract() {
#if defined(G1_USE_UNITREE_SDK2)
  using OfficialCommand = unitree_hg::msg::dds_::LowCmd_;
  using OfficialState = unitree_hg::msg::dds_::LowState_;
  using CommandSlots = std::remove_reference_t<decltype(std::declval<OfficialCommand&>().motor_cmd())>;
  using StateSlots = std::remove_reference_t<decltype(std::declval<OfficialState&>().motor_state())>;
  static_assert(std::tuple_size<CommandSlots>::value == 35, "pinned HG LowCmd slot count changed");
  static_assert(std::tuple_size<StateSlots>::value == 35, "pinned HG LowState slot count changed");
  return std::tuple_size<CommandSlots>::value == 35 && std::tuple_size<StateSlots>::value == 35 && kG1MotorCount == 29;
#else
  // The official IDL assertion is compiled in the SDK-enabled build.  The
  // no-SDK smoke only validates the deployment-side active count.
  return kG1MotorCount == 29;
#endif
}

bool hardware_output_preconditions_pass(const OutputPreconditionInput& input,
                                        std::uint8_t expected_mode_machine,
                                        std::uint8_t expected_mode_pr,
                                        std::uint32_t max_state_age_ms,
                                        std::string* reason) {
  auto fail = [reason](const char* value) {
    if (reason) *reason = value;
    return false;
  };
  if (!input.has_state) return fail("NO_LOWSTATE");
  if (!input.crc_valid) return fail("LOWSTATE_CRC_INVALID");
  if (!input.finite) return fail("LOWSTATE_NONFINITE");
  if (!input.joints_finite) return fail("LOWSTATE_JOINTS_INVALID");
  if (!input.imu_finite) return fail("LOWSTATE_IMU_INVALID");
  if (input.joint_count != kG1MotorCount) return fail("LOWSTATE_JOINT_COUNT_INVALID");
  if (input.mode_machine == 0) return fail("LOWSTATE_MODE_MACHINE_MISSING");
  if (input.mode_machine != expected_mode_machine) return fail("LOWSTATE_MODE_MACHINE_MISMATCH");
  if (input.mode_pr != expected_mode_pr) return fail("LOWSTATE_MODE_PR_MISMATCH");
  if (input.state_age_ms > max_state_age_ms) return fail("LOWSTATE_STALE");
  if (reason) reason->assign("OK");
  return true;
}

bool output_gate(bool cli_gate, bool environment_gate, bool profile_gate) {
  return cli_gate && environment_gate && profile_gate;
}

struct G1Sdk2Bridge::Impl {
  mutable std::mutex mutex;
  LowStateSnapshot latest;
  bool received = false;
  bool read_only_initialized = false;
  bool output_initialized = false;
  std::chrono::steady_clock::time_point last_state_wall{};
#if defined(G1_USE_UNITREE_SDK2)
  unitree::robot::ChannelSubscriberPtr<unitree_hg::msg::dds_::LowState_> lowstate_subscriber;
  unitree::robot::ChannelPublisherPtr<unitree_hg::msg::dds_::LowCmd_> lowcmd_publisher;
  std::shared_ptr<unitree::robot::b2::MotionSwitcherClient> motion_switcher;
#endif
};

G1Sdk2Bridge::G1Sdk2Bridge(BridgeConfig config) : config_(std::move(config)), impl_(new Impl()) {}

G1Sdk2Bridge::~G1Sdk2Bridge() { delete impl_; }

bool G1Sdk2Bridge::initialize_read_only() {
#if defined(G1_USE_UNITREE_SDK2)
  unitree::robot::ChannelFactory::Instance()->Init(config_.dds_domain, config_.network_interface);
  impl_->lowstate_subscriber = std::make_shared<unitree::robot::ChannelSubscriber<unitree_hg::msg::dds_::LowState_>>(config_.state_topic);
  impl_->lowstate_subscriber->InitChannel([this](const void* raw) {
    const auto& state = *static_cast<const unitree_hg::msg::dds_::LowState_*>(raw);
    const auto crc = crc32_core(reinterpret_cast<const std::uint32_t*>(&state), (sizeof(state) >> 2) - 1);
    if (state.crc() != crc) return;
    LowStateSnapshot snapshot;
    snapshot.tick_ms = state.tick();
    snapshot.mode_machine = state.mode_machine();
    snapshot.mode_pr = state.mode_pr();
    snapshot.crc_valid = true;
    for (std::size_t i = 0; i < kG1MotorCount; ++i) {
      snapshot.q[i] = state.motor_state().at(i).q();
      snapshot.dq[i] = state.motor_state().at(i).dq();
      snapshot.tau_est[i] = state.motor_state().at(i).tau_est();
    }
    for (std::size_t i = 0; i < 4; ++i) snapshot.imu_quaternion_wxyz[i] = state.imu_state().quaternion().at(i);
    for (std::size_t i = 0; i < 3; ++i) {
      snapshot.imu_gyroscope[i] = state.imu_state().gyroscope().at(i);
      snapshot.imu_accelerometer[i] = state.imu_state().accelerometer().at(i);
      snapshot.imu_rpy[i] = state.imu_state().rpy().at(i);
    }
    snapshot.finite = finite_array(snapshot.q.data(), snapshot.q.size()) && finite_array(snapshot.dq.data(), snapshot.dq.size()) && finite_array(snapshot.imu_gyroscope.data(), snapshot.imu_gyroscope.size());
    if (!snapshot.finite) return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->latest = snapshot;
    impl_->received = true;
    impl_->last_state_wall = std::chrono::steady_clock::now();
  }, 1);
  impl_->read_only_initialized = true;
  return true;
#else
  // The no-SDK build is deliberately usable for CI and replay tests, but it
  // cannot create a DDS subscription.
  impl_->read_only_initialized = true;
  return false;
#endif
}

bool G1Sdk2Bridge::initialize_output(bool cli_gate, bool environment_gate, bool profile_gate) {
  if (!output_gate(cli_gate, environment_gate, profile_gate)) return false;
  if (!hardware_output_preconditions_pass()) return false;
#if defined(G1_USE_UNITREE_SDK2) && defined(G1_ENABLE_LOWCMD_PUBLISH)
  if (!impl_->read_only_initialized) return false;
  impl_->lowcmd_publisher = std::make_shared<unitree::robot::ChannelPublisher<unitree_hg::msg::dds_::LowCmd_>>(config_.command_topic);
  impl_->lowcmd_publisher->InitChannel();
  impl_->motion_switcher = std::make_shared<unitree::robot::b2::MotionSwitcherClient>();
  impl_->motion_switcher->SetTimeout(5.0F);
  impl_->motion_switcher->Init();
  impl_->output_initialized = true;
  return true;
#else
  return false;
#endif
}

bool G1Sdk2Bridge::has_state() const { std::lock_guard<std::mutex> lock(impl_->mutex); return impl_->received; }

LowStateSnapshot G1Sdk2Bridge::latest_state() const { std::lock_guard<std::mutex> lock(impl_->mutex); return impl_->latest; }

bool G1Sdk2Bridge::hardware_output_preconditions_pass(std::string* reason) const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (!impl_->received) {
    if (reason) *reason = "NO_LOWSTATE";
    return false;
  }
  const auto& state = impl_->latest;
  if (impl_->last_state_wall.time_since_epoch().count() == 0) {
    if (reason) *reason = "LOWSTATE_TIMESTAMP_MISSING";
    return false;
  }
  const auto age_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - impl_->last_state_wall).count();
  OutputPreconditionInput input;
  input.has_state = impl_->received;
  input.crc_valid = state.crc_valid;
  input.finite = state.finite;
  input.joints_finite = finite_array(state.q.data(), state.q.size()) && finite_array(state.dq.data(), state.dq.size());
  input.imu_finite = finite_array(state.imu_quaternion_wxyz.data(), state.imu_quaternion_wxyz.size()) && finite_array(state.imu_gyroscope.data(), state.imu_gyroscope.size());
  input.joint_count = state.q.size();
  input.mode_machine = state.mode_machine;
  input.mode_pr = state.mode_pr;
  input.state_age_ms = age_ms < 0 ? config_.max_state_age_ms + 1 : static_cast<std::uint32_t>(age_ms);
  return g1_box_push::hardware_output_preconditions_pass(input, config_.expected_mode_machine, config_.expected_mode_pr, config_.max_state_age_ms, reason);
}

bool G1Sdk2Bridge::motion_service_active(std::string* form, std::string* name) const {
#if defined(G1_USE_UNITREE_SDK2) && defined(G1_ENABLE_LOWCMD_PUBLISH)
  if (!impl_->motion_switcher) return false;
  std::string local_form, local_name;
  const int ret = impl_->motion_switcher->CheckMode(local_form, local_name);
  if (form) *form = local_form;
  if (name) *name = local_name;
  return ret == 0 && !local_name.empty();
#else
  if (form) form->clear();
  if (name) name->clear();
  return false;
#endif
}

bool G1Sdk2Bridge::release_motion_service(bool cli_gate, bool environment_gate, bool profile_gate) {
  if (!output_gate(cli_gate, environment_gate, profile_gate)) {
    std::cerr << "SDK2_RELEASE_ERROR=OUTPUT_GATE_NOT_AUTHORIZED\n";
    return false;
  }
#if defined(G1_USE_UNITREE_SDK2) && defined(G1_ENABLE_LOWCMD_PUBLISH)
  if (!impl_->motion_switcher) {
    std::cerr << "SDK2_RELEASE_ERROR=MOTION_SWITCHER_UNINITIALIZED\n";
    return false;
  }
  std::string form, name;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(config_.release_timeout_ms);
  for (std::uint32_t attempt = 0; attempt < config_.release_max_attempts && std::chrono::steady_clock::now() < deadline; ++attempt) {
    if (!motion_service_active(&form, &name)) return true;
    if (impl_->motion_switcher->ReleaseMode() != 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
  }
  const bool released = !motion_service_active(&form, &name);
  if (!released) std::cerr << "SDK2_RELEASE_ERROR=TIMEOUT_AFTER_BOUNDED_ATTEMPTS\n";
  return released;
#else
  std::cerr << "SDK2_RELEASE_ERROR=OUTPUT_COMPILE_GATE_DISABLED\n";
  return false;
#endif
}

LowCmdTarget G1Sdk2Bridge::build_low_cmd(const LowCmdTarget& target) const {
  LowCmdTarget result = target;
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (impl_->received) {
    result.mode_machine = impl_->latest.mode_machine;
    result.mode_pr = impl_->latest.mode_pr;
  } else {
    result.mode_machine = 0;
    result.mode_pr = 0;
  }
  return result;
}

bool G1Sdk2Bridge::publish_low_cmd(const LowCmdTarget& target, bool cli_gate, bool environment_gate, bool profile_gate) {
  if (!output_gate(cli_gate, environment_gate, profile_gate) || !impl_->output_initialized) return false;
  if (!hardware_output_preconditions_pass() || !official_lowcmd_slot_contract()) return false;
#if defined(G1_USE_UNITREE_SDK2) && defined(G1_ENABLE_LOWCMD_PUBLISH)
  unitree_hg::msg::dds_::LowCmd_ command{};
  const auto prepared = build_low_cmd(target);
  command.mode_machine() = prepared.mode_machine;
  command.mode_pr() = prepared.mode_pr;
  for (std::size_t i = 0; i < kG1MotorCount; ++i) {
    command.motor_cmd().at(i).mode() = 1;
    command.motor_cmd().at(i).q() = prepared.q[i];
    command.motor_cmd().at(i).dq() = prepared.dq[i];
    command.motor_cmd().at(i).kp() = prepared.kp[i];
    command.motor_cmd().at(i).kd() = prepared.kd[i];
    command.motor_cmd().at(i).tau() = prepared.tau[i];
  }
  // The HG IDL has 35 slots.  Slots [29, 35) are deliberately untouched and
  // must remain the generated zero/default MotorCmd values.
  for (std::size_t i = kG1MotorCount; i < command.motor_cmd().size(); ++i) {
    const auto& unused = command.motor_cmd().at(i);
    if (unused.mode() != 0 || unused.q() != 0.0F || unused.dq() != 0.0F || unused.kp() != 0.0F || unused.kd() != 0.0F || unused.tau() != 0.0F) return false;
  }
  command.crc() = crc32_core(reinterpret_cast<const std::uint32_t*>(&command), (sizeof(command) >> 2) - 1);
  impl_->lowcmd_publisher->Write(command);
  return true;
#else
  (void)target;
  return false;
#endif
}

}  // namespace g1_box_push
