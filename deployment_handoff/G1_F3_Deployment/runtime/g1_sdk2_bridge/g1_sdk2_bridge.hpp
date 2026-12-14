#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace g1_box_push {

constexpr std::size_t kG1MotorCount = 29;

struct BridgeConfig {
  std::uint32_t dds_domain = 0;
  std::string network_interface;
  std::string state_topic = "rt/lowstate";
  std::string command_topic = "rt/lowcmd";
  // These are compatibility expectations, not command values.  Commands
  // mirror the fresh LowState mode fields after the checks below pass.
  std::uint8_t expected_mode_machine = 5;
  std::uint8_t expected_mode_pr = 0;
  std::uint32_t max_state_age_ms = 200;
  std::uint32_t release_max_attempts = 10;
  std::uint32_t release_timeout_ms = 1000;
};

struct LowStateSnapshot {
  std::array<float, kG1MotorCount> q{};
  std::array<float, kG1MotorCount> dq{};
  std::array<float, kG1MotorCount> tau_est{};
  std::array<float, 4> imu_quaternion_wxyz{};
  std::array<float, 3> imu_gyroscope{};
  std::array<float, 3> imu_accelerometer{};
  std::array<float, 3> imu_rpy{};
  std::uint32_t tick_ms = 0;
  std::uint8_t mode_machine = 0;
  std::uint8_t mode_pr = 0;
  bool crc_valid = false;
  bool finite = false;
};

struct LowCmdTarget {
  std::array<float, kG1MotorCount> q{};
  std::array<float, kG1MotorCount> dq{};
  std::array<float, kG1MotorCount> kp{};
  std::array<float, kG1MotorCount> kd{};
  std::array<float, kG1MotorCount> tau{};
  std::uint8_t mode_machine = 0;
  std::uint8_t mode_pr = 0;
};

// Versioned, transport-neutral boundary used by the Python deployment
// runtime.  The SDK2 process owns DDS; Python never imports DDS or constructs
// LowState_/LowCmd_ messages.  See ipc_protocol.hpp for the wire contract.

// Same CRC32 core used by the official SDK2 G1 low-level examples.
std::uint32_t crc32_core(const std::uint32_t* words, std::uint32_t length);

bool valid_joint_contract();
bool output_gate(bool cli_gate, bool environment_gate, bool profile_gate);
bool official_lowcmd_slot_contract();

struct OutputPreconditionInput {
  bool has_state = false;
  bool crc_valid = false;
  bool finite = false;
  bool joints_finite = false;
  bool imu_finite = false;
  std::size_t joint_count = 0;
  std::uint8_t mode_machine = 0;
  std::uint8_t mode_pr = 0;
  std::uint32_t state_age_ms = 0;
};

bool hardware_output_preconditions_pass(const OutputPreconditionInput& input,
                                        std::uint8_t expected_mode_machine,
                                        std::uint8_t expected_mode_pr,
                                        std::uint32_t max_state_age_ms,
                                        std::string* reason = nullptr);

class G1Sdk2Bridge {
 public:
  explicit G1Sdk2Bridge(BridgeConfig config);
  ~G1Sdk2Bridge();

  // Read-only initialization subscribes to rt/lowstate only.  It never
  // claims/releases motion control and never creates a LowCmd publisher.
  bool initialize_read_only();
  bool initialize_output(bool cli_gate, bool environment_gate, bool profile_gate);
  // Single fail-closed output precondition: valid fresh LowState must already
  // have arrived and its live mode must match the expected robot contract.
  bool hardware_output_preconditions_pass(std::string* reason = nullptr) const;
  bool has_state() const;
  LowStateSnapshot latest_state() const;
  bool motion_service_active(std::string* form, std::string* name) const;
  bool release_motion_service(bool cli_gate, bool environment_gate, bool profile_gate);
  LowCmdTarget build_low_cmd(const LowCmdTarget& target) const;
  bool publish_low_cmd(const LowCmdTarget& target, bool cli_gate, bool environment_gate, bool profile_gate);

 private:
  struct Impl;
  BridgeConfig config_;
  Impl* impl_ = nullptr;
};

}  // namespace g1_box_push
