#include "g1_sdk2_bridge.hpp"

#include <cassert>
#include <iostream>

int main() {
  using namespace g1_box_push;
  assert(valid_joint_contract());
  assert(!output_gate(false, true, true));
  assert(!output_gate(true, false, true));
  assert(!output_gate(true, true, false));
  assert(output_gate(true, true, true));
  assert(official_lowcmd_slot_contract());
  OutputPreconditionInput ok;
  ok.has_state = ok.crc_valid = ok.finite = ok.joints_finite = ok.imu_finite = true;
  ok.joint_count = 29; ok.mode_machine = 5; ok.mode_pr = 0; ok.state_age_ms = 1;
  assert(hardware_output_preconditions_pass(ok, 5, 0, 200));
  auto failed = ok; failed.has_state = false; assert(!hardware_output_preconditions_pass(failed, 5, 0, 200));
  failed = ok; failed.crc_valid = false; assert(!hardware_output_preconditions_pass(failed, 5, 0, 200));
  failed = ok; failed.finite = false; assert(!hardware_output_preconditions_pass(failed, 5, 0, 200));
  failed = ok; failed.joints_finite = false; assert(!hardware_output_preconditions_pass(failed, 5, 0, 200));
  failed = ok; failed.imu_finite = false; assert(!hardware_output_preconditions_pass(failed, 5, 0, 200));
  failed = ok; failed.joint_count = 28; assert(!hardware_output_preconditions_pass(failed, 5, 0, 200));
  failed = ok; failed.mode_machine = 0; assert(!hardware_output_preconditions_pass(failed, 5, 0, 200));
  failed = ok; failed.mode_machine = 4; assert(!hardware_output_preconditions_pass(failed, 5, 0, 200));
  failed = ok; failed.mode_pr = 1; assert(!hardware_output_preconditions_pass(failed, 5, 0, 200));
  failed = ok; failed.state_age_ms = 201; assert(!hardware_output_preconditions_pass(failed, 5, 0, 200));
  BridgeConfig config;
  G1Sdk2Bridge bridge(config);
  LowCmdTarget target;
  target = bridge.build_low_cmd(target);
  assert(target.mode_machine == 0 && target.mode_pr == 0);
  assert(!bridge.hardware_output_preconditions_pass());
  assert(!bridge.initialize_output(true, true, true));
  assert(!bridge.publish_low_cmd(target, true, true, true));
  std::cout << "G1_SDK2_BRIDGE_SMOKE_PASS=YES\n";
  std::cout << "FRESH_LOWSTATE_OUTPUT_GATE_PASS=YES\n";
  std::cout << "LOWCMD_PUBLISHED=NO\n";
  std::cout << "MOTION_SERVICE_RELEASED=NO\n";
  return 0;
}
