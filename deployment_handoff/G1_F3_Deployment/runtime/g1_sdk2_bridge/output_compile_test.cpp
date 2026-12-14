#include "g1_sdk2_bridge.hpp"

#include <array>

int main() {
  // Link-checks the LowCmd-capable translation unit without initializing DDS,
  // creating a publisher, querying/releasing motion service, or writing data.
  g1_box_push::BridgeConfig config;
  g1_box_push::G1Sdk2Bridge bridge(config);
  g1_box_push::LowCmdTarget target;
  const auto prepared = bridge.build_low_cmd(target);
  return prepared.mode_machine == 0 && prepared.mode_pr == 0 &&
                 !g1_box_push::output_gate(false, false, false)
             ? 0
             : 1;
}
