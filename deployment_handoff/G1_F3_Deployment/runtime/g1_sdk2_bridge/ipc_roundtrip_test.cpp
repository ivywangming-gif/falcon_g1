#include "ipc_protocol.hpp"

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace {
std::string hex(const std::vector<std::uint8_t>& bytes) {
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (const auto byte : bytes) out << std::setw(2) << static_cast<unsigned int>(byte);
  return out.str();
}
bool parse_hex(const std::string& text, std::vector<std::uint8_t>* bytes) {
  if (text.size() % 2 != 0) return false;
  bytes->clear(); bytes->reserve(text.size() / 2);
  for (std::size_t i = 0; i < text.size(); i += 2) {
    unsigned int value = 0;
    std::istringstream input(text.substr(i, 2));
    input >> std::hex >> value;
    if (input.fail()) return false;
    bytes->push_back(static_cast<std::uint8_t>(value));
  }
  return true;
}
}

int main(int argc, char** argv) {
  using namespace g1_box_push;
  using namespace g1_box_push::sdk2_ipc;
  if (argc == 3 && (std::string(argv[1]) == "--decode-state" || std::string(argv[1]) == "--decode-command")) {
    std::vector<std::uint8_t> bytes;
    if (!parse_hex(argv[2], &bytes)) return 2;
    if (std::string(argv[1]) == "--decode-state") {
      LowStateSnapshot state;
      if (!decode_state(bytes.data(), bytes.size(), &state)) return 3;
      std::cout << "STATE q0=" << state.q[0] << " tick=" << state.tick_ms << " crc=" << state.crc_valid << " finite=" << state.finite << "\n";
    } else {
      LowCmdTarget command;
      if (!decode_command(bytes.data(), bytes.size(), &command)) return 4;
      std::cout << "COMMAND q0=" << command.q[0] << " q28=" << command.q[28] << " dq28=" << command.dq[28] << " kp0=" << command.kp[0] << " kp28=" << command.kp[28] << " kd28=" << command.kd[28] << " tau28=" << command.tau[28] << " mode=" << static_cast<unsigned int>(command.mode_machine) << "\n";
    }
    return 0;
  }
  LowStateSnapshot state;
  state.q[0] = 0.125F; state.dq[1] = -0.25F; state.imu_quaternion_wxyz = {1.0F, 0.0F, 0.0F, 0.0F};
  state.imu_gyroscope[2] = 0.75F; state.tick_ms = 4242; state.mode_machine = 5; state.mode_pr = 0; state.crc_valid = true; state.finite = true;
  LowCmdTarget command;
  command.q[0] = 0.333F; command.kp[0] = 40.0F; command.kd[0] = 1.5F; command.mode_machine = 5; command.mode_pr = 0;
  const auto state_frame = encode_state(state), command_frame = encode_command(command);
  LowStateSnapshot decoded_state; LowCmdTarget decoded_command;
  if (!decode_state(state_frame.data(), state_frame.size(), &decoded_state) || !decode_command(command_frame.data(), command_frame.size(), &decoded_command)) return 5;
  if (decoded_state.q[0] != state.q[0] || decoded_state.tick_ms != state.tick_ms || decoded_command.q[0] != command.q[0]) return 6;
  std::cout << "STATE_FRAME=" << hex(state_frame) << "\nCOMMAND_FRAME=" << hex(command_frame) << "\n";
  return 0;
}
