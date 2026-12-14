#pragma once

#include "g1_sdk2_bridge.hpp"

#include <cstdint>
#include <vector>

namespace g1_box_push::sdk2_ipc {

constexpr std::uint32_t kProtocolVersion = 1;
constexpr std::uint32_t kStateMessage = 1;
constexpr std::uint32_t kCommandMessage = 2;
constexpr std::size_t kStatePayloadBytes = 408;
constexpr std::size_t kCommandPayloadBytes = 582;

std::vector<std::uint8_t> encode_state(const LowStateSnapshot& state);
std::vector<std::uint8_t> encode_command(const LowCmdTarget& command);
bool decode_state(const std::uint8_t* data, std::size_t size, LowStateSnapshot* state);
bool decode_command(const std::uint8_t* data, std::size_t size, LowCmdTarget* command);

}  // namespace g1_box_push::sdk2_ipc
