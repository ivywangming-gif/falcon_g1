#include "ipc_protocol.hpp"

#include <cstring>

namespace g1_box_push::sdk2_ipc {
namespace {

constexpr std::uint8_t kMagic[4] = {'G', '1', 'S', '2'};
constexpr std::size_t kHeaderBytes = 16;

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  out.push_back(static_cast<std::uint8_t>(value & 0xffu));
  out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xffu));
  out.push_back(static_cast<std::uint8_t>((value >> 16) & 0xffu));
  out.push_back(static_cast<std::uint8_t>((value >> 24) & 0xffu));
}

std::uint32_t get_u32(const std::uint8_t* data) {
  return static_cast<std::uint32_t>(data[0]) |
         (static_cast<std::uint32_t>(data[1]) << 8) |
         (static_cast<std::uint32_t>(data[2]) << 16) |
         (static_cast<std::uint32_t>(data[3]) << 24);
}

void put_f32(std::vector<std::uint8_t>& out, float value) {
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  put_u32(out, bits);
}

float get_f32(const std::uint8_t* data) {
  const std::uint32_t bits = get_u32(data);
  float value = 0.0F;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

void header(std::vector<std::uint8_t>& out, std::uint32_t message, std::uint32_t payload_bytes) {
  out.insert(out.end(), std::begin(kMagic), std::end(kMagic));
  put_u32(out, kProtocolVersion);
  put_u32(out, message);
  put_u32(out, payload_bytes);
}

bool valid_header(const std::uint8_t* data, std::size_t size, std::uint32_t message, std::uint32_t payload_bytes) {
  return data != nullptr && size == kHeaderBytes + payload_bytes &&
         std::memcmp(data, kMagic, sizeof(kMagic)) == 0 && get_u32(data + 4) == kProtocolVersion &&
         get_u32(data + 8) == message && get_u32(data + 12) == payload_bytes;
}

template <std::size_t N>
void put_array(std::vector<std::uint8_t>& out, const std::array<float, N>& values) {
  for (const float value : values) put_f32(out, value);
}

template <std::size_t N>
bool get_array(const std::uint8_t* data, std::size_t* offset, std::array<float, N>* values) {
  if (*offset + 4 * N > kHeaderBytes + kStatePayloadBytes + kCommandPayloadBytes) return false;
  for (float& value : *values) {
    value = get_f32(data + *offset);
    *offset += 4;
  }
  return true;
}

}  // namespace

std::vector<std::uint8_t> encode_state(const LowStateSnapshot& state) {
  std::vector<std::uint8_t> out;
  out.reserve(kHeaderBytes + kStatePayloadBytes);
  header(out, kStateMessage, kStatePayloadBytes);
  put_array(out, state.q); put_array(out, state.dq); put_array(out, state.tau_est);
  put_array(out, state.imu_quaternion_wxyz); put_array(out, state.imu_gyroscope);
  put_array(out, state.imu_accelerometer); put_array(out, state.imu_rpy);
  put_u32(out, state.tick_ms);
  out.push_back(state.mode_machine); out.push_back(state.mode_pr);
  out.push_back(state.crc_valid ? 1 : 0); out.push_back(state.finite ? 1 : 0);
  return out;
}

std::vector<std::uint8_t> encode_command(const LowCmdTarget& command) {
  std::vector<std::uint8_t> out;
  out.reserve(kHeaderBytes + kCommandPayloadBytes);
  header(out, kCommandMessage, kCommandPayloadBytes);
  put_array(out, command.q); put_array(out, command.dq); put_array(out, command.kp);
  put_array(out, command.kd); put_array(out, command.tau);
  out.push_back(command.mode_machine); out.push_back(command.mode_pr);
  return out;
}

bool decode_state(const std::uint8_t* data, std::size_t size, LowStateSnapshot* state) {
  if (state == nullptr || !valid_header(data, size, kStateMessage, kStatePayloadBytes)) return false;
  std::size_t offset = kHeaderBytes;
  if (!get_array(data, &offset, &state->q) || !get_array(data, &offset, &state->dq) || !get_array(data, &offset, &state->tau_est) ||
      !get_array(data, &offset, &state->imu_quaternion_wxyz) || !get_array(data, &offset, &state->imu_gyroscope) ||
      !get_array(data, &offset, &state->imu_accelerometer) || !get_array(data, &offset, &state->imu_rpy)) return false;
  state->tick_ms = get_u32(data + offset); offset += 4;
  state->mode_machine = data[offset++]; state->mode_pr = data[offset++];
  state->crc_valid = data[offset++] != 0; state->finite = data[offset++] != 0;
  return offset == size;
}

bool decode_command(const std::uint8_t* data, std::size_t size, LowCmdTarget* command) {
  if (command == nullptr || !valid_header(data, size, kCommandMessage, kCommandPayloadBytes)) return false;
  std::size_t offset = kHeaderBytes;
  if (!get_array(data, &offset, &command->q) || !get_array(data, &offset, &command->dq) || !get_array(data, &offset, &command->kp) ||
      !get_array(data, &offset, &command->kd) || !get_array(data, &offset, &command->tau)) return false;
  command->mode_machine = data[offset++]; command->mode_pr = data[offset++];
  return offset == size;
}

}  // namespace g1_box_push::sdk2_ipc
