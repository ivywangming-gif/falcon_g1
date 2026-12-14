#include "g1_sdk2_bridge.hpp"
#include "ipc_protocol.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {
bool read_exact(std::istream& input, std::uint8_t* data, std::size_t size) {
  input.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(size));
  return input.good() && static_cast<std::size_t>(input.gcount()) == size;
}

bool authorized_environment() {
  const char* value = std::getenv("G1_ENABLE_LOW_LEVEL_OUTPUT");
  return value != nullptr && std::strcmp(value, "EXPLICITLY_AUTHORIZED") == 0;
}
}

int main(int argc, char** argv) {
  bool live_readonly = false;
  bool strict_readonly = false;
  bool cli_output = false;
  bool profile_output = false;
  g1_box_push::BridgeConfig config;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--live-readonly") live_readonly = true;
    else if (arg == "--readonly") { live_readonly = true; strict_readonly = true; }
    else if (arg == "--enable-hardware-output") cli_output = true;
    else if (arg == "--profile-authorized") profile_output = true;
    else if (arg == "--interface" && i + 1 < argc) config.network_interface = argv[++i];
    else if (arg == "--domain" && i + 1 < argc) config.dds_domain = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    else if (arg == "--help") {
      std::cerr << "g1_sdk2_bridge_stdio [--live-readonly|--readonly] [--interface IFACE] [--domain N]\n";
      return 0;
    } else {
      std::cerr << "unknown argument: " << arg << "\n";
      return 2;
    }
  }

  if (!live_readonly) {
    std::cout << "G1_SDK2_BRIDGE_STDIO_READY=YES\nLOWCMD_PUBLISHED=NO\nMOTION_SERVICE_RELEASED=NO\n";
    return 0;
  }

  g1_box_push::G1Sdk2Bridge bridge(config);
  if (!bridge.initialize_read_only()) {
    std::cerr << "read-only SDK2 initialization failed\n";
    return 3;
  }

  const bool environment_output = authorized_environment();
  std::atomic<bool> running{true};
  std::thread command_reader;
  if (!strict_readonly) command_reader = std::thread([&]() {
    while (running.load()) {
      std::uint8_t header[16]{};
      if (!read_exact(std::cin, header, sizeof(header))) break;
      const std::uint32_t payload_bytes = static_cast<std::uint32_t>(header[12]) |
          (static_cast<std::uint32_t>(header[13]) << 8) | (static_cast<std::uint32_t>(header[14]) << 16) |
          (static_cast<std::uint32_t>(header[15]) << 24);
      // The command wire contract is fixed-size.  Reject malformed lengths
      // before allocating based on untrusted stdin data.
      if (payload_bytes != g1_box_push::sdk2_ipc::kCommandPayloadBytes) break;
      std::vector<std::uint8_t> frame(sizeof(header) + payload_bytes);
      std::memcpy(frame.data(), header, sizeof(header));
      if (!read_exact(std::cin, frame.data() + sizeof(header), payload_bytes)) break;
      g1_box_push::LowCmdTarget target;
      if (!g1_box_push::sdk2_ipc::decode_command(frame.data(), frame.size(), &target)) continue;
      // This code path is compiled only in an explicitly authorized build and
      // still requires all runtime gates.  Default package builds never call it.
      bridge.publish_low_cmd(target, cli_output, environment_output, profile_output);
    }
    running.store(false);
  });

  while (running.load()) {
    if (bridge.has_state()) {
      const auto frame = g1_box_push::sdk2_ipc::encode_state(bridge.latest_state());
      std::cout.write(reinterpret_cast<const char*>(frame.data()), static_cast<std::streamsize>(frame.size()));
      std::cout.flush();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  if (command_reader.joinable()) command_reader.join();
  return 0;
}
