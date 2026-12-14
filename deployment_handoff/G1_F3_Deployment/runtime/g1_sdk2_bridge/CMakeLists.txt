cmake_minimum_required(VERSION 3.16)
project(g1_box_push_sdk2_bridge LANGUAGES CXX)

option(G1_USE_UNITREE_SDK2 "Build the DDS path against an installed official unitree_sdk2" OFF)
option(G1_ENABLE_LOWCMD_PUBLISH "Compile LowCmd publication; OFF for this package" OFF)
set(UNITREE_SDK2_ROOT "" CACHE PATH "Official unitree_sdk2 installation prefix")

add_library(g1_sdk2_bridge STATIC g1_sdk2_bridge.cpp ipc_protocol.cpp)
target_include_directories(g1_sdk2_bridge PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(g1_sdk2_bridge PUBLIC cxx_std_17)
target_compile_definitions(g1_sdk2_bridge PRIVATE
  $<$<BOOL:${G1_USE_UNITREE_SDK2}>:G1_USE_UNITREE_SDK2>
  $<$<BOOL:${G1_ENABLE_LOWCMD_PUBLISH}>:G1_ENABLE_LOWCMD_PUBLISH>)

if(G1_USE_UNITREE_SDK2)
  if(NOT UNITREE_SDK2_ROOT)
    message(FATAL_ERROR "UNITREE_SDK2_ROOT is required for the official SDK2 build")
  endif()
  list(APPEND CMAKE_PREFIX_PATH "${UNITREE_SDK2_ROOT}")
  find_package(unitree_sdk2 CONFIG REQUIRED)
  target_include_directories(g1_sdk2_bridge PRIVATE ${UNITREE_SDK2_ROOT}/include)
  target_link_libraries(g1_sdk2_bridge PRIVATE unitree_sdk2)
endif()

add_executable(g1_sdk2_bridge_smoke smoke_test.cpp)
target_link_libraries(g1_sdk2_bridge_smoke PRIVATE g1_sdk2_bridge)

# This target is built with G1_ENABLE_LOWCMD_PUBLISH=ON in the official SDK2
# gate.  It proves the LowCmd construction/publish translation unit links, but
# the executable intentionally calls only the pure command-builder path.
add_executable(g1_sdk2_bridge_output_compile output_compile_test.cpp)
target_link_libraries(g1_sdk2_bridge_output_compile PRIVATE g1_sdk2_bridge)

add_executable(g1_sdk2_ipc_roundtrip ipc_roundtrip_test.cpp)
target_link_libraries(g1_sdk2_ipc_roundtrip PRIVATE g1_sdk2_bridge)

add_executable(g1_sdk2_bridge_stdio stdio_bridge_main.cpp)
target_link_libraries(g1_sdk2_bridge_stdio PRIVATE g1_sdk2_bridge)
