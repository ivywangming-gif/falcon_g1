#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${G1_SDK2_BUILD_DIR:-${ROOT}/build/sdk2_readonly}"
SDK_ROOT="${UNITREE_SDK2_ROOT:-}"
SDK_SOURCE_DIR="${UNITREE_SDK2_SOURCE_DIR:-}"

cmake_args=(
  -S "${ROOT}/runtime/g1_sdk2_bridge"
  -B "${BUILD_DIR}"
  -DCMAKE_BUILD_TYPE=Release
  -DG1_ENABLE_LOWCMD_PUBLISH=OFF
)
if [[ -n "${SDK_ROOT}" ]]; then
  cmake_args+=("-DG1_USE_UNITREE_SDK2=ON" "-DUNITREE_SDK2_ROOT=${SDK_ROOT}")
else
  cmake_args+=("-DG1_USE_UNITREE_SDK2=OFF")
fi

cmake "${cmake_args[@]}"
cmake --build "${BUILD_DIR}" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
"${BUILD_DIR}/g1_sdk2_bridge_smoke"
"${BUILD_DIR}/g1_sdk2_ipc_roundtrip"
"${BUILD_DIR}/g1_sdk2_bridge_output_compile"
echo "SDK2_READONLY_BUILD=PASS"
echo "LOWCMD_PUBLISHED=NO"
echo "MOTION_SERVICE_RELEASED=NO"
if [[ -z "${SDK_ROOT}" ]]; then
  echo "SDK2_OFFICIAL_DDS_BUILD=NOT_RUN"
  echo "SDK2_DDS_BINDING=NOT_BUILT_EXTERNAL_SDK"
else
  official_library="$(find "${SDK_ROOT}" -type f \( \
    -name 'libunitree_sdk2.a' -o \
    -name 'libunitree_sdk2.so' \
  \) -print -quit 2>/dev/null || true)"
  if [[ -z "${official_library}" ]]; then
    echo "SDK2_OFFICIAL_DDS_BUILD=FAIL_MISSING_OFFICIAL_LIBRARY" >&2
    exit 3
  fi
  revision="${UNITREE_SDK2_REVISION:-UNKNOWN_EXTERNAL_REVISION}"
  if [[ -n "${SDK_SOURCE_DIR}" && -d "${SDK_SOURCE_DIR}/.git" ]]; then
    revision="$(git -C "${SDK_SOURCE_DIR}" rev-parse HEAD)"
  fi
  echo "SDK2_OFFICIAL_DDS_BUILD=PASS"
  echo "SDK2_DDS_BINDING=COMPILED_AGAINST_EXTERNAL_OFFICIAL_SDK"
  echo "UNITREE_SDK2_SOURCE_REVISION=${revision}"
  echo "UNITREE_SDK2_INSTALL_PREFIX=${SDK_ROOT}"
  echo "UNITREE_SDK2_LIBRARY=${official_library}"
fi
