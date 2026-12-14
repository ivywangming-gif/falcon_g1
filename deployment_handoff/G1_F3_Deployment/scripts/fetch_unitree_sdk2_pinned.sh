#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${UNITREE_SDK2_DIR:-${ROOT}/vendor/unitree_sdk2}"
REPOSITORY="https://github.com/unitreerobotics/unitree_sdk2.git"
REVISION="aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1"

if [[ "${G1_F3_ALLOW_NETWORK_INSTALL:-0}" != "1" ]]; then
  echo "SDK2 fetch refused: set G1_F3_ALLOW_NETWORK_INSTALL=1 on a reviewed network or mirror." >&2
  echo "Expected revision: ${REVISION}" >&2
  exit 2
fi

if [[ -e "${DEST}/.git" ]]; then
  git -C "${DEST}" fetch --depth 1 origin "${REVISION}"
else
  mkdir -p "$(dirname "${DEST}")"
  git clone --filter=blob:none "${REPOSITORY}" "${DEST}"
fi
git -C "${DEST}" checkout --detach "${REVISION}"
echo "UNITREE_SDK2_FETCHED=YES"
echo "UNITREE_SDK2_DIR=${DEST}"
echo "UNITREE_SDK2_REVISION=$(git -C "${DEST}" rev-parse HEAD)"
