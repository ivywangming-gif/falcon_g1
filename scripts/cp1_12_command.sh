#!/usr/bin/env bash
set -Eeuo pipefail
RUN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$RUN_ROOT/driver.sh"
