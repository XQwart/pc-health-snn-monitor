#!/usr/bin/env bash
set -euo pipefail

SOURCE="${BASH_SOURCE[0]}"
if [[ "$SOURCE" != /* ]]; then SOURCE="$PWD/$SOURCE"; fi
HERE="$(cd "$(dirname "$SOURCE")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"

KNP_SOURCE_ROOT="${KNP_SOURCE_ROOT:-/tmp/opencode/knp-rt}"
BOOST_INCLUDE="${BOOST_INCLUDE:-/tmp/opencode/boost-root/usr/include}"
RUNTIME_LIB_DIR="${KNP_RUNTIME_LIB_DIR:-$ROOT/docker/runtime/bin}"
EXTRA_LIB_DIR="${KNP_EXTRA_LIB_DIR:-/home/gintoki/.gemini/antigravity/brain/926d0167-6ec0-4c31-9f53-50bc11c57b6c/scratch/apt_libs/rootfs/usr/lib/x86_64-linux-gnu}"
OUT="${KNP_NATIVE_OUT:-$ROOT/build/native/knp_native_runner}"
SPDLOG_INCLUDE="${SPDLOG_INCLUDE:-/home/gintoki/.local/share/Trash/files/knp/knp-platform/build/_deps/cache/spdlog/d7e5/include}"

if [[ ! -d "$KNP_SOURCE_ROOT/knp" ]]; then
  echo "KNP source tree not found at $KNP_SOURCE_ROOT (set KNP_SOURCE_ROOT)" >&2
  exit 1
fi
if [[ ! -d "$BOOST_INCLUDE/boost" ]]; then
  echo "Boost headers not found at $BOOST_INCLUDE (set BOOST_INCLUDE)" >&2
  exit 1
fi

INCLUDES=(
  -I "$KNP_SOURCE_ROOT/knp/core-library/include"
  -I "$KNP_SOURCE_ROOT/knp/base-framework/include"
  -I "$KNP_SOURCE_ROOT/knp/neuron-traits-library/include"
  -I "$KNP_SOURCE_ROOT/knp/synapse-traits-library/include"
  -I "$KNP_SOURCE_ROOT/knp/meta-library/include"
  -I "$KNP_SOURCE_ROOT/knp/backends/cpu/cpu-library/include"
  -I "$KNP_SOURCE_ROOT/knp/backends/cpu/cpu-single-threaded-backend/include"
  -I "$KNP_SOURCE_ROOT/knp/backends/cpu/cpu-devices/include"
  -I "$BOOST_INCLUDE"
)
if [[ -d "$SPDLOG_INCLUDE" ]]; then
  INCLUDES+=(-I "$SPDLOG_INCLUDE")
fi

LIB_FLAGS=(
  -L "$RUNTIME_LIB_DIR"
  -Wl,-rpath,"$RUNTIME_LIB_DIR"
)
if [[ -d "$EXTRA_LIB_DIR" ]]; then
  LIB_FLAGS+=(-L "$EXTRA_LIB_DIR" -Wl,-rpath,"$EXTRA_LIB_DIR")
fi

mkdir -p "$(dirname "$OUT")"
g++ -std=c++17 -O2 -pthread \
  "${INCLUDES[@]}" \
  "$HERE/knp_native_runner.cpp" \
  "${LIB_FLAGS[@]}" \
  -lknp-base-framework-core \
  -o "$OUT"
echo "built $OUT"
