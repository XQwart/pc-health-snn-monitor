#!/usr/bin/env bash
# The experiment branch lacks the monitor backend. Export its pinned version
# from the merged Docker Compose branch without switching the working tree.
set -euo pipefail
cd "$(dirname "$0")/../.."
monitor=903cd1fe6486ae79b8238745204169ba96c821be
target=build/joint-demo
mkdir -p "$target"
git archive "$monitor" backend/app frontend | tar -xf - -C "$target"
patch --batch -s -d "$target" -p1 < tools/joint_demo/monitor.patch
if [[ ${1:-} == --prepare-only ]]; then exit 0; fi
docker compose -f compose.joint.yaml up -d --wait --wait-timeout 45
echo "Joint Gain · http://127.0.0.1:8000/"
