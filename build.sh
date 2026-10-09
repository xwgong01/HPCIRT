#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
build_dir="$root_dir/build"
cmake_args=()
if [[ -n "${CMAKE_ARGS:-}" ]]; then
    read -r -a cmake_args <<< "$CMAKE_ARGS"
fi

cmake -S "$root_dir" -B "$build_dir" "${cmake_args[@]}"
cmake --build "$build_dir"
ctest --test-dir "$build_dir" --output-on-failure
