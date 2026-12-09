#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
# Shared build prerequisites for A5 images and CI; compiler selection stays local
# to tools/deepgemm/build.py rather than changing the framework's default.
# The host C++20 compiler is required even when the CANN HCC cross compiler is
# installed: the HCC toolchain is not a supported host compiler for the pinned
# DeepGEMM sources.
set -euo pipefail

# shellcheck source=/dev/null
source /etc/os-release
case "$ID" in
    ubuntu)
        apt-get update -y
        if [[ -z "${CXX:-}" ]] && ! command -v g++-14 >/dev/null && ! command -v g++-13 >/dev/null; then
            apt-get install -y --no-install-recommends software-properties-common gpg-agent
            add-apt-repository -y ppa:ubuntu-toolchain-r/test
            apt-get update -y
            apt-get install -y --no-install-recommends g++-13
        fi
        apt-get install -y --no-install-recommends libdw-dev
        ;;
    openEuler|openeuler)
        if [[ -n "${CXX:-}" ]]; then
            yum install -y elfutils-devel
        else
            yum install -y gcc-toolset-14-gcc-c++ gcc-toolset-14-libgcc elfutils-devel
        fi
        ;;
    *)
        echo "Unsupported DeepGEMM build distribution: $ID" >&2
        exit 1
        ;;
esac
