#!/usr/bin/env bash
set -euo pipefail
target=phone
arch=v79
connection=("${ADB:-adb}" -s "${1:?pass the adb serial}" shell -T)
shift
source "$(dirname "$0")/run.sh"
