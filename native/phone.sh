#!/usr/bin/env bash
set -euo pipefail
target=phone
arch=v79
processes=1
domains=3
qos=pm
connection=("${ADB:-adb}" -s "${1:?pass the adb serial}" shell -T)
shift
source "$(dirname "$0")/run.sh"
