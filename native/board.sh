#!/usr/bin/env bash
set -euo pipefail
target=board
arch=v73
processes=2
domains=3,4
qos=
connection=(ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=yes -o UpdateHostKeys=no)
if [[ -n ${SSH_KNOWN_HOSTS:-} ]]; then
    connection+=(-o "UserKnownHostsFile=$SSH_KNOWN_HOSTS")
fi
connection+=(-- "${1:?pass the SSH destination}")
shift
source "$(dirname "$0")/run.sh"
