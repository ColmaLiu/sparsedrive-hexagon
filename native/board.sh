#!/usr/bin/env bash
set -euo pipefail
target=board
arch=v73
connection=(ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=yes -o UpdateHostKeys=no)
if [[ -n ${SSH_KNOWN_HOSTS:-} ]]; then
    connection+=(-o "UserKnownHostsFile=$SSH_KNOWN_HOSTS")
fi
connection+=(-- "${1:?pass the SSH destination}")
shift
# A package check or a six-order comparison stages the board payload once.
case ${4:-tilelang} in
    custom-check|idle|busy) source "$(dirname "$0")/qnn/compare.sh" ;;
    *) source "$(dirname "$0")/run.sh" ;;
esac
