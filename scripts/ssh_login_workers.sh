#!/usr/bin/env bash
# Log in to every worker host once, typing the password at each prompt (press
# Enter to skip a host). The connections stay open for 4 hours and `stamp workers
# start|status|stop` reuses them without a password. Run this on the machine you
# run stamp from.
#
#     bash scripts/ssh_login_workers.sh configs/preprocessing_tests/2_pen.yaml
set -u
config=${1:?usage: ssh_login_workers.sh CONFIG.yaml}
python - "$config" <<'PY' | while read -r host; do
import sys, yaml
print(*yaml.safe_load(open(sys.argv[1]))["pipeline"]["workers"]["hosts"], sep="\n")
PY
    echo "== $host"
    ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new \
        -o NumberOfPasswordPrompts=1 -o ControlMaster=auto \
        -o ControlPath=/tmp/stamp-ssh-%C -o ControlPersist=4h \
        "$host" true </dev/tty || echo "   failed: $host"
done
