#!/bin/zsh
# Copy the code of rl_coding/ to the Colab session "rl" (folder /content/rl).
set -e
T="${TMPDIR:-/tmp}/rl-lab"
mkdir -p "$T"
cd "$(dirname "$0")"
tar czf $T/rl.tgz --exclude results --exclude build --exclude ckpt --exclude '*.log' --exclude __pycache__ .
colab upload -s rl $T/rl.tgz /content/rl.tgz 2>&1 | grep -v "new version\|colab update\|silence\|uv tool" | tail -1
echo 'import subprocess; print(subprocess.run("mkdir -p /content/rl/logs /content/rl/results && tar xzf /content/rl.tgz -C /content/rl && ls /content/rl", shell=True, capture_output=True, text=True).stdout)' > $T/untar.py
colab exec -s rl -f $T/untar.py 2>&1 | grep -v "new version\|colab update\|silence\|uv tool" | tail -3
