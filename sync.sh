#!/bin/zsh
# Copy the code of this folder to a Colab session (default name: llm), into /content/lab.
# Use:  ./sync.sh [session]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
TMP="${TMPDIR:-/tmp}"
SESSION="${1:-llm}"
tar czf "$TMP/lab.tgz" -C "$HERE" --exclude results --exclude build --exclude '*.log' --exclude .git --exclude rl_coding .
colab upload -s "$SESSION" "$TMP/lab.tgz" /content/lab.tgz 2>&1 | grep -v "new version\|colab update\|silence\|uv tool" | tail -1
echo 'import subprocess; print(subprocess.run("mkdir -p /content/lab/logs /content/lab/results && tar xzf /content/lab.tgz -C /content/lab && ls /content/lab", shell=True, capture_output=True, text=True).stdout)' > "$TMP/lab_untar.py"
colab exec -s "$SESSION" -f "$TMP/lab_untar.py" 2>&1 | grep -v "new version\|colab update\|silence\|uv tool" | tail -3
