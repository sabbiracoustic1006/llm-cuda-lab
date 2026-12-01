#!/bin/zsh
# job.sh start NAME "command"   -> start a long job in the Colab session (log: /content/lab/logs/NAME.log)
# job.sh tail NAME [chars]      -> show the end of the log and whether the job still runs
# The session name comes from $SESSION (default: llm).
S="${SESSION:-llm}"
F="${TMPDIR:-/tmp}/lab_job_$$.py"
if [ "$1" = "start" ]; then
  echo "import subprocess; subprocess.Popen('cd /content/lab && nohup $3 > logs/$2.log 2>&1 &', shell=True); print('started $2')" > "$F"
else
  echo "import subprocess; t=open('/content/lab/logs/$2.log', errors='replace').read(); print(t[-${3:-1500}:]); print('RUNNING:', subprocess.run('pgrep -f \"python\" | wc -l', shell=True, capture_output=True, text=True).stdout.strip(), '| GPU:', subprocess.run('nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip())" > "$F"
fi
colab exec -s "$S" -f "$F" --timeout 60 2>&1 | grep -v "new version\|colab update\|silence\|uv tool"
rm -f "${F:?}"
