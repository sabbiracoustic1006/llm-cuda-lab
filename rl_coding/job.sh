#!/bin/zsh
# job.sh start NAME "command"   -> start a long job in the Colab session "rl" (log: /content/rl/logs/NAME.log)
# job.sh tail NAME [chars]      -> show the end of the log, whether the job still runs, GPU memory
# job.sh run FILE.py            -> run a short local Python file inside the session
T="${TMPDIR:-/tmp}/rl-lab"
mkdir -p "$T"
F=$T/job_$$.py
if [ "$1" = "start" ]; then
  echo "import subprocess; subprocess.Popen('cd /content/rl && nohup $3 > logs/$2.log 2>&1 &', shell=True); print('started $2')" > $F
elif [ "$1" = "tail" ]; then
  echo "import subprocess; t=open('/content/rl/logs/$2.log', errors='replace').read(); print(t[-${3:-1500}:]); print('RUNNING:', subprocess.run('pgrep -f \"rl/|train_grpo|eval_mbpp|python -u\" -a | grep -v pgrep | wc -l', shell=True, capture_output=True, text=True).stdout.strip(), '| GPU:', subprocess.run('nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip())" > $F
else
  cp "$2" $F
fi
colab exec -s rl -f $F --timeout 60 2>&1 | grep -v "new version\|colab update\|silence\|uv tool"
rm -f "${F:?}"
