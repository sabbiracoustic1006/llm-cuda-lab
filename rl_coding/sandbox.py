# Sandbox: run model-written Python code against unit tests, each program in its own subprocess.
# Limits per program: wall-clock timeout, CPU seconds, memory, output file size, no stdin,
# its own empty temp folder, and (when we run as root, as on Colab) the unprivileged user "nobody".
# Many programs run at the same time, one per CPU core.
import concurrent.futures
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid

WALL_S = 6                    # wall-clock limit per program
CPU_S = 2                     # CPU-time limit per program (MBPP tests take milliseconds)
MEM_BYTES = 2 * 1024 ** 3     # address-space limit
OUT_BYTES = 1024 ** 2         # stdout file limit (stops print floods)
WORKERS = 2 * (os.cpu_count() or 2)   # programs are short; 2 per core hides process start-up time

# The first lines lock the process down. Soft = hard limits, so the program cannot raise them.
HARNESS = '''import os, resource
resource.setrlimit(resource.RLIMIT_CPU, ({cpu}, {cpu}))
resource.setrlimit(resource.RLIMIT_AS, ({mem}, {mem}))
resource.setrlimit(resource.RLIMIT_FSIZE, ({out}, {out}))
if os.getuid() == 0:
    os.setgid(65534)
    os.setuid(65534)
del os, resource

{code}

{setup}

__tests = {tests!r}
__passed = 0
for __t in __tests:
    try:
        exec(__t, globals())
        __passed += 1
    except BaseException:
        pass
print()
print("{marker}", __passed)
'''


def extract_code(text):
    """The first ```python block. If the block is not closed (token cap), take the rest.
    If there is no block at all, the whole text."""
    m = re.search(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", text, re.S)
    if m:
        return m.group(1)
    m = re.search(r"```(?:python|py|Python)?[ \t]*\n(.*)", text, re.S)
    if m:
        return m.group(1)
    return text


def run_one(code, tests, setup=""):
    """Run one program. Returns the number of tests (asserts) that passed."""
    folder = tempfile.mkdtemp(prefix="sbx_")
    os.chmod(folder, 0o755)
    marker = "__RESULT_" + uuid.uuid4().hex          # secret: the program cannot fake the result line
    src = HARNESS.format(cpu=CPU_S, mem=MEM_BYTES, out=OUT_BYTES, code=code, setup=setup,
                         tests=list(tests), marker=marker)
    prog = os.path.join(folder, "prog.py")
    with open(prog, "w") as f:
        f.write(src)
    os.chmod(prog, 0o644)
    out_path = os.path.join(folder, "out.txt")
    env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    passed = 0
    try:
        with open(out_path, "w") as out:
            p = subprocess.Popen([sys.executable, "-I", prog], cwd=folder, env=env, stdin=subprocess.DEVNULL,
                                 stdout=out, stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                p.wait(timeout=WALL_S)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)      # kill the program and anything it started
                p.wait()
        with open(out_path, errors="replace") as f:
            for line in f.read()[-4096:].splitlines():
                if line.startswith(marker):
                    passed = int(line.split()[1])
    except Exception:
        passed = 0
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return passed


def score_one(text, problem):
    """Reward = fraction of the problem's asserts that pass. Also says if all passed."""
    tests = problem["test_list"]
    passed = run_one(extract_code(text), tests, problem.get("test_setup_code", "") or "")
    return passed / len(tests), passed == len(tests)


def score_many(texts, problems):
    """texts[i] is scored against problems[i], in parallel subprocesses. Returns (rewards, all_passed)."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(score_one, texts, problems))
    rewards = [r for r, _ in results]
    passed = [ok for _, ok in results]
    return rewards, passed


if __name__ == "__main__":
    prob = {"test_list": ["assert add(1, 2) == 3", "assert add(0, 0) == 0", "assert add(-1, 1) == 0"]}
    cases = {
        "correct": "```python\ndef add(a, b):\n    return a + b\n```",
        "wrong": "```python\ndef add(a, b):\n    return a - b\n```",
        "hard-coded one test": "```python\ndef add(a, b):\n    return 3\n```",
        "syntax error": "```python\ndef add(a, b)\n    return a + b\n```",
        "infinite loop": "```python\nwhile True:\n    pass\n```",
        "reads stdin": "```python\nx = input()\ndef add(a, b):\n    return a + b\n```",
        "fake result line": "```python\nprint('__RESULT_x 3')\ndef add(a, b):\n    return 0\n```",
        "eats memory": "```python\nx = [0] * (10 ** 10)\n```",
        "no code block": "def add(a, b):\n    return a + b",
    }
    import time
    t0 = time.time()
    rewards, passed = score_many(list(cases.values()), [prob] * len(cases))
    for name, r, ok in zip(cases, rewards, passed):
        print(f"{name:22s} reward={r:.2f} all_passed={ok}")
    print(f"{len(cases)} programs in {time.time() - t0:.1f} s with {WORKERS} workers")
