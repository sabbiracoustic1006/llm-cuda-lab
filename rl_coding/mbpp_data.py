# MBPP (Mostly Basic Python Problems): 974 short tasks, each with a text and 3 assert tests.
# RL prompts: train + validation + prompt splits (474 tasks, ids 1-10 and 511-974).
# Held-out eval: the test split (500 tasks, ids 11-510). Training never sees these.
import subprocess
import sys

try:
    import datasets
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
    import datasets


def load_mbpp():
    ds = datasets.load_dataset("google-research-datasets/mbpp", "full")
    train = list(ds["train"]) + list(ds["validation"]) + list(ds["prompt"])
    test = list(ds["test"])
    train_ids = set(p["task_id"] for p in train)
    test_ids = set(p["task_id"] for p in test)
    assert not (train_ids & test_ids)                     # no overlap between RL prompts and eval
    return train, test


def user_message(problem):
    """The task text plus ONE of the 3 tests (it shows the function name and how it is called).
    The reward uses all 3 tests, so hard-coding the visible test earns only 1/3."""
    return (f"Write a Python function for this task:\n{problem['text']}\n\n"
            f"Your code must pass this test:\n{problem['test_list'][0]}\n\n"
            "Reply with only the code, in one ```python block.")


def make_prompt(tok, problem):
    msgs = [{"role": "user", "content": user_message(problem)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
