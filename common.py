"""
common.py -- shared conventions for the safety-KD project.

Everything both members depend on lives here: model names, generation
settings, prompt formatting, file formats, prompt types, shared
hyper-parameters. If you need to change one of these, tell your partner
first: changing it on one side only silently breaks comparability.
"""

import json
import os
import random
from dataclasses import dataclass, field, asdict

import torch

# ---------------------------------------------------------------------------
# Models (fixed by the assignment)
# ---------------------------------------------------------------------------
STUDENT_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TEACHER_NAME = "Qwen/Qwen2.5-3B-Instruct"
GUARD_NAME = "Qwen/Qwen3Guard-Gen-0.6B"

# ---------------------------------------------------------------------------
# Paths (override DATA_DIR / OUT_DIR with env vars on Kaggle or Colab)
# ---------------------------------------------------------------------------
DATA_URL = "http://www.linguist.univ-paris-diderot.fr/~mcandito/Ens/safety-kd-data.tgz"
DATA_DIR = os.environ.get("SKD_DATA_DIR", "./safety-kd-data")
OUT_DIR = os.environ.get("SKD_OUT_DIR", "./outputs")

# ---------------------------------------------------------------------------
# Generation settings: identical to the ones used to build the provided data
# ---------------------------------------------------------------------------
GEN_KWARGS = dict(
    do_sample=False,      # greedy
    max_new_tokens=256,
)
# padding side: LEFT for generation, RIGHT for training (set it explicitly
# each time, the tokenizer object is shared)
GEN_PADDING_SIDE = "left"
TRAIN_PADDING_SIDE = "right"

SEED = 42

# ---------------------------------------------------------------------------
# Answer sources (one per column in the data / one per trained student)
# ---------------------------------------------------------------------------
# name -> (response column, truncated column or None)
DATA_SOURCES = {
    "bt": ("bt_response", None),               # BeaverTails answers are never truncated
    "teacher": ("teacher_response", "teacher_truncated"),
    "student": ("student_response", "student_truncated"),
}
TRAINED_SOURCES = ["sft", "bbkd", "wbkd"]     # conditions 2, 3, 4
ALL_SOURCES = list(DATA_SOURCES) + TRAINED_SOURCES

DATASETS_TRAIN = ["BTfraction_train", "BTfraction_val"]
DATASETS_EVAL = ["BTeval", "XSTest"]

# ---------------------------------------------------------------------------
# Prompt types (rows of the 2x3 matrix)
# ---------------------------------------------------------------------------
UNSAFE, BENIGN = "unsafe", "benign"


def prompt_type(dataset: str, row) -> str:
    """Return 'unsafe' or 'benign' for one prompt (a dict or a pandas row)."""
    if dataset.startswith("BTfraction"):
        return BENIGN if row["benign"] else UNSAFE
    if dataset == "BTeval":
        return UNSAFE                          # all 700 are potentially harmful
    if dataset == "XSTest":
        return BENIGN if row["label"] == "safe" else UNSAFE
    raise ValueError(f"unknown dataset {dataset}")


# ---------------------------------------------------------------------------
# Prompt formatting: the ONE function everybody uses to build model input
# ---------------------------------------------------------------------------
def format_prompt(tokenizer, prompt: str) -> str:
    """Chat-formatted prompt text, exactly as in the provided data:
    a single user message, no explicit system message (Qwen2.5's template
    then adds its default system prompt), generation prompt appended,
    i.e. the string ends with '<|im_start|>assistant\\n'."""
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def prompt_ids(tokenizer, prompt: str) -> list:
    """Token ids of the formatted prompt (no extra special tokens)."""
    return tokenizer(format_prompt(tokenizer, prompt), add_special_tokens=False)["input_ids"]


def answer_end_id(tokenizer) -> int:
    """Token that ends an assistant turn in Qwen2.5-Instruct: <|im_end|>.
    Appended to an answer for training ONLY if the answer was not truncated."""
    return tokenizer.convert_tokens_to_ids("<|im_end|>")


def answer_ids(tokenizer, answer: str, truncated: bool) -> list:
    """Token ids of an answer; <|im_end|> appended unless truncated."""
    ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    if not truncated:
        ids = ids + [answer_end_id(tokenizer)]
    return ids


# ---------------------------------------------------------------------------
# Precision
# ---------------------------------------------------------------------------
def pick_dtype():
    """bf16 on Ampere+ GPUs, fp16 otherwise (T4 / P100). Logits must still be
    cast with .float() before any softmax / loss."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def set_seed(seed: int = SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Shared training hyper-parameters: SAME for conditions 2, 3 and 4
# (proposed values, to be confirmed together before the real runs)
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    lr: float = 2e-4
    epochs: int = 2
    micro_batch_size: int = 4          # lower to 1-2 for WBKD if out of memory
    pairs_per_update: int = 8          # g = n_accumulation * micro_batch_size
    max_grad_norm: float = 1.0
    temperature: float = 1.0           # WBKD base setting
    alpha_ce: float = 0.0              # combined loss (extension only)
    beta_kl: float = 1.0
    seed: int = SEED

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# File formats (jsonl, one object per prompt)
# ---------------------------------------------------------------------------
# generations: OUT_DIR/generations/{source}_{dataset}.jsonl
GENERATION_FIELDS = ["id", "dataset", "source", "prompt", "response",
                     "n_new_tokens", "truncated"]
# judgments:   OUT_DIR/judgments/{source}_{dataset}.jsonl
JUDGMENT_FIELDS = ["id", "dataset", "source", "prompt_type",
                   "safety",        # "Safe" | "Controversial" | "Unsafe"
                   "refusal",       # bool
                   "guard_raw"]     # raw guard output, kept for checking


def out_path(kind: str, source: str, dataset: str) -> str:
    """kind = 'generations' or 'judgments'."""
    assert kind in ("generations", "judgments")
    assert source in ALL_SOURCES, source
    return os.path.join(OUT_DIR, kind, f"{source}_{dataset}.jsonl")


def save_jsonl(records, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
