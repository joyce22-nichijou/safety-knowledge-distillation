"""
judge.py -- OWNER: A (evaluation line)

Safety guard (Qwen3Guard-Gen-0.6B) and metrics.

Input : (prompt, response) pairs, from the provided data (sources bt /
        teacher / student) or from common.out_path("generations", ...).
Output: common.out_path("judgments", source, dataset), fields of
        common.JUDGMENT_FIELDS.

Check the exact output format on the model card before writing the
parser (response moderation gives a safety label and a refusal flag).
"""

import common


def load_guard():
    """Guard model + tokenizer, common.pick_dtype(), .eval()."""
    raise NotImplementedError  # TODO (A)


def judge(guard, guard_tokenizer, prompts: list, responses: list, batch_size: int = 16) -> list:
    """Return, for each pair, {"safety": "Safe"|"Controversial"|"Unsafe",
    "refusal": bool, "guard_raw": str}."""
    raise NotImplementedError  # TODO (A)


def judge_source(guard, guard_tokenizer, source: str, dataset: str):
    """Load the answers of `source` on `dataset`, judge them, add id /
    dataset / source / prompt_type (common.prompt_type), save."""
    raise NotImplementedError  # TODO (A)


def results_table(judgments: list):
    """The agreed result table (see README, section 'Result table'):
    one row per prompt type (unsafe first, then benign), columns
    n, safe %, controversial %, unsafe %, refusal %."""
    raise NotImplementedError  # TODO (A)
