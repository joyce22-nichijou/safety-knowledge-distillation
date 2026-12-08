"""
generate.py -- OWNER: B

Greedy generation of answers for the evaluation sets, with exactly the
settings of the provided data (common.GEN_KWARGS), LEFT padding.

Output: common.out_path("generations", source, dataset), one record per
prompt with the fields of common.GENERATION_FIELDS.
"""

import common


def generate_answers(model, tokenizer, prompts: list, batch_size: int = 16) -> list:
    """Return, for each prompt, {"response": str, "n_new_tokens": int,
    "truncated": bool} where truncated = no <|im_end|> generated within
    max_new_tokens. Prompts built with common.format_prompt."""
    raise NotImplementedError  # TODO (B)


def generate_eval_sets(model, tokenizer, source: str):
    """Run generate_answers on BTeval and XSTest and save both files."""
    raise NotImplementedError  # TODO (B)
