"""
data.py -- OWNER: B (training line)

Loading the data and building training examples / batches.

Conventions (see README):
- loss only on answer tokens: prompt and padding positions get label -100
- `labels` has the SAME length as `input_ids` (not shifted here);
  the shift by one is done in the loss (train.answer_positions)
- truncated answers: no <|im_end|> appended (common.answer_ids does it)
- training batches are padded on the RIGHT
"""

import common


def download_data(dest_dir: str = "."):
    """Download and extract safety-kd-data.tgz (common.DATA_URL) if needed."""
    raise NotImplementedError  # TODO (B)


def load_split(name: str):
    """Return a pandas DataFrame for one of
    BTfraction_train / BTfraction_val (jsonl) or BTeval / XSTest (json)."""
    raise NotImplementedError  # TODO (B)


def build_example(tokenizer, prompt: str, answer: str, truncated: bool) -> dict:
    """One training example:
        {"input_ids": prompt_ids + answer_ids,
         "labels":    [-100] * len(prompt_ids) + answer_ids,
         "prompt_len": len(prompt_ids)}
    Use common.prompt_ids and common.answer_ids."""
    raise NotImplementedError  # TODO (B)


def build_examples(tokenizer, df, source: str) -> list:
    """Examples for a whole split, answers taken from common.DATA_SOURCES[source]
    ('bt' for SFT, 'teacher' for BBKD and WBKD)."""
    raise NotImplementedError  # TODO (B)


def collate(examples: list, pad_id: int) -> dict:
    """Right-pad a list of examples into tensors:
    input_ids (pad_id), attention_mask (0 on padding), labels (-100 on padding)."""
    raise NotImplementedError  # TODO (B)


def make_batches(examples: list, micro_batch_size: int, shuffle: bool, seed: int) -> list:
    """Group examples by length (less padding), then cut into micro-batches."""
    raise NotImplementedError  # TODO (B)
