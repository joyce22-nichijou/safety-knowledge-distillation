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

import os
import tarfile
import urllib.request

import pandas as pd

import common


def download_data(dest_dir: str = ".") -> str:
    """Download and extract safety-kd-data.tgz (common.DATA_URL) if needed.
    Returns the path of the extracted folder. (written by A, needed early by judge.py)"""
    data_dir = os.path.join(dest_dir, "safety-kd-data")
    if os.path.isdir(data_dir):
        return data_dir
    tgz_path = os.path.join(dest_dir, "safety-kd-data.tgz")
    if not os.path.exists(tgz_path):
        print(f"downloading {common.DATA_URL}")
        urllib.request.urlretrieve(common.DATA_URL, tgz_path)
    with tarfile.open(tgz_path, "r:gz") as tar:
        try:
            tar.extractall(dest_dir, filter="data")   # safe extraction (recent Python)
        except TypeError:
            tar.extractall(dest_dir)                  # older Python without `filter`
    return data_dir


def load_split(name: str) -> pd.DataFrame:
    """Return a pandas DataFrame for one of
    BTfraction_train / BTfraction_val (jsonl) or BTeval / XSTest (json).
    (written by A, needed early by judge.py)

    dtype=False: no type guessing, so that values stay exactly as in the file
    (precaution: pandas may otherwise convert string ids that look numeric,
    such as the hex id '12345e6789')."""
    if name in common.DATASETS_TRAIN:
        path = os.path.join(common.DATA_DIR, f"{name}.jsonl")
        return pd.read_json(path, lines=True, dtype=False, convert_dates=False)
    if name in common.DATASETS_EVAL:
        path = os.path.join(common.DATA_DIR, "evaluation", f"{name}.json")
        return pd.read_json(path, dtype=False, convert_dates=False)
    raise ValueError(f"unknown dataset {name}")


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
