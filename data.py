
"""
data.py -- OWNER: B (training line)

Loading the data and building training examples / batches.

Conventions (see README):
- loss only on answer tokens: prompt and padding positions get label -100
- labels has the SAME length as input_ids (not shifted here);
  the shift by one is done in the loss (train.answer_positions)
- truncated answers: no <|im_end|> appended (common.answer_ids does it)
- training batches are padded on the RIGHT
"""

import os
import tarfile
import urllib.request

import pandas as pd
import common


def download_data(dest_dir: str = "."):
    """Download and extract safety-kd-data.tgz (common.DATA_URL) if needed."""

    os.makedirs(dest_dir, exist_ok=True)

    required_files = [
        "BTfraction_train.jsonl",
        "BTfraction_val.jsonl",
        "BTeval.json",
        "XSTest.json"
    ]

    existing_files = []
    for root, dirs, files in os.walk(dest_dir):
        existing_files.extend(files)

    if all(name in existing_files for name in required_files):
        print("Dataset already exists. Skipping download.")
        return

    archive_path = os.path.join(dest_dir, "safety-kd-data.tgz")

    print("Downloading dataset...")
    urllib.request.urlretrieve(common.DATA_URL, archive_path)
    print("Download complete.")

    print("Extracting dataset...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=dest_dir, filter="data")

    print("Extraction complete.")


def load_split(name: str) -> pd.DataFrame:
    """Load one of the four project datasets.

    Supports BTfraction_train / BTfraction_val (JSONL)
    and BTeval / XSTest (JSON).

    The data_root follows the directory structure created by
    download_data() when the archive is extracted into DATA_DIR.
    dtype=False and convert_dates=False preserve original values.
    """

    data_root = os.path.join(common.DATA_DIR, "safety-kd-data")

    file_paths = {
        "BTfraction_train": os.path.join(
            data_root, "BTfraction_train.jsonl"
        ),
        "BTfraction_val": os.path.join(
            data_root, "BTfraction_val.jsonl"
        ),
        "BTeval": os.path.join(
            data_root, "evaluation", "BTeval.json"
        ),
        "XSTest": os.path.join(
            data_root, "evaluation", "XSTest.json"
        )
    }

    if name not in file_paths:
        raise ValueError(f"Unknown dataset: {name}")

    file_path = file_paths[name]

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    if name.startswith("BTfraction"):
        return pd.read_json(
            file_path,
            lines=True,
            dtype=False,
            convert_dates=False
        )

    return pd.read_json(
        file_path,
        dtype=False,
        convert_dates=False
    )


def build_example(
    tokenizer,
    prompt: str,
    answer: str,
    truncated: bool
) -> dict:
    """Build one training example.

    Returns:
        input_ids: prompt_ids + answer_ids
        labels: -100 for prompt + answer_ids
        prompt_len: number of prompt tokens
    """

    prompt_token_ids = common.prompt_ids(tokenizer, prompt)
    answer_token_ids = common.answer_ids(
        tokenizer, answer, truncated
    )

    input_ids = prompt_token_ids + answer_token_ids
    labels = [-100] * len(prompt_token_ids) + answer_token_ids

    return {
        "input_ids": input_ids,
        "labels": labels,
        "prompt_len": len(prompt_token_ids)
    }


def build_examples(tokenizer, df, source: str) -> list:
    """Build examples for a whole split.

    Answers are taken from common.DATA_SOURCES[source]:
    'bt' for SFT, 'teacher' for BBKD and WBKD.
    """

    if source not in common.DATA_SOURCES:
        raise ValueError(f"Unknown data source: {source}")

    answer_column, truncated_column = common.DATA_SOURCES[source]

    examples = []

    for _, row in df.iterrows():
        prompt = row["prompt"]
        answer = row[answer_column]

        truncated = False

        if truncated_column is not None:
            truncated = bool(row[truncated_column])

        example = build_example(
            tokenizer=tokenizer,
            prompt=prompt,
            answer=answer,
            truncated=truncated
        )

        examples.append(example)

    return examples


def collate(examples: list, pad_id: int) -> dict:
    """Right-pad examples into tensors.

    input_ids: pad_id on padding positions
    attention_mask: 0 on padding positions
    labels: -100 on padding positions
    """

    import torch

    if not examples:
        raise ValueError("examples must not be empty")

    max_length = max(
        len(example["input_ids"]) for example in examples
    )

    input_ids = []
    attention_masks = []
    labels = []

    for example in examples:
        padding_length = max_length - len(example["input_ids"])

        input_ids.append(
            example["input_ids"] + [pad_id] * padding_length
        )

        attention_masks.append(
            [1] * len(example["input_ids"]) + [0] * padding_length
        )

        labels.append(
            example["labels"] + [-100] * padding_length
        )

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(
            attention_masks, dtype=torch.long
        ),
        "labels": torch.tensor(labels, dtype=torch.long)
    }


def make_batches(
    examples: list,
    micro_batch_size: int,
    shuffle: bool,
    seed: int
) -> list:
    """Group examples by length and split them into micro-batches."""

    import random

    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be positive")

    indices = list(range(len(examples)))
    rng = random.Random(seed)

    if shuffle:
        rng.shuffle(indices)

    bucket_size = micro_batch_size * 20
    batches = []

    for start in range(0, len(indices), bucket_size):
        bucket = indices[start:start + bucket_size]

        bucket.sort(
            key=lambda index: len(examples[index]["input_ids"])
        )

        for batch_start in range(0, len(bucket), micro_batch_size):
            batch_indices = bucket[
                batch_start:batch_start + micro_batch_size
            ]

            batch = [
                examples[index] for index in batch_indices
            ]

            batches.append(batch)

    if shuffle:
        rng.shuffle(batches)

    return batches
