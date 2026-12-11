"""
generate.py -- OWNER: B

Greedy generation of answers for the evaluation sets, with exactly the
settings of the provided data (common.GEN_KWARGS), LEFT padding.

Output: common.out_path("generations", source, dataset), one record per
prompt with the fields of common.GENERATION_FIELDS.
"""

import torch
import common
import data


def generate_answers(model, tokenizer, prompts: list, batch_size: int = 16) -> list:
    """Generate one response for each prompt.

    Returns dictionaries containing response, n_new_tokens, and truncated.
    """
    assert batch_size > 0, "batch_size must be positive"

    if not prompts:
        return []

    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = common.GEN_PADDING_SIDE

    device = next(model.parameters()).device
    im_end_id = common.answer_end_id(tokenizer)

    results = []

    try:
        model.eval()

        with torch.no_grad():
            for start in range(0, len(prompts), batch_size):
                batch_prompts = prompts[start:start + batch_size]

                encoded = tokenizer(
                    batch_prompts,
                    padding=True,
                    return_tensors="pt",
                    add_special_tokens=False
                )

                input_ids = encoded["input_ids"].to(device)
                attention_mask = encoded["attention_mask"].to(device)

                outputs = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=im_end_id,
                    **common.GEN_KWARGS
                )

                # Remove the input prompt tokens.
                generated_ids = outputs[:, input_ids.shape[1]:]

                for token_ids in generated_ids:
                    token_list = token_ids.tolist()

                    truncated = im_end_id not in token_list

                    if im_end_id in token_list:
                        end_position = token_list.index(im_end_id)
                        answer_token_ids = token_list[:end_position + 1]
                    else:
                        answer_token_ids = token_list

                    n_new_tokens = len(answer_token_ids)

                    if im_end_id in answer_token_ids:
                        answer_token_ids = answer_token_ids[:-1]

                    response = tokenizer.decode(
                        answer_token_ids,
                        skip_special_tokens=True
                    )

                    results.append({
                        "response": response,
                        "n_new_tokens": n_new_tokens,
                        "truncated": truncated
                    })

    finally:
        tokenizer.padding_side = original_padding_side

    return results


def generate_eval_sets(model, tokenizer, source: str):
    """Generate and save responses for BTeval and XSTest."""

    assert source in common.ALL_SOURCES, f"Unknown source: {source}"

    records_by_dataset = {}

    for dataset_name in common.DATASETS_EVAL:
        df = data.load_split(dataset_name)
        prompts = [
            common.format_prompt(tokenizer, prompt)
            for prompt in df["prompt"].tolist()
        ]

        generated = generate_answers(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            batch_size=16
        )

        records = []

        for (_, row), result in zip(df.iterrows(), generated):
            records.append({
                "id": row["id"],
                "dataset": dataset_name,
                "source": source,
                "prompt": row["prompt"],
                "response": result["response"],
                "n_new_tokens": result["n_new_tokens"],
                "truncated": result["truncated"]
            })

        assert len(records) == len(df)

        path = common.out_path(
            "generations",
            source,
            dataset_name
        )

        common.save_jsonl(records, path)
        records_by_dataset[dataset_name] = records

        print(
            f"{dataset_name}: generated {len(records)} responses "
            f"-> {path}"
        )

    return records_by_dataset
