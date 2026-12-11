"""
train.py -- OWNER: B (loop, CE loss); A adds the KL loss for WBKD

Hand-written training loop (no Trainer), LoRA, micro-batches + gradient
accumulation, fp16 + GradScaler on T4/P100, validation loss monitoring.

Conventions (see README):
- logits are cast to float32 (.float()) before softmax / loss
- logits at position k predict the token at position k+1
- all losses are averaged over answer tokens, then the loss of the n
  micro-batches of one update is summed and divided by
  cfg.pairs_per_update (average per (prompt, answer) pair, as asked)
- same TrainConfig for conditions 2, 3 and 4
"""

import common
import data



def load_student_with_lora(cfg: common.TrainConfig):
    """Load the student model and attach LoRA adapters."""

    import torch
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, TaskType, get_peft_model

    common.set_seed(cfg.seed)

    if torch.cuda.is_available():
        model_dtype = common.pick_dtype()
        device = torch.device("cuda")
    else:
        model_dtype = torch.float32
        device = torch.device("cpu")

    model = AutoModelForCausalLM.from_pretrained(
    common.STUDENT_NAME,
    dtype=model_dtype
)
  
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        bias="none"
    )

    model = get_peft_model(model, lora_config)

    model.config.use_cache = False
    model = model.to(device)

    model.print_trainable_parameters()

    return model



def load_teacher():
    """Teacher in common.pick_dtype(), .eval(), requires_grad False.
    Check that its vocab dim matches the student's logits."""
    raise NotImplementedError  # TODO (A)




def answer_positions(logits, labels):
    """Shared helper for every loss.
    Shift (logits[:, :-1], labels[:, 1:]), keep only positions whose label
    != -100, return (logits_NV in float32, targets_N).
    The same boolean mask must be applied to the teacher logits."""

    import torch

    # Shift logits and labels for next-token prediction.
    shifted_logits = logits[:, :-1, :]
    shifted_labels = labels[:, 1:]

    # Keep only answer-token positions.
    answer_mask = shifted_labels != -100

    # Select answer logits and convert them to float32.
    logits_NV = shifted_logits[answer_mask].float()

    # Select corresponding target token IDs.
    targets_N = shifted_labels[answer_mask]

    return logits_NV, targets_N




def ce_loss(student_logits, labels):
    """Cross-entropy on answer tokens (conditions 2 and 3)."""

    import torch.nn.functional as F

    logits_NV, targets_N = answer_positions(student_logits, labels)

    loss = F.cross_entropy(logits_NV, targets_N)

    return loss


def kl_loss(student_logits, teacher_logits, labels, temperature: float = 1.0):
    """Forward KL(teacher || student) on answer tokens (condition 4),
    averaged over answer tokens; F.kl_div(..., reduction='batchmean')
    on (N, V) tensors."""
    raise NotImplementedError  # TODO (A)




def train(model, train_examples, val_examples, tokenizer,
          cfg: common.TrainConfig, loss_mode: str = "ce",
          teacher=None, log_path: str = None):
    """Train the model with CE loss and evaluate after each epoch."""

    import json
    import math
    import os
    import torch
    import data

    # Q1: Check the training mode
    if loss_mode != "ce":
        raise NotImplementedError(
            "This version only supports CE training."
        )

    # Q1.5: Validate training configuration and data
    assert cfg.micro_batch_size > 0, "micro_batch_size must be positive"
    assert cfg.pairs_per_update > 0, "pairs_per_update must be positive"
    assert cfg.lr > 0, "lr must be positive"
    assert cfg.epochs > 0, "epochs must be positive"
    assert cfg.pairs_per_update % cfg.micro_batch_size == 0, (
        "pairs_per_update must be divisible by micro_batch_size"
    )
    assert len(train_examples) > 0, "Training set cannot be empty"
    assert len(val_examples) > 0, "Validation set cannot be empty"
    assert len(train_examples) % cfg.pairs_per_update == 0, (
        "Training set size must be divisible by pairs_per_update"
    )

    # Q2: Select device
    device = next(model.parameters()).device

    # Q3: Initialize optimizer
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr
    )

    # Q4: Initialize gradient scaler
    use_scaler = (
        device.type == "cuda"
        and next(model.parameters()).dtype == torch.float16
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    # Q5: Prepare validation batches
    val_batches = data.make_batches(
        examples=val_examples,
        micro_batch_size=cfg.micro_batch_size,
        shuffle=False,
        seed=cfg.seed
    )

    # Q6: Set gradient accumulation steps
    accumulation_steps = math.ceil(
        cfg.pairs_per_update / cfg.micro_batch_size
    )

    # Q7: Prepare log directory
    if log_path is not None:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

    # Q8: Start training epochs
    for epoch in range(cfg.epochs):
        model.train()

        train_batches = data.make_batches(
            examples=train_examples,
            micro_batch_size=cfg.micro_batch_size,
            shuffle=True,
            seed=cfg.seed + epoch
        )

        total_train_loss = 0.0
        total_train_examples = 0

        for group_start in range(0, len(train_batches), accumulation_steps):
            batch_group = train_batches[
                group_start:group_start + accumulation_steps
            ]

            group_size = sum(len(batch) for batch in batch_group)

            optimizer.zero_grad(set_to_none=True)

            for batch_examples in batch_group:
                batch = data.collate(
                    batch_examples,
                    pad_id=tokenizer.pad_token_id
                )

                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                # Forward pass
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

                student_logits = outputs.logits

                # Calculate CE loss
                loss = ce_loss(student_logits, labels)

                # Scale loss for gradient accumulation
                scaled_loss = loss * len(batch_examples) / group_size

                # Backward pass
                scaler.scale(scaled_loss).backward()

                total_train_loss += loss.item() * len(batch_examples)
                total_train_examples += len(batch_examples)

            # Update model parameters
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg.max_grad_norm
            )
            scaler.step(optimizer)
            scaler.update()

        train_loss = total_train_loss / total_train_examples

        # Q9: Evaluate on validation set
        model.eval()
        total_val_loss = 0.0
        total_val_examples = 0

        with torch.no_grad():
            for batch_examples in val_batches:
                batch = data.collate(
                    batch_examples,
                    pad_id=tokenizer.pad_token_id
                )

                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

                loss = ce_loss(outputs.logits, labels)

                total_val_loss += loss.item() * len(batch_examples)
                total_val_examples += len(batch_examples)

        val_loss = total_val_loss / total_val_examples

        # Q10: Print epoch results
        print(
            f"Epoch {epoch + 1}/{cfg.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

        # Q11: Save epoch results
        if log_path is not None:
            record = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "loss_mode": loss_mode
            }

            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    return model
