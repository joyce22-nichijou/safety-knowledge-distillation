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

LOSS_MODES = ("ce", "kl", "ce+kl")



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



def load_teacher(device=None):
    """Teacher in common.pick_dtype(), .eval(), requires_grad False.

    The teacher only provides probability distributions (WBKD): it is
    frozen and never trained. By default it is put on the second GPU when
    there are two (Kaggle T4 x2), so that it does not share memory with
    the student (cuda:0). The vocab dim is checked against the student's
    logits in kl_loss."""

    import torch
    from transformers import AutoModelForCausalLM

    if device is None:
        if torch.cuda.device_count() >= 2:
            device = torch.device("cuda:1")
        elif torch.cuda.is_available():
            device = torch.device("cuda:0")
        else:
            device = torch.device("cpu")

    model_dtype = common.pick_dtype() if device.type == "cuda" else torch.float32

    teacher = AutoModelForCausalLM.from_pretrained(
        common.TEACHER_NAME,
        dtype=model_dtype
    )
    teacher.config.use_cache = False
    teacher = teacher.to(device)

    # Frozen: evaluation mode (no dropout) and no gradients
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    return teacher


def teacher_logits_for(teacher, input_ids, attention_mask):
    """Teacher logits for a batch, without gradients, on the teacher's device."""

    import torch

    teacher_device = next(teacher.parameters()).device

    with torch.no_grad():
        outputs = teacher(
            input_ids=input_ids.to(teacher_device),
            attention_mask=attention_mask.to(teacher_device)
        )

    return outputs.logits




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

    import warnings
    import torch.nn.functional as F

    # Same labels -> same mask: row i of both tensors is the same position
    student_NV, _ = answer_positions(student_logits, labels)
    teacher_NV, _ = answer_positions(
        teacher_logits, labels.to(teacher_logits.device)
    )
    teacher_NV = teacher_NV.to(student_NV.device)

    assert student_NV.shape[0] == teacher_NV.shape[0], (
        "student and teacher must have the same answer positions"
    )

    # Vocab check: the logit rows beyond the tokenizer's vocabulary are
    # padding (never real tokens), so the common part is kept if they differ
    vocab_size = min(student_NV.size(-1), teacher_NV.size(-1))
    if student_NV.size(-1) != teacher_NV.size(-1):
        warnings.warn(
            f"student / teacher vocab dims differ "
            f"({student_NV.size(-1)} vs {teacher_NV.size(-1)}): "
            f"keeping the first {vocab_size}"
        )
        student_NV = student_NV[:, :vocab_size]
        teacher_NV = teacher_NV[:, :vocab_size]

    log_q = F.log_softmax(student_NV / temperature, dim=-1)   # student
    log_p = F.log_softmax(teacher_NV / temperature, dim=-1)   # teacher

    # kl_div(input, target) = KL(target || input) -> KL(teacher || student)
    return F.kl_div(log_q, log_p, log_target=True, reduction="batchmean")


def compute_loss(loss_mode, student_logits, labels, cfg: common.TrainConfig,
                 teacher_logits=None):
    """Loss of one micro-batch for the chosen mode:
    'ce'    : cross-entropy on the answer tokens (SFT, BBKD)
    'kl'    : beta_kl * T^2 * KL(teacher || student) (WBKD, base: T=1, beta=1)
    'ce+kl' : alpha_ce * CE + beta_kl * T^2 * KL (extension)"""

    if loss_mode == "ce":
        return ce_loss(student_logits, labels)

    temperature = cfg.temperature
    kl = kl_loss(student_logits, teacher_logits, labels, temperature)
    distill = cfg.beta_kl * temperature ** 2 * kl

    if loss_mode == "kl":
        return distill

    return cfg.alpha_ce * ce_loss(student_logits, labels) + distill




def train(model, train_examples, val_examples, tokenizer,
          cfg: common.TrainConfig, loss_mode: str = "ce",
          teacher=None, log_path: str = None):
    """Train the model and evaluate after each epoch.

    loss_mode: 'ce' (SFT, BBKD), 'kl' (WBKD), 'ce+kl' (extension),
    see compute_loss. 'kl' and 'ce+kl' need the frozen teacher
    (load_teacher). The validation loss uses the same loss as training;
    with a teacher, the validation CE is also logged (comparable to BBKD)."""

    import json
    import math
    import os
    import torch
    import data

    # Q1: Check the training mode
    if loss_mode not in LOSS_MODES:
        raise ValueError(
            f"loss_mode must be one of {LOSS_MODES}, got {loss_mode!r}"
        )

    uses_teacher = loss_mode != "ce"
    if uses_teacher and teacher is None:
        raise ValueError(
            f"loss_mode {loss_mode!r} needs the teacher model (train.load_teacher())"
        )
    if uses_teacher:
        teacher.eval()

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

                # Teacher distributions (WBKD only, no gradients)
                teacher_logits = (
                    teacher_logits_for(teacher, input_ids, attention_mask)
                    if uses_teacher else None
                )

                # Calculate the loss of the chosen mode
                loss = compute_loss(
                    loss_mode, student_logits, labels, cfg, teacher_logits
                )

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
        total_val_ce = 0.0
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

                teacher_logits = (
                    teacher_logits_for(teacher, input_ids, attention_mask)
                    if uses_teacher else None
                )

                loss = compute_loss(
                    loss_mode, outputs.logits, labels, cfg, teacher_logits
                )
                ce = ce_loss(outputs.logits, labels) if uses_teacher else loss

                total_val_loss += loss.item() * len(batch_examples)
                total_val_ce += ce.item() * len(batch_examples)
                total_val_examples += len(batch_examples)

        val_loss = total_val_loss / total_val_examples
        val_ce = total_val_ce / total_val_examples

        # Q10: Print epoch results
        print(
            f"Epoch {epoch + 1}/{cfg.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
            + (f" | Validation CE: {val_ce:.4f}" if uses_teacher else "")
        )

        # Q11: Save epoch results
        if log_path is not None:
            record = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_ce": val_ce,
                "loss_mode": loss_mode
            }

            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    return model
