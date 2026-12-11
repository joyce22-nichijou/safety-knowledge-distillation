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



def train(model, train_examples, val_examples, cfg: common.TrainConfig,
          loss_mode: str = "ce", teacher=None, log_path: str = None):
    """Run model training and validation."""

    import torch

    # Q1: Select device
    device = next(model.parameters()).device

    # Q2: Initialize optimizer
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr
    )
