# =============================================================================
# 【注释版】train.py  —— 负责人：B（加载学生、训练循环、CE loss）；A（加载老师、KL loss、WBKD 模式）
# 这是 ../train.py 的逐行讲解版，只用于学习，不被任何代码 import。
# 原文件修改后，这里需要同步更新。
#
# 这个文件的作用：加载模型、计算 loss、执行训练循环。三个条件都用这一个文件：
#   条件 2 SFT、条件 3 BBKD：loss_mode="ce"（交叉熵），只是训练数据不同；
#   条件 4 WBKD：loss_mode="kl"（forward KL），额外需要冻结的老师模型。
#
# 函数之间的调用关系：
#   train() ──每个 micro-batch──> compute_loss() ──> ce_loss() / kl_loss()
#                                                     └──> answer_positions()（错位 + 只保留回答位置）
#   train() ──WBKD 时──> teacher_logits_for()（老师前向，不算梯度）
# =============================================================================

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
# ↑ 模块说明：手写训练循环（老师要求不用 Hugging Face 的 Trainer）、LoRA、
#   micro-batch + 梯度累积、T4/P100 上用 fp16 + GradScaler、监控验证集 loss。
#   约定：算 softmax 和 loss 前 logits 先转 fp32；位置 k 的 logits 预测第 k+1 个 token；
#   loss 先对回答 token 求平均，一次参数更新包含的 n 个 micro-batch 再按“每条 (prompt, 回答) 的平均”合并；
#   三个条件用同一个 TrainConfig。

import common
# common：共享约定（模型名、pick_dtype、set_seed、TrainConfig 等）。
import data
# data：make_batches（切分 micro-batch）和 collate（补齐 padding、转成张量）。

LOSS_MODES = ("ce", "kl", "ce+kl")
# 支持的三种 loss 模式（A 新增）：
#   “ce” = 交叉熵（条件 2、3）；“kl” = forward KL（条件 4）；“ce+kl” = 两者组合（扩展实验）。
# 写成元组常量，train() 用它检查传入的模式名是否合法。



def load_student_with_lora(cfg: common.TrainConfig):
    """Load the student model and attach LoRA adapters."""
    # 函数作用（B 实现）：加载学生模型，并装上 LoRA。条件 2、3、4 每次都调用它得到一个“全新”的学生。
    # 参数 cfg：训练配置，这里用到其中的 LoRA 超参数和随机种子。

    import torch
    # 在函数内部 import（而不是在文件开头）：这样只 import 这个文件、不训练时，不需要加载 torch。
    from transformers import AutoModelForCausalLM
    # AutoModelForCausalLM：按模型名自动加载“从左到右生成”的语言模型。
    from peft import LoraConfig, TaskType, get_peft_model
    # peft 库：LoraConfig 配置 LoRA，TaskType 指定任务类型，get_peft_model 把 LoRA 装到模型上。

    common.set_seed(cfg.seed)
    # 固定随机种子：LoRA 参数的初始值是随机的，固定种子保证每次初始化都一样，实验可复现。

    if torch.cuda.is_available():
        # 有 GPU 时：
        model_dtype = common.pick_dtype()
        # 按 GPU 型号选精度：T4/P100 上 fp16，新 GPU 上 bf16（省一半显存）。
        device = torch.device("cuda")
        # device(“cuda”) 就是第一块 GPU（cuda:0）。
    else:
        model_dtype = torch.float32
        device = torch.device("cpu")
        # 没有 GPU 时用 CPU 和 fp32（CPU 上 16 位精度又慢又不稳定），只用于调试。

    model = AutoModelForCausalLM.from_pretrained(
    common.STUDENT_NAME,
    dtype=model_dtype
)
    # 从 Hugging Face 加载学生模型 Qwen2.5-0.5B-Instruct，用上面选好的精度。
  
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        bias="none"
    )
    # LoRA 配置：
    #   task_type=CAUSAL_LM：因果语言模型任务；
    #   r、lora_alpha、lora_dropout、target_modules：都从 cfg 里取，三个条件保持一致；
    #   bias=“none”：不训练偏置项，只训练 LoRA 的低秩矩阵。

    model = get_peft_model(model, lora_config)
    # 装上 LoRA：原模型的参数被冻结，只有新加的 LoRA 参数可以训练（约占 1.75%）。
    # 没有给 LoRA 指定 dtype，所以 LoRA 参数是 fp32（高精度），原模型保持 16 位。

    model.config.use_cache = False
    # 关闭 KV cache：cache 只在生成时加速，训练时用不到，关掉可以省显存。
    model = model.to(device)
    # 把模型移到 GPU（或 CPU）上。

    model.print_trainable_parameters()
    # 打印可训练参数的数量和占比，确认 LoRA 装好了。

    return model
    # 返回装好 LoRA 的学生模型。



def load_teacher(device=None):
    """Teacher in common.pick_dtype(), .eval(), requires_grad False.

    The teacher only provides probability distributions (WBKD): it is
    frozen and never trained. By default it is put on the second GPU when
    there are two (Kaggle T4 x2), so that it does not share memory with
    the student (cuda:0). The vocab dim is checked against the student's
    logits in kl_loss."""
    # 函数作用（A 实现）：加载老师模型 Qwen2.5-3B-Instruct，只在条件 4 WBKD 里用。
    # 老师只负责提供每个位置的概率分布，自己不训练，所以要“冻结”。
    # 参数 device：放在哪个设备上。不传（None）就自动选择，见下面。

    import torch
    from transformers import AutoModelForCausalLM
    # 这里只需要 torch 和 AutoModelForCausalLM（老师不装 LoRA）。

    if device is None:
        # 没有指定设备时，自动选择：
        if torch.cuda.device_count() >= 2:
            device = torch.device("cuda:1")
            # 有两块 GPU（Kaggle 的 T4 x2）：老师放第二块 cuda:1。
            # 学生在 cuda:0（load_student_with_lora 里的 device(“cuda”)），两个模型各用一块 GPU，
            # 互不抢显存。3B 的老师用 fp16 大约占 6 GB，单独放一块 15 GB 的 T4 很宽裕。
        elif torch.cuda.is_available():
            device = torch.device("cuda:0")
            # 只有一块 GPU：只能和学生挤在一起（这时可能要把 micro_batch_size 调小）。
        else:
            device = torch.device("cpu")
            # 没有 GPU：用 CPU（只用于调试，3B 模型在 CPU 上会非常慢）。

    model_dtype = common.pick_dtype() if device.type == "cuda" else torch.float32
    # 精度：GPU 上和学生一样用 pick_dtype()；CPU 上用 fp32。
    # 3B 的老师用 fp32 在 T4 上放不下（老师的 notebook 里也提到过），所以必须用 16 位。

    teacher = AutoModelForCausalLM.from_pretrained(
        common.TEACHER_NAME,
        dtype=model_dtype
    )
    # 从 Hugging Face 加载老师模型（第一次运行会下载，约 6 GB）。
    teacher.config.use_cache = False
    # 和学生一样关掉 KV cache：老师只做一次完整的前向，不生成，用不到 cache。
    teacher = teacher.to(device)
    # 移到选好的设备上。

    # Frozen: evaluation mode (no dropout) and no gradients
    teacher.eval()
    # eval 模式：关闭 dropout 等随机行为，保证老师每次给出的分布都是确定的。
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
        # 所有参数都不需要梯度：老师不训练，不计算也不存储梯度，省显存和时间。
        # requires_grad_(False) 末尾的下划线表示“原地修改”这个参数的属性。

    return teacher
    # 返回冻结好的老师。
    # 关于“检查词表维度”：没有放在这里，而是放在 kl_loss 里，因为那里同时拿得到学生和老师的 logits。


def teacher_logits_for(teacher, input_ids, attention_mask):
    """Teacher logits for a batch, without gradients, on the teacher's device."""
    # 函数作用（A 实现）：让老师读一个 batch，返回它在每个位置上的 logits（未归一化的分数）。
    # 训练循环和验证都调用它，所以单独写成一个函数，避免重复代码。

    import torch

    teacher_device = next(teacher.parameters()).device
    # 老师所在的设备（比如 cuda:1）。next(teacher.parameters()) 取出老师的第一个参数，看它在哪个设备上。

    with torch.no_grad():
        # torch.no_grad()：在这个代码块里不计算梯度。老师的输出只当作“目标”，不需要反向传播。
        # 这一点很重要：如果不加，PyTorch 会为老师 3B 的前向保存大量中间结果，显存会爆。
        outputs = teacher(
            input_ids=input_ids.to(teacher_device),
            attention_mask=attention_mask.to(teacher_device)
        )
        # 老师前向：input_ids 和 attention_mask 原本在学生的设备（cuda:0）上，
        # 先 .to(teacher_device) 复制到老师的设备上，才能输入老师。
        # 老师读的是和学生完全相同的序列（prompt + 老师的回答），所以位置是一一对应的。

    return outputs.logits
    # 返回 logits，形状 (batch_size, seq_length, vocab_size)，留在老师的设备上。
    # 只有回答位置的那部分会在 kl_loss 里被挑出来、再搬到学生的设备上，这样搬运的数据最少。




def answer_positions(logits, labels):
    """Shared helper for every loss.
    Shift (logits[:, :-1], labels[:, 1:]), keep only positions whose label
    != -100, return (logits_NV in float32, targets_N).
    The same boolean mask must be applied to the teacher logits."""
    # 函数作用（B 实现）：CE 和 KL 共用的一步——错位一位，并只保留回答位置。
    # 输入：logits (B, L, V)、labels (B, L)，labels 里 prompt 和 padding 的位置是 -100。
    # 输出：logits_NV (N, V)，N = 整个 batch 里回答 token 的总数；targets_N (N,)：对应的正确 token。

    import torch
    # （这里 import torch 其实没有用到，留着不影响。）

    # Shift logits and labels for next-token prediction.
    shifted_logits = logits[:, :-1, :]
    # 去掉每条序列最后一个位置的 logits：最后一个位置后面没有“下一个 token”可以预测。
    shifted_labels = labels[:, 1:]
    # 去掉每条序列第一个位置的 label：第一个 token 前面没有位置来预测它。
    # 对齐后：shifted_logits 的第 k 个位置，正好对应 shifted_labels 的第 k 个（也就是原来的第 k+1 个 token）。
    # 例：输入 P1 P2 P3 A1 A2 A3 → 位置 2（P3）预测 A1，位置 3 预测 A2，位置 4 预测 A3。

    # Keep only answer-token positions.
    answer_mask = shifted_labels != -100
    # 布尔掩码 (B, L-1)：True 表示这个位置的目标是回答里的 token，需要算 loss。

    # Select answer logits and convert them to float32.
    logits_NV = shifted_logits[answer_mask].float()
    # 用掩码挑出回答位置的 logits，得到 (N, V)，并转成 fp32，后面算 softmax 才有足够精度。
    # 为什么要展平成 (N, V)：F.kl_div 没有 ignore_index，不能自动跳过 -100 的位置，只能先挑出来。

    # Select corresponding target token IDs.
    targets_N = shifted_labels[answer_mask]
    # 对应位置的正确 token 编号，形状 (N,)。

    return logits_NV, targets_N
    # 返回两个结果。KL 只用第一个；CE 两个都用。
    # 只要传入同样的 labels，老师和学生得到的掩码就完全一样，第 i 行就是同一个位置。




def ce_loss(student_logits, labels):
    """Cross-entropy on answer tokens (conditions 2 and 3)."""
    # 函数作用（B 实现）：交叉熵 loss，用于条件 2（SFT）和条件 3（BBKD）。
    # 含义：对每个回答位置，惩罚学生给“正确 token”的概率太低：loss = -log q(正确 token)。

    import torch.nn.functional as F
    # F：PyTorch 的函数式接口，里面有 cross_entropy、log_softmax、kl_div 等。

    logits_NV, targets_N = answer_positions(student_logits, labels)
    # 错位并挑出回答位置。

    loss = F.cross_entropy(logits_NV, targets_N)
    # F.cross_entropy 内部会先做 log_softmax，再取正确 token 的 -log 概率，默认对 N 个位置求平均，
    # 正好就是“平均每个回答 token 的 loss”。

    return loss
    # 返回一个标量（0 维张量）。


def kl_loss(student_logits, teacher_logits, labels, temperature: float = 1.0):
    """Forward KL(teacher || student) on answer tokens (condition 4),
    averaged over answer tokens; F.kl_div(..., reduction='batchmean')
    on (N, V) tensors."""
    # 函数作用（A 实现）：forward KL 散度 KL(p_老师 || q_学生)，用于条件 4（WBKD）。
    # 公式：对每个回答位置，KL = Σ_v p(v) · [log p(v) − log q(v)]，再对 N 个位置求平均。
    # 含义：老师认为可能的词（p 大），学生也必须给足够的概率（q 不能小），否则惩罚很大。
    # 参数 temperature：温度 T，作业基础版 T = 1。

    import warnings
    # warnings：词表大小不一致时发出警告（不中断程序）。
    import torch.nn.functional as F

    # Same labels -> same mask: row i of both tensors is the same position
    student_NV, _ = answer_positions(student_logits, labels)
    # 学生的回答位置 logits (N, V)，fp32。返回的 targets 用不到，用 _ 接住。
    teacher_NV, _ = answer_positions(
        teacher_logits, labels.to(teacher_logits.device)
    )
    # 老师的回答位置 logits。labels 在学生的设备上，要先复制到老师 logits 所在的设备，
    # 布尔索引要求两者在同一个设备上。用的是同一个 labels，所以挑出来的位置和学生完全一样。
    teacher_NV = teacher_NV.to(student_NV.device)
    # 把挑出来的老师 logits 搬到学生的设备上，和学生的放在一起计算。
    # 只搬 (N, V) 而不是整个 (B, L, V)，数据量更小。

    assert student_NV.shape[0] == teacher_NV.shape[0], (
        "student and teacher must have the same answer positions"
    )
    # 检查两者的回答位置数量相同。如果不同，说明老师和学生读的不是同一段序列，必须立刻报错。

    # Vocab check: the logit rows beyond the tokenizer's vocabulary are
    # padding (never real tokens), so the common part is kept if they differ
    vocab_size = min(student_NV.size(-1), teacher_NV.size(-1))
    # 两个模型 logits 的最后一维（词表大小）取较小的那个。
    if student_NV.size(-1) != teacher_NV.size(-1):
        # 两者一般相同（同属 Qwen2.5，tokenizer 一样）。如果不同：
        warnings.warn(
            f"student / teacher vocab dims differ "
            f"({student_NV.size(-1)} vs {teacher_NV.size(-1)}): "
            f"keeping the first {vocab_size}"
        )
        # 发出警告，提醒有这个情况。
        student_NV = student_NV[:, :vocab_size]
        teacher_NV = teacher_NV[:, :vocab_size]
        # 只保留前 vocab_size 列。为什么这样做是安全的：模型 logits 的维度通常比 tokenizer 的真实词表大一些，
        # 多出来的是填充用的位置，永远不会是真实的 token。截掉它们，再做 log_softmax 重新归一化即可。

    log_q = F.log_softmax(student_NV / temperature, dim=-1)   # student
    # 学生的 log 概率：log q = log_softmax(logits / T)。除以 T：T > 1 时分布更平滑。
    # 用 log 概率而不是概率本身：数值更稳定，概率很小时不会下溢成 0。
    log_p = F.log_softmax(teacher_NV / temperature, dim=-1)   # teacher
    # 老师的 log 概率：log p。

    # kl_div(input, target) = KL(target || input) -> KL(teacher || student)
    return F.kl_div(log_q, log_p, log_target=True, reduction="batchmean")
    # 计算 KL。最容易搞反的地方：F.kl_div(input, target) 算的是 KL(target || input)，
    # 所以第一个参数放学生的 log q，第二个参数放老师的 log p，得到的才是 KL(p || q)，即 forward KL。
    # log_target=True：告诉函数第二个参数也是 log 概率。
    # reduction=“batchmean”：总和除以第 0 维的大小 N，得到“平均每个回答 token 的 KL”。
    #   （不要用 “mean”：它会除以 N × V，数值会小得没有意义。）


def compute_loss(loss_mode, student_logits, labels, cfg: common.TrainConfig,
                 teacher_logits=None):
    """Loss of one micro-batch for the chosen mode:
    'ce'    : cross-entropy on the answer tokens (SFT, BBKD)
    'kl'    : beta_kl * T^2 * KL(teacher || student) (WBKD, base: T=1, beta=1)
    'ce+kl' : alpha_ce * CE + beta_kl * T^2 * KL (extension)"""
    # 函数作用（A 实现）：根据 loss_mode 计算一个 micro-batch 的 loss。训练和验证都调用它，
    # 保证两者用的是同一种 loss。三种模式：
    #   “ce”：交叉熵（条件 2、3）；
    #   “kl”：β · T² · KL（条件 4；基础版 T = 1、β = 1，就是 KL 本身）；
    #   “ce+kl”：α · CE + β · T² · KL（扩展实验：组合 loss）。
    # 参数 teacher_logits：老师的 logits，只有 kl 和 ce+kl 模式需要。

    if loss_mode == "ce":
        return ce_loss(student_logits, labels)
        # CE 模式：直接用 B 的 ce_loss，和 A 加入之前完全一样（已测试：参数逐位相同）。

    temperature = cfg.temperature
    # 下面是 kl 和 ce+kl 两种模式：都要先算 KL。
    kl = kl_loss(student_logits, teacher_logits, labels, temperature)
    # 算 KL（用 cfg 里的温度）。
    distill = cfg.beta_kl * temperature ** 2 * kl
    # 蒸馏部分的 loss = β · T² · KL。
    # 乘 T² 的原因：logits 除以 T 之后，KL 的梯度大约缩小为原来的 1/T²，
    # 乘回 T² 可以让不同温度下梯度的大小差不多（Hinton 等人的 KD 原文就是这样做的）。T = 1 时没有影响。

    if loss_mode == "kl":
        return distill
        # kl 模式：只用蒸馏部分。

    return cfg.alpha_ce * ce_loss(student_logits, labels) + distill
    # ce+kl 模式：再加上 α 倍的交叉熵（交叉熵用的是老师回答里实际写出的 token，也就是条件 3 的 loss）。




def train(model, train_examples, val_examples, tokenizer,
          cfg: common.TrainConfig, loss_mode: str = "ce",
          teacher=None, log_path: str = None):
    """Train the model and evaluate after each epoch.

    loss_mode: 'ce' (SFT, BBKD), 'kl' (WBKD), 'ce+kl' (extension),
    see compute_loss. 'kl' and 'ce+kl' need the frozen teacher
    (load_teacher). The validation loss uses the same loss as training;
    with a teacher, the validation CE is also logged (comparable to BBKD)."""
    # 函数作用：完整的训练循环，三个条件都用它。B 写了整体结构和 CE 模式，A 接入了 kl / ce+kl 模式。
    # 参数：model（装好 LoRA 的学生）、train_examples / val_examples（data.build_examples 的结果）、
    #   tokenizer（取 pad_token_id）、cfg（训练配置）、loss_mode（loss 模式）、
    #   teacher（老师，只有 kl / ce+kl 需要）、log_path（每个 epoch 的 loss 记录写到哪里）。
    # 返回：训练好的模型。

    import json
    import math
    import os
    import torch
    import data
    # json：写日志；math：向上取整；os：建文件夹；torch：优化器、梯度等；data：切 batch 和补齐。

    # Q1: Check the training mode
    if loss_mode not in LOSS_MODES:
        # 检查模式名是否是三种之一。
        raise ValueError(
            f"loss_mode must be one of {LOSS_MODES}, got {loss_mode!r}"
        )
        # 不是的话报错，并显示传入的值（!r 表示用 repr 显示，字符串会带引号，看得更清楚）。

    uses_teacher = loss_mode != "ce"
    # uses_teacher：这次训练是否需要老师（ce 以外的两种模式都需要）。
    if uses_teacher and teacher is None:
        raise ValueError(
            f"loss_mode {loss_mode!r} needs the teacher model (train.load_teacher())"
        )
        # 需要老师却没有传入，就报一个清楚的错误，提示要先调用 train.load_teacher()。
    if uses_teacher:
        teacher.eval()
        # 再确认一次老师处于 eval 模式（防止被别的代码切换成 train 模式）。

    # Q1.5: Validate training configuration and data
    # Q1.5（B）：检查配置和数据是否合理。assert 不成立时立刻报错，并显示后面的提示信息。
    assert cfg.micro_batch_size > 0, "micro_batch_size must be positive"
    assert cfg.pairs_per_update > 0, "pairs_per_update must be positive"
    assert cfg.lr > 0, "lr must be positive"
    assert cfg.epochs > 0, "epochs must be positive"
    assert cfg.pairs_per_update % cfg.micro_batch_size == 0, (
        "pairs_per_update must be divisible by micro_batch_size"
    )
    # pairs_per_update 必须是 micro_batch_size 的整数倍，比如 8 和 4（累积 2 次）、8 和 2（累积 4 次）。
    assert len(train_examples) > 0, "Training set cannot be empty"
    assert len(val_examples) > 0, "Validation set cannot be empty"
    assert len(train_examples) % cfg.pairs_per_update == 0, (
        "Training set size must be divisible by pairs_per_update"
    )
    # 训练集大小必须是 pairs_per_update 的整数倍（2000 / 8 = 250 次更新），保证每次更新都正好用 8 条。

    # Q2: Select device
    device = next(model.parameters()).device
    # 学生所在的设备（cuda:0）：每个 batch 的数据都要放到这个设备上。

    # Q3: Initialize optimizer
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr
    )
    # AdamW 优化器，只传入可训练的参数（requires_grad 为 True 的，也就是 LoRA 参数），学习率 cfg.lr。

    # Q4: Initialize gradient scaler
    use_scaler = (
        device.type == "cuda"
        and next(model.parameters()).dtype == torch.float16
    )
    # 是否需要梯度缩放：在 GPU 上并且模型参数是 fp16 时才需要。
    # next(model.parameters()) 取出第一个参数（属于原模型、是 fp16），用它判断模型的精度。
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    # GradScaler：防止 fp16 下梯度太小变成 0（下溢）。做法是先把 loss 乘一个大的系数再反向传播，
    # 更新参数前再除回去；如果出现 inf/NaN，就跳过这一步并减小系数。enabled=False 时什么都不做。
    # （运行时会出现一个 FutureWarning，提示新写法是 torch.amp.GradScaler(“cuda”)，不影响结果。）

    # Q5: Prepare validation batches
    val_batches = data.make_batches(
        examples=val_examples,
        micro_batch_size=cfg.micro_batch_size,
        shuffle=False,
        seed=cfg.seed
    )
    # 验证集的 micro-batch：不打乱（shuffle=False），每个 epoch 都用同样的 batch，验证 loss 才可比。

    # Q6: Set gradient accumulation steps
    accumulation_steps = math.ceil(
        cfg.pairs_per_update / cfg.micro_batch_size
    )
    # 每次参数更新要累积几个 micro-batch：8 / 4 = 2。math.ceil 向上取整（能整除时就是商本身）。

    # Q7: Prepare log directory
    if log_path is not None:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        # 如果要写日志，先建好日志所在的文件夹（dirname 为空时用当前文件夹 “.”）。

    # Q8: Start training epochs
    for epoch in range(cfg.epochs):
        # 外层循环：每个 epoch 把整个训练集过一遍。
        model.train()
        # 切换到训练模式（打开 LoRA 的 dropout）。每个 epoch 都要切换，因为上一轮结束时验证切成了 eval。

        train_batches = data.make_batches(
            examples=train_examples,
            micro_batch_size=cfg.micro_batch_size,
            shuffle=True,
            seed=cfg.seed + epoch
        )
        # 训练集的 micro-batch：按长度分组再打乱顺序（shuffle=True）。
        # 种子是 seed + epoch：每个 epoch 的打乱顺序不同，但每次运行都一样（可复现）。

        total_train_loss = 0.0
        total_train_examples = 0
        # 累计训练 loss 和样本数，用来算这个 epoch 的平均训练 loss。

        for group_start in range(0, len(train_batches), accumulation_steps):
            # 每次取 accumulation_steps 个 micro-batch 组成一“组”，一组对应一次参数更新。
            batch_group = train_batches[
                group_start:group_start + accumulation_steps
            ]
            # 这一组的 micro-batch 列表。

            group_size = sum(len(batch) for batch in batch_group)
            # 这一组总共有多少条 (prompt, 回答)，通常是 8。

            optimizer.zero_grad(set_to_none=True)
            # 开始累积之前，先清空上一次更新留下的梯度。set_to_none=True 比填 0 更省内存。

            for batch_examples in batch_group:
                # 依次处理这一组里的每个 micro-batch，梯度会累积起来。
                batch = data.collate(
                    batch_examples,
                    pad_id=tokenizer.pad_token_id
                )
                # 把几条样本补齐成相同长度，转成张量：input_ids、attention_mask、labels（padding 处为 -100）。

                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                # 把三个张量移到学生所在的设备上。

                # Forward pass
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                # 学生前向：得到每个位置对整个词表的分数（logits）。

                student_logits = outputs.logits
                # 学生的 logits，形状 (batch_size, seq_length, vocab_size)。

                # Teacher distributions (WBKD only, no gradients)
                teacher_logits = (
                    teacher_logits_for(teacher, input_ids, attention_mask)
                    if uses_teacher else None
                )
                # （A 新增）WBKD 时，让老师读同一个 batch，得到老师的 logits（不算梯度）；
                # CE 模式不需要老师，设为 None。

                # Calculate the loss of the chosen mode
                loss = compute_loss(
                    loss_mode, student_logits, labels, cfg, teacher_logits
                )
                # （A 修改）按 loss_mode 计算 loss。B 原来这里是 ce_loss(student_logits, labels)，
                # 现在 CE 模式下 compute_loss 做的是完全一样的计算。

                # Scale loss for gradient accumulation
                scaled_loss = loss * len(batch_examples) / group_size
                # 按约定缩放：这个 micro-batch 的 loss（每 token 平均）× 它的条数 / 这一组的总条数。
                # 累积完一组后，梯度的总和就相当于“平均每条 (prompt, 回答) 的 loss”的梯度。

                # Backward pass
                scaler.scale(scaled_loss).backward()
                # 反向传播：先用 scaler 放大 loss（fp16 时），梯度会累加到 LoRA 参数的 .grad 上。

                total_train_loss += loss.item() * len(batch_examples)
                total_train_examples += len(batch_examples)
                # 记录训练 loss：loss.item() 取出数值（不再参与计算图），按条数加权累加。

            # Update model parameters
            scaler.unscale_(optimizer)
            # 一组累积完成，更新参数：先把梯度除回 scaler 的放大系数（梯度裁剪之前必须先做这一步）。
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg.max_grad_norm
            )
            # 梯度裁剪：梯度的整体大小超过 max_grad_norm（1.0）就按比例缩小，防止训练不稳定。
            scaler.step(optimizer)
            # 用优化器更新参数。如果梯度里有 inf/NaN，scaler 会自动跳过这一步。
            scaler.update()
            # 根据这一步是否出现溢出，调整下一步的放大系数。

        train_loss = total_train_loss / total_train_examples
        # 这个 epoch 的平均训练 loss（每条样本的平均）。

        # Q9: Evaluate on validation set
        model.eval()
        # 验证阶段：切换到 eval 模式（关闭 dropout），结果才稳定。
        total_val_loss = 0.0
        total_val_ce = 0.0
        total_val_examples = 0
        # 累计验证 loss、验证 CE（A 新增）和样本数。

        with torch.no_grad():
            # 验证时不计算梯度，省显存、速度快。
            for batch_examples in val_batches:
                # 遍历验证集的每个 micro-batch（不打乱）。
                batch = data.collate(
                    batch_examples,
                    pad_id=tokenizer.pad_token_id
                )

                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                # 和训练时一样：补齐、移到设备上。

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                # 学生前向。

                teacher_logits = (
                    teacher_logits_for(teacher, input_ids, attention_mask)
                    if uses_teacher else None
                )
                # （A 新增）WBKD 时也要用老师的 logits，因为验证 loss 要和训练 loss 一样是 KL。

                loss = compute_loss(
                    loss_mode, outputs.logits, labels, cfg, teacher_logits
                )
                # （A 修改）验证 loss 用和训练相同的 loss（B 原来这里固定是 CE）。
                # 为什么要改：WBKD 训练的目标是 KL，如果验证只看 CE，就看不出 KL 有没有过拟合。
                ce = ce_loss(outputs.logits, labels) if uses_teacher else loss
                # （A 新增）另外再算一个验证 CE（WBKD 时）：CE 是“老师写出的 token”上的交叉熵，
                # 和 BBKD 的验证 loss 是同一个量，可以直接比较两种方法学得怎么样。CE 模式下就等于 loss 本身。

                total_val_loss += loss.item() * len(batch_examples)
                total_val_ce += ce.item() * len(batch_examples)
                total_val_examples += len(batch_examples)
                # 按条数加权累加。

        val_loss = total_val_loss / total_val_examples
        val_ce = total_val_ce / total_val_examples
        # 这个 epoch 的平均验证 loss 和平均验证 CE。

        # Q10: Print epoch results
        print(
            f"Epoch {epoch + 1}/{cfg.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
            + (f" | Validation CE: {val_ce:.4f}" if uses_teacher else "")
        )
        # 打印这个 epoch 的结果。WBKD 时多打印一列验证 CE（A 新增）。
        # 例：Epoch 1/2 | Train Loss: 0.4123 | Validation Loss: 0.4301 | Validation CE: 1.0987

        # Q11: Save epoch results
        if log_path is not None:
            record = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_ce": val_ce,
                "loss_mode": loss_mode
            }
            # 这个 epoch 的记录：轮次、训练 loss、验证 loss、验证 CE（A 新增）、loss 模式。

            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
                # 以追加模式（“a”）写入日志文件，每个 epoch 一行 JSON（jsonl 格式）。
                # 因为是追加，同一个文件重复运行会越写越多，所以 WBKD notebook 训练前会先删掉旧日志。

    return model
    # 训练完成，返回模型（之后交给 generate.py 生成回答）。
