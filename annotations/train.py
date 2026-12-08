# =============================================================================
# 【注释版】train.py  —— 负责人：B（训练循环、CE loss）；A 加上 KL loss（WBKD）
# 这是 ../train.py 的逐行讲解版，只用于学习，不被任何代码 import。
#
# 这个文件的作用：加载模型、计算 loss、执行训练循环。三个条件都用这一个文件：
#   条件 2 SFT、条件 3 BBKD：loss_mode="ce"（交叉熵），只是训练数据不同；
#   条件 4 WBKD：loss_mode="kl"（KL 散度），额外需要老师模型。
# 目前只有函数签名，函数体在阶段 1（B）和阶段 2（A）填写。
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
# ↑ 模块说明。第一段概括这个文件包含的技术点：
#   手写训练循环（老师要求不用 Hugging Face 的 Trainer，这样代码更容易读，也方便自定义 KL loss）；
#   LoRA；micro-batch + 梯度累积（显存不够时一次只放几条数据，累积几次再更新参数）；
#   在 T4/P100 上用 fp16 + GradScaler（防止 fp16 下梯度太小变成 0）；监控验证集 loss。
# 约定部分：
# 1. 算 softmax 和 loss 前，logits 必须先 .float() 转成 fp32，否则精度不够。
# 2. 位置 k 的 logits 预测的是位置 k+1 的 token（所以要错位）。
# 3. loss 的平均方式：每个 micro-batch 先对回答 token 求平均；
#    一次参数更新包含 n 个 micro-batch，把它们的 loss 加起来再除以 pairs_per_update（= 8）。
#    这是老师 notebook 里的要求，让 loss 表示"平均每条 (prompt, 回答) 的 loss"。
# 4. 三个条件用同一个 TrainConfig，保证可比。

import common
# 导入共享约定，主要用 TrainConfig 和 pick_dtype。


def load_student_with_lora(cfg: common.TrainConfig):
    """Student in common.pick_dtype(), LoRA adapters via get_peft_model
    (no dtype given -> adapters stay float32)."""
    raise NotImplementedError  # TODO (B)
    # 【要做什么】加载学生模型，并给它装上 LoRA。
    # 【步骤】
    #   1. AutoModelForCausalLM.from_pretrained(common.STUDENT_NAME, torch_dtype=common.pick_dtype())
    #      用 pick_dtype() 选精度：T4/P100 上是 fp16，新 GPU 上是 bf16。
    #   2. 用 peft 库的 LoraConfig 配置 LoRA，参数从 cfg 里取（r、alpha、dropout、target_modules），
    #      task_type 设为 "CAUSAL_LM"。
    #   3. get_peft_model(model, lora_config)：给模型装上 LoRA。之后只有 LoRA 的参数会被训练，
    #      原模型的参数被冻结。
    # 【为什么不给 LoRA 指定 dtype】老师 notebook 里说明了：
    #   不指定时，新加的 LoRA 参数是 fp32（高精度），原模型保持 16 位。
    #   这样被训练的那部分参数精度最高，peft 会自动处理不同精度之间的转换。
    # 【建议】加载后调用 model.print_trainable_parameters()，看看可训练参数占比（应该很小，1% 左右）。


def load_teacher():
    """Teacher in common.pick_dtype(), .eval(), requires_grad False.
    Check that its vocab dim matches the student's logits."""
    raise NotImplementedError  # TODO (A)
    # 【要做什么】加载老师模型（只在条件 4 WBKD 里用）。
    # 【三个关键点】
    #   1. 精度同样用 pick_dtype()。3B 的老师用 fp32 在 T4 上放不下（老师 notebook 说了）。
    #   2. .eval()：切换到评估模式，关闭 dropout 等训练时才有的随机行为，
    #      保证老师每次给出的分布都是确定的。
    #   3. 所有参数 requires_grad = False：老师不训练，不需要计算和存储梯度，省显存。
    #      另外，调用老师时要放在 with torch.no_grad(): 里面（老师 notebook 也要求了）。
    # 【检查词表维度】KL 要逐个 token 比较老师和学生的分布，
    #   所以两者 logits 的最后一维（词表大小）必须一样。两个模型同属 Qwen2.5，
    #   tokenizer 相同，但最好用一行 assert 确认一下，不一致的话要截到相同长度。


def answer_positions(logits, labels):
    """Shared helper for every loss.
    Shift (logits[:, :-1], labels[:, 1:]), keep only positions whose label
    != -100, return (logits_NV in float32, targets_N).
    The same boolean mask must be applied to the teacher logits."""
    raise NotImplementedError  # TODO (B)
    # 【要做什么】这是 CE loss 和 KL loss 共用的一步：
    #   找出"需要算 loss 的位置"，把这些位置的 logits 抽出来。
    # 【第一步：错位】
    #   logits[:, :-1]：去掉每条序列最后一个位置的 logits（最后一个位置没有"下一个 token"可以预测）。
    #   labels[:, 1:]：去掉每条序列第一个位置的 label。
    #   这样对齐后，第 k 个 logits 正好对应第 k+1 个 token，也就是它应该预测的那个 token。
    # 【第二步：挑选位置】
    #   mask = (错位后的 labels != -100)：一个 True/False 张量，True 表示这里是回答的 token。
    #   logits[mask]：只取出 True 位置的 logits，得到形状为 (N, V) 的张量，
    #     N = 整个 batch 里所有回答 token 的总数，V = 词表大小。
    #   labels[mask]：对应的 N 个正确 token。
    # 【第三步：转 fp32】对抽出的 logits 调用 .float()，后面算 softmax 才有足够精度。
    # 【为什么要抽成 (N, V)】老师 notebook 里说了：PyTorch 的 kl_div 没有 ignore_index，
    #   不能像 cross_entropy 那样自动跳过 -100 的位置，所以必须先把有效位置挑出来。
    #   CE 也用同样的方式，两种 loss 的处理就完全一致。
    # 【注意】老师的 logits 必须用"同一个 mask"挑选，这样老师和学生的第 i 行才对应同一个位置。
    #   所以实现时最好也把 mask 返回出来，或者让函数同时处理老师的 logits。


def ce_loss(student_logits, labels):
    """Cross-entropy on answer tokens (conditions 2 and 3)."""
    raise NotImplementedError  # TODO (B)
    # 【要做什么】计算交叉熵 loss，用于条件 2（SFT）和条件 3（BBKD）。
    # 【步骤】
    #   logits_NV, targets_N = answer_positions(student_logits, labels)
    #   loss = F.cross_entropy(logits_NV, targets_N)
    # 【含义】对每个回答位置，惩罚学生给"正确 token"的概率太低：loss = -log q(正确 token)。
    #   F.cross_entropy 默认对 N 个位置求平均，正好就是"平均每个回答 token 的 loss"。
    # 【和 KL 的关系】CE 相当于把老师的分布换成一个 one-hot 分布（只有正确 token 是 1）
    #   之后的 forward KL（差一个常数）。所以条件 3 和条件 4 的区别只在于：
    #   用"老师选出的那一个 token"（硬标签）还是用"老师的完整概率分布"（软标签）。


def kl_loss(student_logits, teacher_logits, labels, temperature: float = 1.0):
    """Forward KL(teacher || student) on answer tokens (condition 4),
    averaged over answer tokens; F.kl_div(..., reduction='batchmean')
    on (N, V) tensors."""
    raise NotImplementedError  # TODO (A)
    # 【要做什么】计算 forward KL 散度 KL(p_老师 || q_学生)，用于条件 4（WBKD）。
    # 【步骤】
    #   1. 用同一个 mask 从学生和老师的 logits 里挑出回答位置，都得到 (N, V)，都转 fp32。
    #   2. 两者都除以 temperature，再做 log_softmax，得到 log q 和 log p。
    #   3. F.kl_div(log_q, log_p, log_target=True, reduction="batchmean")
    # 【容易搞反的地方】F.kl_div(input, target) 算的是 KL(target || input)，
    #   所以第一个参数放学生的 log q，第二个参数放老师的 log p，得到的才是 KL(p || q)，
    #   也就是 forward KL。
    #   log_target=True 表示第二个参数也是 log 概率（用 log 比直接用概率数值更稳定）。
    # 【reduction="batchmean"】总和除以第 0 维的大小。输入是 (N, V) 时，就是除以 N，
    #   得到"平均每个回答 token 的 KL"。不要用 "mean"，它会除以 N×V，数值会小得没意义。
    # 【温度】作业基础版 T = 1。如果做组合 loss 的扩展实验，KL 部分要乘以 T²
    #   （在 train 函数里乘，见下面），用来抵消除以 T 导致的梯度变小。


def train(model, train_examples, val_examples, cfg: common.TrainConfig,
          loss_mode: str = "ce", teacher=None, log_path: str = None):
    """loss_mode: 'ce' (SFT, BBKD), 'kl' (WBKD), 'ce+kl' (extension:
    cfg.alpha_ce * CE + cfg.beta_kl * T^2 * KL).
    Logs train / val loss per epoch to log_path (jsonl). Returns the model."""
    raise NotImplementedError  # TODO (B; A plugs in 'kl' and 'ce+kl')
    # 【要做什么】完整的训练循环，三个条件都用它。
    # 【参数】
    #   model：装好 LoRA 的学生模型；train_examples / val_examples：data.py 构造的样本；
    #   cfg：训练超参数；loss_mode：用哪种 loss；teacher：老师模型（只有 kl 模式需要）；
    #   log_path：训练日志存在哪里。
    # 【loss_mode 的三种取值】
    #   "ce"：只用交叉熵 → 条件 2、3；
    #   "kl"：只用 KL → 条件 4 基础版；
    #   "ce+kl"：α·CE + β·T²·KL → 扩展实验（组合 loss）。
    # 【训练循环的大致结构】（B 先写好 "ce" 模式，A 之后加上 "kl" 和 "ce+kl"）
    #   准备：
    #     optimizer = torch.optim.AdamW(只传可训练参数, lr=cfg.lr)
    #     scaler = torch.amp.GradScaler("cuda")（fp16 时需要）
    #     每次更新需要累积的 micro-batch 数 n = cfg.pairs_per_update // cfg.micro_batch_size
    #   对每个 epoch：
    #     model.train()
    #     用 data.make_batches 得到打乱后的 micro-batch
    #     对每个 micro-batch：
    #       1. 前向：logits = model(input_ids, attention_mask).logits
    #          如果是 kl 模式：with torch.no_grad(): teacher_logits = teacher(...).logits
    #       2. 算 loss（ce_loss / kl_loss / 组合）
    #       3. 按约定缩放：loss × (这个 micro-batch 的条数) / cfg.pairs_per_update
    #          这样累积 n 次之后，总和就是"平均每条 (prompt, 回答) 的 loss"
    #       4. scaler.scale(loss).backward()：反向传播，梯度会累积在参数上
    #       5. 每累积满 n 个 micro-batch：
    #            scaler.unscale_(optimizer)
    #            torch.nn.utils.clip_grad_norm_(可训练参数, cfg.max_grad_norm)
    #            scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
    #          （这一段和老师 notebook 里 GradScaler 的示例代码一致）
    #     每个 epoch 结束：在验证集上算 loss（model.eval() + torch.no_grad()，不更新参数），
    #       把训练 loss 和验证 loss 写进 log_path。
    #       验证 loss 不再下降、开始上升，说明开始过拟合了。
    # 【返回】训练好的模型（之后交给 generate.py 生成回答）。
