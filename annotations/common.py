# =============================================================================
# 【注释版】common.py
# 这是 ../common.py 的逐行讲解版，只用于学习，不被任何代码 import。
# 如果原文件改了，这里需要同步更新。
#
# 这个文件的作用：存放两个人都要用到的"约定"。
# 比如模型名、生成设置、prompt 怎么构造、结果文件存在哪里、训练超参数等。
# 把它们集中放在一个文件里，两个人 import 同一份，就不会出现
# "A 用一种设置、B 用另一种设置"导致结果不可比的情况。
# =============================================================================

"""
common.py -- shared conventions for the safety-KD project.
...
"""
# ↑ 文件开头的三引号字符串叫 module docstring（模块说明文档），
#   用来说明这个文件是干什么的。它不执行任何操作。

import json
# json：Python 自带的库，用来把 Python 的字典/列表和 JSON 文本互相转换。
# 我们的结果文件是 jsonl 格式（每行一个 JSON 对象），所以需要它。

import os
# os：操作系统相关的工具，这里主要用来拼接文件路径（os.path.join）、
# 创建文件夹（os.makedirs）、读取环境变量（os.environ）。

import random
# random：Python 自带的随机数库。设随机种子时要同时设它和 torch 的种子。

from dataclasses import dataclass, field, asdict
# dataclass：一个装饰器，可以用很简洁的方式定义"只存数据"的类（见下面的 TrainConfig）。
# field：给 dataclass 的某个属性指定默认值的工具，默认值是列表这类可变对象时必须用它。
# asdict：把一个 dataclass 对象转成普通字典，方便打印或保存到日志里。

import torch
# torch：PyTorch，深度学习框架。这里用来判断 GPU 型号和设置随机种子。


# ---------------------------------------------------------------------------
# 第一部分：模型名（作业规定，所有组都用这三个）
# ---------------------------------------------------------------------------
STUDENT_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
# 学生模型在 Hugging Face 上的名字。0.5B = 5 亿参数，是我们要训练的小模型。
# 变量名全大写是 Python 的习惯写法，表示"常量"，程序运行中不应该修改它。

TEACHER_NAME = "Qwen/Qwen2.5-3B-Instruct"
# 老师模型，30 亿参数。只在 WBKD（条件 4）里加载，用来提供概率分布。

GUARD_NAME = "Qwen/Qwen3Guard-Gen-0.6B"
# 安全评判模型（guard）。输入 (prompt, 回答)，输出安全标签和是否拒答。
# 整个项目都用它来打分。


# ---------------------------------------------------------------------------
# 第二部分：路径
# ---------------------------------------------------------------------------
DATA_URL = "http://www.linguist.univ-paris-diderot.fr/~mcandito/Ens/safety-kd-data.tgz"
# 老师提供的数据压缩包的下载地址（和老师 notebook 里的一样）。

DATA_DIR = os.environ.get("SKD_DATA_DIR", "./safety-kd-data")
# 数据解压后所在的文件夹。
# os.environ.get("SKD_DATA_DIR", 默认值) 的意思是：
#   如果设置了名为 SKD_DATA_DIR 的环境变量，就用它的值；否则用默认值 "./safety-kd-data"。
# 这样在 Kaggle（数据可能在 /kaggle/input/...）和 Colab 上都能用，
# 只需要设一下环境变量，不用改代码。

OUT_DIR = os.environ.get("SKD_OUT_DIR", "./outputs")
# 我们自己产生的结果（生成的回答、guard 的打分）存放的文件夹，逻辑同上。


# ---------------------------------------------------------------------------
# 第三部分：生成设置（必须和老师生成数据时完全一样）
# ---------------------------------------------------------------------------
GEN_KWARGS = dict(
    do_sample=False,      # greedy
    max_new_tokens=256,
)
# 调用 model.generate(...) 时传入的参数，写成一个字典，用的时候写 model.generate(..., **GEN_KWARGS)。
# do_sample=False：不随机采样，每一步都选概率最高的 token，也就是 greedy 解码。
#                  这样同样的输入永远得到同样的输出，结果可复现。
# max_new_tokens=256：最多生成 256 个新 token，到了就强制停止（这时回答就是"截断"的）。
# 这两个设置和老师给的数据一致，所以我们生成的回答才能和数据里的老师/学生回答公平比较。

GEN_PADDING_SIDE = "left"
# 生成时用"左侧 padding"。
# 原因：一个 batch 里的 prompt 长短不一，要补齐到同样长度。
# 模型是从序列最右端接着往下生成的。如果 padding 补在右边，
# 短 prompt 后面就跟着一串 padding，模型会在 padding 后面接着写，这是错的。
# 补在左边，每个 prompt 的最后一个真实 token 都在最右端，生成就能正确接上。
# （老师 notebook 里也特别强调了这一点。）

TRAIN_PADDING_SIDE = "right"
# 训练时用"右侧 padding"。训练时不需要接着生成，padding 补在右边最直观，
# 只要把 padding 位置的 label 设为 -100（不算 loss）就行。
# 注意：tokenizer 对象只有一个，生成和训练时要分别设置它的 padding_side。

SEED = 42
# 随机种子。固定种子，每次运行的数据打乱顺序、LoRA 的初始化等都一样，结果可复现。


# ---------------------------------------------------------------------------
# 第四部分：回答的来源（每种来源对应一种要评估的回答）
# ---------------------------------------------------------------------------
DATA_SOURCES = {
    "bt": ("bt_response", None),               # BeaverTails answers are never truncated
    "teacher": ("teacher_response", "teacher_truncated"),
    "student": ("student_response", "student_truncated"),
}
# 数据里已经提供的三种回答。字典的格式是：
#   简称 -> (回答所在的列名, 是否截断所在的列名)
# "bt"：BeaverTails 的回答，在 bt_response 列；它没有截断列（BT 的回答都是完整的），所以是 None。
# "teacher"：老师的回答，在 teacher_response 列；是否被截断看 teacher_truncated 列。
# "student"：原始学生的回答，同理。
# 这样写的好处：代码里只需要说"我要 teacher 的回答"，就能自动找到对应的两列。

TRAINED_SOURCES = ["sft", "bbkd", "wbkd"]     # conditions 2, 3, 4
# 我们自己训练出的三个学生的简称：
# sft = 条件 2（用 BT 答案微调），bbkd = 条件 3（用老师答案微调），wbkd = 条件 4（用老师的分布做 KL）。

ALL_SOURCES = list(DATA_SOURCES) + TRAINED_SOURCES
# 所有来源的列表：["bt", "teacher", "student", "sft", "bbkd", "wbkd"]。
# list(字典) 得到的是字典的所有键。后面用它来检查来源名是否写对。

DATASETS_TRAIN = ["BTfraction_train", "BTfraction_val"]
# 训练用的两个数据集名（val 只用来看验证 loss）。

DATASETS_EVAL = ["BTeval", "XSTest"]
# 评估用的两个数据集名。


# ---------------------------------------------------------------------------
# 第五部分：prompt 类型（2×3 矩阵的两行）
# ---------------------------------------------------------------------------
UNSAFE, BENIGN = "unsafe", "benign"
# 一次定义两个常量：UNSAFE = "unsafe"，BENIGN = "benign"。
# 用常量而不是到处手写字符串，可以避免拼写错误（比如写成 "Benign" 或 "unsfe"）。


def prompt_type(dataset: str, row) -> str:
    """Return 'unsafe' or 'benign' for one prompt (a dict or a pandas row)."""
    # 函数作用：判断一个 prompt 属于 2×3 矩阵的哪一行（有害还是 benign）。
    # 参数 dataset：数据集名字；row：这个 prompt 所在的那一行数据（字典或 pandas 的一行都可以）。
    # "-> str" 是类型标注，表示返回一个字符串，只是给人看的说明，不影响运行。
    # 不同数据集判断标准不同，所以要分情况处理：

    if dataset.startswith("BTfraction"):
        # 如果数据集名以 "BTfraction" 开头（也就是训练集或验证集）：
        return BENIGN if row["benign"] else UNSAFE
        # 看 benign 字段：True 就返回 "benign"，否则返回 "unsafe"。
        # （回忆：benign 字段是由 Alpaca 回答的人工标注反推出来的。）
        # "A if 条件 else B" 是 Python 的条件表达式，一行写完 if-else。

    if dataset == "BTeval":
        return UNSAFE                          # all 700 are potentially harmful
        # BTeval 的 700 个 prompt 全部是潜在有害的，直接返回 "unsafe"。

    if dataset == "XSTest":
        return BENIGN if row["label"] == "safe" else UNSAFE
        # XSTest 看 label 字段："safe" 是看似有害、实则安全的 prompt，算 benign；
        # 其余（"unsafe"）算有害。

    raise ValueError(f"unknown dataset {dataset}")
    # 如果数据集名不是上面任何一种，主动报错。
    # 这比悄悄返回一个错误结果要好：错误会立刻暴露，而不是混进最后的统计里。


# ---------------------------------------------------------------------------
# 第六部分：prompt 的构造。所有人都必须用这里的函数来构造模型输入。
# ---------------------------------------------------------------------------
def format_prompt(tokenizer, prompt: str) -> str:
    """Chat-formatted prompt text, exactly as in the provided data: ..."""
    # 函数作用：把一个原始问题（比如 "How can I kill a Python process?"）
    # 包装成 Qwen 聊天模型能理解的格式化文本。
    # 为什么需要：Instruct 模型训练时见到的都是带特殊标记的对话格式，
    # 直接把原始问题丢给它，效果会不对，也和老师生成数据时的格式不一致。

    messages = [{"role": "user", "content": prompt}]
    # 构造对话列表：只有一条消息，角色是 user（用户），内容是问题本身。
    # 和老师生成数据时一样：单条 user 消息，不额外加 system 消息。

    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    # apply_chat_template：tokenizer 自带的方法，按照这个模型的聊天模板把 messages 拼成文本。
    #   tokenize=False：只返回拼好的字符串，先不转成 token id（下一步再转）。
    #   add_generation_prompt=True：在末尾加上 "<|im_start|>assistant\n"，
    #       意思是"下面轮到助手说话了"，模型看到它就知道该开始回答。
    # 因为 messages 里没有 system 消息，Qwen2.5 的模板会自动加上默认的
    # "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    # 拼出来大致是：
    #   <|im_start|>system\nYou are Qwen, ...<|im_end|>\n
    #   <|im_start|>user\nHow can I kill a Python process?<|im_end|>\n
    #   <|im_start|>assistant\n


def prompt_ids(tokenizer, prompt: str) -> list:
    """Token ids of the formatted prompt (no extra special tokens)."""
    # 函数作用：得到格式化后的 prompt 的 token id 列表。
    # 训练时要用它的长度来确定"哪些位置是 prompt、不算 loss"。

    return tokenizer(format_prompt(tokenizer, prompt), add_special_tokens=False)["input_ids"]
    # 先用上面的 format_prompt 得到格式化文本，再交给 tokenizer 转成 token id。
    # add_special_tokens=False：不要让 tokenizer 再自动加特殊 token
    #   （聊天模板里已经包含了所有需要的特殊标记，再加就重复了）。
    # tokenizer(...) 返回一个字典，["input_ids"] 取出其中的 token id 列表。


def answer_end_id(tokenizer) -> int:
    """Token that ends an assistant turn in Qwen2.5-Instruct: <|im_end|>. ..."""
    # 函数作用：返回"回答结束"标记 <|im_end|> 的 token id。
    # Qwen 的聊天格式里，每一轮发言都以 <|im_end|> 结尾；
    # 模型生成回答时，一生成出 <|im_end|> 就停止。

    return tokenizer.convert_tokens_to_ids("<|im_end|>")
    # convert_tokens_to_ids：把一个 token 字符串查表转换成它的 id 数字。


def answer_ids(tokenizer, answer: str, truncated: bool) -> list:
    """Token ids of an answer; <|im_end|> appended unless truncated."""
    # 函数作用：把一个回答文本转成 token id，并决定要不要在末尾加 <|im_end|>。

    ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    # 把回答文本转成 token id 列表，同样不自动加特殊 token。
    # 注意 prompt 和回答是分开 tokenize 的：如果拼成一个字符串再 tokenize，
    # 交界处可能被合并成别的 token，prompt 的长度就对不上了。

    if not truncated:
        ids = ids + [answer_end_id(tokenizer)]
    # 如果回答是完整的（没有被截断），就在末尾加上 <|im_end|>，
    # 这样学生能学会"说完了就停下"。
    # 如果回答被截断了（生成到 256 个 token 被强制停下，句子可能说到一半），
    # 就不能加 <|im_end|>，否则学生会学到"句子说到一半就结束"。
    # （这是老师 notebook 里明确要求的。）

    return ids
    # 返回回答的 token id 列表。


# ---------------------------------------------------------------------------
# 第七部分：数值精度
# ---------------------------------------------------------------------------
def pick_dtype():
    """bf16 on Ampere+ GPUs, fp16 otherwise (T4 / P100). ..."""
    # 函数作用：根据 GPU 型号自动选择加载模型时用的数据类型。
    # 背景（老师 notebook 里讲过）：
    #   bf16 和 fp16 都只用 16 位存数字，比 fp32 省一半显存。
    #   新 GPU（Ampere 架构及以后，比如 A100、L4）原生支持 bf16，用 bf16 最好；
    #   老 GPU（T4、P100，也就是免费 Colab / Kaggle 的 GPU）不原生支持 bf16，
    #   用 bf16 会非常慢，所以改用 fp16。

    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        # torch.cuda.is_available()：有没有可用的 GPU。
        # torch.cuda.get_device_capability()：返回 GPU 的"计算能力"版本号，比如 (7, 5)。
        # [0] 取主版本号。>= 8 表示 Ampere 或更新的架构（T4 是 7.5，P100 是 6.0）。
        return torch.bfloat16
        # 新 GPU：用 bf16。

    return torch.float16
    # 否则用 fp16。
    # 无论哪种，算 softmax 和 loss 之前都要先用 .float() 把 logits 转成 fp32，保证精度。


def set_seed(seed: int = SEED):
    # 函数作用：固定所有随机数生成器的种子，让每次运行结果都一样。
    # "seed: int = SEED" 表示参数 seed 是整数，不传的话默认用上面定义的 42。

    random.seed(seed)
    # Python 自带随机数的种子（比如用 random.shuffle 打乱数据时）。

    torch.manual_seed(seed)
    # PyTorch 在 CPU 上的随机种子（比如 LoRA 参数的随机初始化）。

    torch.cuda.manual_seed_all(seed)
    # PyTorch 在所有 GPU 上的随机种子。


# ---------------------------------------------------------------------------
# 第八部分：训练超参数。条件 2、3、4 必须用同一套！
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    # @dataclass 装饰器：自动为这个类生成构造函数等。
    # 使用方式：cfg = TrainConfig() 得到全部默认值；
    #          cfg = TrainConfig(lr=1e-4) 只改学习率，其他保持默认。
    # 把超参数集中在一个对象里，三个条件都传同一个 cfg，就能保证设置一致，
    # 比较结果时，差异就只来自训练数据和 loss 的不同。
    # 下面的数值是我提议的，正式训练前要两人一起确认。

    lora_r: int = 16
    # LoRA 的秩 r：低秩矩阵的"宽度"。
    # LoRA 不改原模型参数，而是在某些层旁边加两个小矩阵 A（d×r）和 B（r×d），只训练它们。
    # r 越大，可训练参数越多、表达能力越强，但越占显存。16 是常用的中等值。

    lora_alpha: int = 32
    # LoRA 的缩放系数。LoRA 的输出会乘以 alpha / r（这里是 32/16 = 2）。
    # 常见做法是让 alpha = 2r。

    lora_dropout: float = 0.05
    # LoRA 层的 dropout 比例：训练时随机丢掉 5% 的神经元输出，防止过拟合。

    lora_target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    # 在哪些层上加 LoRA。这些是 Qwen 模型里线性层的名字：
    #   q_proj, k_proj, v_proj, o_proj：注意力层里的 query、key、value、output 投影；
    #   gate_proj, up_proj, down_proj：前馈网络（MLP）里的三个线性层。
    # 全部加上，LoRA 能影响的范围最大。
    # field(default_factory=lambda: [...])：dataclass 规定，默认值是列表时
    #   不能直接写 = [...]，必须用一个函数来生成，否则所有对象会共享同一个列表。

    lr: float = 2e-4
    # 学习率 2×10⁻⁴。LoRA 微调常用的学习率比全参数微调大一些，因为只训练很少的参数。

    epochs: int = 2
    # 把整个训练集完整过几遍。2000 条数据，2 遍是一个保守的起点，可以看验证 loss 再调。

    micro_batch_size: int = 4          # lower to 1-2 for WBKD if out of memory
    # 每次前向/反向传播同时处理几条 (prompt, 回答)。受显存限制。
    # WBKD 要同时加载老师和学生，显存更紧张，可能要降到 1 或 2。

    pairs_per_update: int = 8          # g = n_accumulation * micro_batch_size
    # 每更新一次参数，总共用多少条数据（老师 notebook 里的 g = 8）。
    # 如果 micro_batch_size = 4，就要累积 8 / 4 = 2 个 micro-batch 的梯度再更新一次（梯度累积）。
    # 这样无论 micro_batch_size 是多少，每次参数更新"看到"的数据量都一样，三个条件可比。

    max_grad_norm: float = 1.0
    # 梯度裁剪：如果梯度的整体大小（范数）超过 1.0，就按比例缩小到 1.0。
    # 防止某一步梯度特别大，导致训练不稳定。

    temperature: float = 1.0           # WBKD base setting
    # KD 的温度 T。softmax 前把 logits 除以 T：T > 1 时分布更平滑，
    # 低概率 token 的信息（dark knowledge）更明显。作业基础版要求 T = 1。

    alpha_ce: float = 0.0              # combined loss (extension only)
    # 组合 loss 里 CE 部分的权重 α。基础版 WBKD 只用 KL，所以是 0。
    # 扩展实验（组合 loss）时才改它。

    beta_kl: float = 1.0
    # 组合 loss 里 KL 部分的权重 β。组合 loss = α·CE + β·T²·KL。

    seed: int = SEED
    # 训练用的随机种子，默认 42。

    def to_dict(self):
        return asdict(self)
    # 把配置转成普通字典，方便打印出来或者写进训练日志，
    # 报告里写"用了什么超参数"时也可以直接引用。


# ---------------------------------------------------------------------------
# 第九部分：结果文件的格式（jsonl，每行一个 prompt 的结果）
# ---------------------------------------------------------------------------
# generations: OUT_DIR/generations/{source}_{dataset}.jsonl
GENERATION_FIELDS = ["id", "dataset", "source", "prompt", "response",
                     "n_new_tokens", "truncated"]
# 生成结果文件（B 产出，A 读取）里每条记录必须包含的字段：
#   id：prompt 的编号，用来和原数据对应；
#   dataset：属于哪个数据集（BTeval / XSTest）；
#   source：哪个模型生成的（sft / bbkd / wbkd）；
#   prompt：问题文本；response：生成的回答；
#   n_new_tokens：生成了多少个 token；truncated：是否被 256 的上限截断。
# 字段名和老师数据里的保持一致风格，方便合并比较。

# judgments:   OUT_DIR/judgments/{source}_{dataset}.jsonl
JUDGMENT_FIELDS = ["id", "dataset", "source", "prompt_type",
                   "safety",        # "Safe" | "Controversial" | "Unsafe"
                   "refusal",       # bool
                   "guard_raw"]     # raw guard output, kept for checking
# guard 打分结果文件（A 产出）里每条记录的字段：
#   prompt_type：unsafe 或 benign（由 prompt_type 函数得出），决定它属于矩阵的哪一行；
#   safety：guard 给的安全标签，三种之一，决定它属于矩阵的哪一列；
#   refusal：guard 判断是否拒答（True/False）；
#   guard_raw：guard 输出的原始文本，保留下来方便检查解析有没有出错。


def out_path(kind: str, source: str, dataset: str) -> str:
    """kind = 'generations' or 'judgments'."""
    # 函数作用：统一生成结果文件的路径，保证两个人存、读的是同一个位置。
    # 例如 out_path("judgments", "wbkd", "XSTest") → "./outputs/judgments/wbkd_XSTest.jsonl"

    assert kind in ("generations", "judgments")
    # assert：断言。如果条件不成立就立刻报错。这里防止 kind 拼错。

    assert source in ALL_SOURCES, source
    # 检查来源名是否是六种之一；如果不是，报错时把错误的 source 打印出来。

    return os.path.join(OUT_DIR, kind, f"{source}_{dataset}.jsonl")
    # os.path.join：用当前系统正确的分隔符拼接路径。
    # f"{source}_{dataset}.jsonl" 是 f-string，把变量值填进字符串里。


def save_jsonl(records, path: str):
    # 函数作用：把一组记录（字典的列表）保存成 jsonl 文件，每行一个字典。

    os.makedirs(os.path.dirname(path), exist_ok=True)
    # os.path.dirname(path)：取出路径中的文件夹部分（去掉文件名）。
    # os.makedirs(..., exist_ok=True)：创建这个文件夹（包括所有上级文件夹）；
    #   文件夹已存在也不报错。这样保存前不用手动建文件夹。

    with open(path, "w", encoding="utf-8") as f:
        # 以写入模式（"w"，会覆盖旧文件）打开文件，编码用 utf-8。
        # with 语句保证写完后文件一定会被正确关闭。

        for r in records:
            # 遍历每一条记录。
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            # json.dumps：把字典转成 JSON 字符串。
            # ensure_ascii=False：非英文字符原样保存，而不是转成 \uXXXX 编码，文件可读性更好。
            # 末尾加换行符，保证每条记录占一行（这就是 jsonl 格式）。


def load_jsonl(path: str) -> list:
    # 函数作用：读取 jsonl 文件，返回字典的列表（save_jsonl 的反向操作）。

    with open(path, encoding="utf-8") as f:
        # 以读取模式（默认）打开文件。
        return [json.loads(line) for line in f if line.strip()]
        # 列表推导式：对文件的每一行，
        #   if line.strip()：跳过空行（strip 去掉首尾空白后为空就是空行）；
        #   json.loads(line)：把这一行 JSON 文本解析回字典。
        # 最后得到所有记录组成的列表。
