# =============================================================================
# 【注释版】data.py  —— 负责人：B（训练线）；download_data 由 B 实现，load_split 由 A 提前写好
# 这是 ../data.py 的逐行讲解版，只用于学习，不被任何代码 import。
# 原文件修改后，这里需要同步更新。
#
# 这个文件的作用：读取数据，并把 (prompt, 回答) 对加工成模型训练能直接用的格式。
# 已实现：download_data（B）、load_split（A），逐行注释。
# 未实现：其余函数只有函数签名，函数体在阶段 1 由 B 来写（注释讲解要做什么、怎么做）。
# 每个函数下面讲解：它要做什么、为什么要这样做、写的时候要注意什么。
# =============================================================================

"""
data.py -- OWNER: B (training line)
...
Conventions (see README):
- loss only on answer tokens: prompt and padding positions get label -100
- `labels` has the SAME length as `input_ids` (not shifted here);
  the shift by one is done in the loss (train.answer_positions)
- truncated answers: no <|im_end|> appended (common.answer_ids does it)
- training batches are padded on the RIGHT
"""
# ↑ 模块说明里写了这个文件必须遵守的四条约定：
# 1. 只在回答的 token 上算 loss：prompt 和 padding 位置的 label 设为 -100。
#    -100 是 PyTorch 的 cross_entropy 默认忽略的值（ignore_index 的默认值就是 -100）。
# 2. labels 和 input_ids 长度相同，在这个文件里"不做错位（shift）"。
#    错位统一在 train.py 的 answer_positions 里做。
#    为什么这样约定：错位只能做一次。如果两处都做了，就会错两位，结果完全错误，
#    而且很难发现。规定只在一个地方做，就不会出错。
#    这也是 Hugging Face 的惯例：传给模型的 labels 是不错位的，模型内部自己错位。
# 3. 截断的回答不加 <|im_end|>：common.answer_ids 已经处理好了，这里直接调用即可。
# 4. 训练时的 batch 在右侧补 padding。

# 【关于 raise NotImplementedError 和 TODO】
#   下面还没实现的函数里都有 raise NotImplementedError，意思是"这个函数还没实现"。
#   如果在实现之前就调用它，程序会立刻报错提醒，而不是悄悄什么都不做。
#   写好函数体后，把这一行删掉。"TODO (B)" 是待办标记，表示由 B 完成。
#
# 【已实现的部分】
#   download_data 由 B 实现（在 B 的分支 hby 上写的，已合并进来）。
#   load_split 由 A 提前写好，因为 judge.py 在 STEP 0 和 Condition 1 里马上就要用它读数据。
#   其余函数仍由 B 实现。

import common
# 导入共享的约定文件，用里面的 DATA_URL、DATA_DIR、数据集名列表，以及 prompt_ids、answer_ids 等。

import os
# os：创建文件夹（os.makedirs）、遍历文件夹（os.walk）、拼接路径（os.path.join）。

import tarfile
# tarfile：Python 自带的库，用来解压 .tgz（tar + gzip）压缩包。

import urllib.request
# urllib.request：Python 自带的库，用来从网址下载文件。
# 老师 notebook 里用的是 !wget（命令行工具）；写在 .py 脚本里用 Python 自带的库更通用。

import pandas as pd
# pandas：读取 json / jsonl 文件，得到表格（DataFrame）。load_split 要用。



def download_data(dest_dir: str = "."):
    """Download and extract safety-kd-data.tgz (common.DATA_URL) if needed."""
    # 函数作用（B 实现）：下载老师提供的数据压缩包并解压。"if needed"：数据已经在了就跳过。
    # 参数 dest_dir：下载和解压到哪个文件夹，默认 "."（当前文件夹）。
    # 解压后会得到 dest_dir/safety-kd-data/...，和 common.DATA_DIR 的默认值 ./safety-kd-data 一致。

    os.makedirs(dest_dir, exist_ok=True)
    # 确保目标文件夹存在：不存在就创建，已存在也不报错（exist_ok=True）。

    required_files = [
        "BTfraction_train.jsonl",
        "BTfraction_val.jsonl",
        "BTeval.json",
        "XSTest.json"
    ]
    # 项目需要的四个数据文件。用来判断数据是否已经准备好了。

    existing_files = []
    for root, dirs, files in os.walk(dest_dir):
        existing_files.extend(files)
    # 收集 dest_dir 下（包括所有子文件夹）的全部文件名。
    # os.walk 会逐层遍历文件夹，每一层返回 (当前路径, 子文件夹列表, 文件列表)。
    # 这里只关心文件名，所以把每一层的 files 都加进 existing_files。
    # 注意：只比较文件名、不比较路径，所以不管数据解压在哪个子文件夹里都能找到。

    if all(name in existing_files for name in required_files):
        print("Dataset already exists. Skipping download.")
        return
    # 如果四个文件都已经存在，打印提示并直接结束，不重复下载。
    # all(...)：里面每一项都为 True 时才返回 True。

    archive_path = os.path.join(dest_dir, "safety-kd-data.tgz")
    # 压缩包的保存路径。

    print("Downloading dataset...")
    urllib.request.urlretrieve(common.DATA_URL, archive_path)
    print("Download complete.")
    # 从老师给的网址下载压缩包，前后各打印一行进度提示。
    # 注意：在 Kaggle 上要先在右侧设置里打开 Internet，否则下载会失败。

    print("Extracting dataset...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=dest_dir, filter="data")
    # 打开压缩包（"r:gz" = 以读取模式打开 gzip 压缩的 tar 文件）并解压到 dest_dir。
    # with 语句保证用完后自动关闭文件。
    # filter="data" 是"安全解压"模式：阻止压缩包里的文件被解压到目标文件夹之外等危险操作。
    # 老师 notebook 运行时出现过一个 DeprecationWarning，就是在提醒这个参数。
    # 这个参数需要较新的 Python（3.12，或 3.8 以来各版本的较新小版本），Kaggle 和 Colab 都满足。

    print("Extraction complete.")
    # 解压完成提示。这个函数不返回值（返回 None），数据路径统一用 common.DATA_DIR。


def load_split(name: str) -> pd.DataFrame:
    """Return a pandas DataFrame for one of
    BTfraction_train / BTfraction_val (jsonl) or BTeval / XSTest (json).
    (written by A, needed early by judge.py)

    dtype=False: no type guessing, so that values stay exactly as in the file
    (precaution: pandas may otherwise convert string ids that look numeric,
    such as the hex id '12345e6789')."""
    # 函数作用：根据数据集名字读取数据，返回一个 pandas 表格。
    # 用法：df = load_split("BTeval")
    # 说明里提到的 dtype=False：
    #   pandas 读 json 时默认会"猜测"每一列的类型并自动转换。
    #   训练集的 id 是 10 位十六进制字符串（比如 "a75203a190"）。如果某一列的 id 恰好全都
    #   长得像数字（比如 "12345e6789" 看起来像科学计数法 12345×10^6789），
    #   pandas 可能会把它们转成数字，id 就变了，和别的文件对不上。
    #   dtype=False 关闭这种猜测，数据保持文件里的原样。这是一个预防措施。

    if name in common.DATASETS_TRAIN:
        # 训练集或验证集（BTfraction_train / BTfraction_val）：

        path = os.path.join(common.DATA_DIR, f"{name}.jsonl")
        # 文件路径，例如 ./safety-kd-data/BTfraction_train.jsonl。

        return pd.read_json(path, lines=True, dtype=False, convert_dates=False)
        # 读取 jsonl 文件（lines=True 表示每行是一个独立的 JSON 对象）。
        # convert_dates=False：同样是关闭自动猜测，不把看起来像日期的列转成日期。

    if name in common.DATASETS_EVAL:
        # 评估集（BTeval / XSTest）：

        path = os.path.join(common.DATA_DIR, "evaluation", f"{name}.json")
        # 评估集放在 evaluation 子文件夹里，而且是 .json 格式（整个文件是一个 JSON 数组）。

        return pd.read_json(path, dtype=False, convert_dates=False)
        # 读取 json 文件（不需要 lines=True）。

    raise ValueError(f"unknown dataset {name}")
    # 名字不是四个数据集之一，就报错（比如拼错了名字）。


def build_example(tokenizer, prompt: str, answer: str, truncated: bool) -> dict:
    """One training example:
        {"input_ids": prompt_ids + answer_ids,
         "labels":    [-100] * len(prompt_ids) + answer_ids,
         "prompt_len": len(prompt_ids)}
    Use common.prompt_ids and common.answer_ids."""
    raise NotImplementedError  # TODO (B)
    # 【要做什么】把一对 (prompt, 回答) 变成一条训练样本。这是整个训练数据最核心的一步。
    # 【返回的字典】
    #   input_ids：模型的输入 = prompt 的 token id + 回答的 token id。
    #       模型要看到 prompt 才知道在回答什么，所以 prompt 也要输入。
    #   labels：每个位置的"正确答案"。
    #       prompt 部分全是 -100（不算 loss，我们不需要模型学会生成 prompt）；
    #       回答部分就是回答的 token id 本身（模型要学会生成它们）。
    #       长度和 input_ids 完全相同，还没错位。
    #   prompt_len：prompt 的长度，记下来方便检查和调试。
    # 【举例】老师 notebook 里的例子：P1 P2 P3 A1 A2 A3
    #   input_ids = [P1, P2, P3, A1, A2, A3]
    #   labels    = [-100, -100, -100, A1, A2, A3]
    #   之后在 loss 里错位时，位置 2（P3）的 logits 对应 A1，位置 3 对应 A2，位置 4 对应 A3，
    #   正好就是老师表格里"在位置 2、3、4 算 loss"。
    # 【实现提示】
    #   p = common.prompt_ids(tokenizer, prompt)
    #   a = common.answer_ids(tokenizer, answer, truncated)
    #   然后按上面的格式拼起来。


def build_examples(tokenizer, df, source: str) -> list:
    """Examples for a whole split, answers taken from common.DATA_SOURCES[source]
    ('bt' for SFT, 'teacher' for BBKD and WBKD)."""
    raise NotImplementedError  # TODO (B)
    # 【要做什么】对整个数据集（df）的每一行调用 build_example，返回所有样本组成的列表。
    # 【source 参数决定用哪种回答当训练目标】
    #   "bt"      → 用 bt_response（条件 2 SFT）；
    #   "teacher" → 用 teacher_response（条件 3 BBKD 和条件 4 WBKD）。
    # 【怎么找到对应的列】
    #   resp_col, trunc_col = common.DATA_SOURCES[source]
    #   回答文本 = row[resp_col]；
    #   是否截断 = row[trunc_col]，但如果 trunc_col 是 None（BT 回答），就当作 False。
    # 【为什么要这个函数】条件 2 和 3 的代码完全一样，只是训练数据不同（老师 notebook 里说了）。
    #   有了 source 参数，切换条件只需要换一个字符串。


def collate(examples: list, pad_id: int) -> dict:
    """Right-pad a list of examples into tensors:
    input_ids (pad_id), attention_mask (0 on padding), labels (-100 on padding)."""
    raise NotImplementedError  # TODO (B)
    # 【要做什么】把几条长度不同的样本补齐成相同长度，转成 PyTorch 张量（tensor），组成一个 batch。
    # 【为什么要补齐】GPU 一次处理一个矩形的张量 (batch_size, seq_length)，每行长度必须一样。
    # 【补齐规则】以这个 batch 里最长的样本为准，在其他样本的右边补：
    #   input_ids 补 pad_id（Qwen 的 padding token 是 <|endoftext|>，用 tokenizer.pad_token_id 得到）；
    #   attention_mask：真实 token 的位置是 1，padding 位置是 0，告诉模型不要"注意"padding；
    #   labels 补 -100，这样 padding 位置也不算 loss。
    # 【返回】{"input_ids": 张量, "attention_mask": 张量, "labels": 张量}，形状都是 (batch_size, 最大长度)。


def make_batches(examples: list, micro_batch_size: int, shuffle: bool, seed: int) -> list:
    """Group examples by length (less padding), then cut into micro-batches."""
    raise NotImplementedError  # TODO (B)
    # 【要做什么】把所有样本切成一个个 micro-batch（每个含 micro_batch_size 条）。
    # 【按长度分组】先按长度排序，再切块，这样同一个 batch 里的样本长度相近，
    #   需要补的 padding 就少，省显存也省时间（老师 notebook 里建议过）。
    # 【shuffle 参数】训练时应该打乱 batch 的顺序（shuffle=True），
    #   否则模型总是先看到短样本再看到长样本，可能影响训练；
    #   常见做法是：按长度切好 batch 之后，再打乱 batch 之间的顺序。
    #   验证时不需要打乱（shuffle=False）。
    # 【seed 参数】打乱时使用的随机种子，保证每次运行打乱的结果一样，可复现。
    # 【返回】micro-batch 的列表，每个元素是 collate 处理后的字典（或者是样本列表，之后再 collate）。
