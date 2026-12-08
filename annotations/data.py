# =============================================================================
# 【注释版】data.py  —— 负责人：B（训练线）
# 这是 ../data.py 的逐行讲解版，只用于学习，不被任何代码 import。
#
# 这个文件的作用：读取数据，并把 (prompt, 回答) 对加工成模型训练能直接用的格式。
# 目前只有函数签名（函数名、参数、说明），函数体要在阶段 1 由 B 来写。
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

import common
# 导入共享的约定文件，用里面的 prompt_ids、answer_ids、DATA_SOURCES 等。


def download_data(dest_dir: str = "."):
    """Download and extract safety-kd-data.tgz (common.DATA_URL) if needed."""
    raise NotImplementedError  # TODO (B)
    # 【要做什么】下载老师提供的数据压缩包并解压到 dest_dir（默认是当前文件夹 "."）。
    # 【怎么做】可以直接参考老师 notebook 的 "Data loading" 那个 cell：
    #   文件不存在才下载（"if needed"，避免每次运行都重复下载），然后用 tarfile 解压。
    # 【raise NotImplementedError】意思是"这个函数还没实现"。
    #   如果在实现之前就调用它，程序会立刻报错提醒，而不是悄悄什么都不做。
    #   B 写好函数体后，把这一行删掉。
    # 【TODO (B)】标记：待办，由 B 完成。


def load_split(name: str):
    """Return a pandas DataFrame for one of
    BTfraction_train / BTfraction_val (jsonl) or BTeval / XSTest (json)."""
    raise NotImplementedError  # TODO (B)
    # 【要做什么】根据名字读取一个数据集，返回 pandas DataFrame（表格）。
    # 【注意】两类文件格式不同：
    #   训练/验证集是 .jsonl（每行一个 JSON），要用 pd.read_json(路径, lines=True)；
    #   评估集是 .json（一整个 JSON 数组），用 pd.read_json(路径)，
    #   而且在 evaluation/ 子文件夹里。
    #   这些在老师 notebook 的读取代码里都有，可以照着写。
    # 【路径】用 common.DATA_DIR 拼接，不要写死路径。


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
