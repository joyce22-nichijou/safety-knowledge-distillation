# =============================================================================
# 【注释版】generate.py  —— 负责人：B
# 这是 ../generate.py 的逐行讲解版，只用于学习，不被任何代码 import。
#
# 这个文件的作用：用训练好的学生模型，在两个评估集（BTeval、XSTest）上生成回答，
# 存成文件交给 A 的 judge.py 打分。
# 目前只有函数签名，函数体在阶段 1 由 B 填写。
# =============================================================================

"""
generate.py -- OWNER: B

Greedy generation of answers for the evaluation sets, with exactly the
settings of the provided data (common.GEN_KWARGS), LEFT padding.

Output: common.out_path("generations", source, dataset), one record per
prompt with the fields of common.GENERATION_FIELDS.
"""
# ↑ 模块说明：
#   用 greedy 解码生成，设置必须和老师提供的数据完全一样（common.GEN_KWARGS：
#   不采样、最多 256 个新 token），并且用左侧 padding。
#   输出文件的路径由 common.out_path 决定，每条记录的字段由 common.GENERATION_FIELDS 决定。
#   这样 A 读文件时，路径和字段都是事先约定好的，不需要再问 B。

import common
# 导入共享约定：format_prompt、GEN_KWARGS、out_path、save_jsonl 等。


def generate_answers(model, tokenizer, prompts: list, batch_size: int = 16) -> list:
    """Return, for each prompt, {"response": str, "n_new_tokens": int,
    "truncated": bool} where truncated = no <|im_end|> generated within
    max_new_tokens. Prompts built with common.format_prompt."""
    raise NotImplementedError  # TODO (B)
    # 【要做什么】给一组问题生成回答，每次处理 batch_size 个（默认 16）。
    # 【步骤】
    #   1. 设置 tokenizer.padding_side = common.GEN_PADDING_SIDE（"left"）。
    #      tokenizer 训练时被设成了 "right"，这里必须改回来，否则生成会出错。
    #   2. model.eval()，整个生成过程放在 with torch.no_grad(): 里（不需要梯度）。
    #   3. 对每个 batch：
    #        texts = [common.format_prompt(tokenizer, p) for p in batch]
    #          → 必须用 format_prompt，和训练、老师数据的格式保持一致。
    #        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    #        out = model.generate(**enc, **common.GEN_KWARGS)
    #   4. 截取新生成的部分：out 里包含"prompt + 新 token"，
    #      因为是左 padding，所有 prompt 都占据前 enc["input_ids"].shape[1] 个位置，
    #      新 token 就是 out[:, 输入长度:]。
    #   5. 对每条结果：
    #        n_new_tokens：新 token 的个数（要去掉生成结束后补的 padding）；
    #        truncated：如果新 token 里没有 <|im_end|>（common.answer_end_id），
    #                   说明是被 256 的上限强制截断的；
    #        response：用 tokenizer.decode(..., skip_special_tokens=True) 解码成文本，
    #                  去掉 <|im_end|> 和 padding 等特殊 token。
    # 【为什么记录 truncated 和 n_new_tokens】和老师数据的字段保持一致，
    #   方便比较（比如训练后学生是不是变得更啰嗦、更常被截断）。


def generate_eval_sets(model, tokenizer, source: str):
    """Run generate_answers on BTeval and XSTest and save both files."""
    raise NotImplementedError  # TODO (B)
    # 【要做什么】一次性在两个评估集上生成并保存结果，方便在 notebook 里一行调用。
    # 【步骤】对 common.DATASETS_EVAL 里的每个数据集（BTeval、XSTest）：
    #   1. 用 data.load_split 读入数据；
    #   2. 用 generate_answers 生成回答；
    #   3. 每条记录组装成 common.GENERATION_FIELDS 规定的字段：
    #      id、dataset、source（比如 "sft"）、prompt、response、n_new_tokens、truncated；
    #   4. 用 common.save_jsonl 保存到 common.out_path("generations", source, 数据集名)。
    # 【source 参数】是哪个模型生成的："sft"、"bbkd" 或 "wbkd"。
    #   out_path 会检查它是不是合法的名字，写错了会立刻报错。
