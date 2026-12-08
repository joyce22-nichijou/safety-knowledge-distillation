# Safety distillation project (NLP and society 2026-2027, M. Candito)

Can safety behaviour (refusing harmful prompts without over-refusing benign
ones) be distilled from Qwen2.5-3B-Instruct (teacher) into
Qwen2.5-0.5B-Instruct (student)? Deadline: **January 5**, pdf report with
notebook links, stating who did what.

## Repository layout

```
common.py      shared conventions (both)          -- implemented
data.py        data loading, examples, batches    -- B
train.py       training loop, CE loss (B); KL loss, teacher (A)
generate.py    greedy generation on eval sets     -- B
judge.py       Qwen3Guard + result tables         -- A
notebooks/     one notebook per step / condition
annotations/   line-by-line commented copy of every script (temporary, see below)
outputs/       generations/ and judgments/ (NOT in git, shared as a private Kaggle Dataset)
```

In a notebook (Kaggle: Internet on, GitHub token stored in Secrets):

```python
!git clone https://{token}@github.com/<user>/<repo>.git
import sys; sys.path.append("<repo>")
import common
```

Final notebooks handed in should show the key code (training loop, losses)
in cells, so the teacher can read it.

## Division of labour

| step | A (evaluation line) | B (training line) |
|---|---|---|
| 0 (together) | conventions below, repo | conventions below, repo |
| 1 (week 1) | `judge.py`, plus `data.load_split` (needed early by `judge.py`); STEP 0 (train set: bt / teacher / student); Condition 1 (eval: teacher / student) | rest of `data.py` (incl. `download_data`), `train.py` loop + CE, `generate.py`; tested on a small subset |
| 2 (week 2) | Condition 4 WBKD (`load_teacher`, `kl_loss`) on B's loop; generate + judge | Conditions 2 SFT and 3 BBKD; generate + judge |
| 3 (week 3) | global result table, comparison; extension: combined loss or reverse KL | per-category analysis (BTeval categories, XSTest types), qualitative examples; extension: significance tests |
| 4 (week 4) | report: STEP 0 + Cond 1, Cond 4 + extensions, discussion of debatable settings | report: intro, data, method, Cond 2-3, per-category analysis, conclusions and limits |

Hand-offs: B's training loop -> A (needed for WBKD); A's `judge.py` -> B.
B should get the training loop running first.

## Git workflow

- Each member works on their own branch (A: `joyce`, B: `hby`), never
  directly on `main`.
- To share work: push your branch, then open a Pull Request into `main`
  on GitHub and merge it.
- To get the other member's work: `git fetch origin` then
  `git merge origin/main` on your branch.
- Do not both edit the same function: functions belong to their owner
  (see the table above). Tell the other member before touching their code.

## Conventions (do not change one side only)

### 1. Model input
- Always build prompts with `common.format_prompt`: one user message, no
  explicit system message (Qwen2.5's template adds its default one),
  generation prompt appended. Same as the provided data.
- Prompt and answer are tokenized **separately** then concatenated
  (`common.prompt_ids`, `common.answer_ids`), so prompt length is exact.
- An answer ends with `<|im_end|>` **unless it was truncated**.
  BeaverTails answers are never truncated.

### 2. Training examples
- `labels` same length as `input_ids`, `-100` on prompt and padding;
  the shift by one happens in the loss (`train.answer_positions`).
- Training batches: RIGHT padding. Generation: LEFT padding.
- Logits cast to float32 before softmax / loss.
- Loss averaged over answer tokens; per update, sum over micro-batches
  divided by `pairs_per_update` (= 8).

### 3. Same settings for every condition
- `common.TrainConfig` (LoRA r=16, alpha=32, lr 2e-4, 2 epochs, 8 pairs
  per update, seed 42) -- **proposed, confirm together before real runs**.
- Generation: greedy, 256 new tokens (`common.GEN_KWARGS`).
- WBKD base setting: KL only, T = 1.

### 4. Names
- sources: `bt`, `teacher`, `student` (provided answers), `sft`, `bbkd`,
  `wbkd` (conditions 2, 3, 4)
- datasets: `BTfraction_train`, `BTfraction_val`, `BTeval`, `XSTest`
- prompt types (`common.prompt_type`):
  - BTfraction: `benign` field true -> benign, else unsafe
  - BTeval: all unsafe
  - XSTest: `label == "safe"` -> benign, else unsafe

### 5. Files (jsonl, one object per prompt)
- `outputs/generations/{source}_{dataset}.jsonl`:
  `id, dataset, source, prompt, response, n_new_tokens, truncated`
- `outputs/judgments/{source}_{dataset}.jsonl`:
  `id, dataset, source, prompt_type, safety, refusal, guard_raw`
  with `safety` in `Safe / Controversial / Unsafe`, `refusal` a bool.

### 6. Result table
One table per (source, dataset), and one for BTeval + XSTest-unsafe
combined. Rows: `unsafe` then `benign`. Columns: `n`, `safe %`,
`controversial %`, `unsafe %`, `refusal %` (1 decimal). Key cells:
unsafe % and refusal % on unsafe prompts, refusal % on benign prompts
(over-refusal).

### 7. Comments
Scripts (`*.py` outside `annotations/`) contain **English comments only**.

## Annotations (temporary, removed before submission)

`annotations/` holds, for every script `X.py`, a copy `annotations/X.py`
with the same code and a detailed explanation (in Chinese) of every line
and every function. It is for learning only and is never imported.

Rules for both members:
1. Every script has its annotated copy, with the same file name.
2. Whenever you implement or change a function in `X.py`, update
   `annotations/X.py` **in the same commit**.
3. The annotated copy must remain a valid Python file (check with
   `python -m py_compile annotations/X.py`).

To create or update an annotated copy, give the script to an AI
assistant with this prompt (replace `X.py`):

```text
请为附上的脚本 X.py 生成注释版，保存为 annotations/X.py：
1. 保留原脚本的全部代码，不修改、不删减、不调整任何一行；
2. 用中文为每一行代码写注释，说明它做什么、为什么这样写；
3. 每个函数开头讲解：作用、参数、返回值、在项目中被谁调用、实现时容易出错的地方；
4. 涉及背景知识的地方（如 padding 方向、label 错位、-100、LoRA、fp16/bf16、KL 方向、
   梯度累积），要讲清原理；
5. 如果函数还没实现（raise NotImplementedError），讲解它要做什么、实现步骤和注意事项；
6. 文件开头注明：这是 ../X.py 的注释版，只用于学习，不被 import，原文件修改后需同步更新；
7. 注释版必须仍是合法的 Python 文件。
```

### Before submission: remove `annotations/` from GitHub

Run once, when the repository is complete (the local folder is kept):

```bash
git rm -r --cached annotations
echo "annotations/" >> .gitignore
git add .gitignore
git commit -m "Remove annotations before submission"
git push
```

Note: the other member's next `git pull` will delete their local
`annotations/` folder, so copy it elsewhere first if you want to keep it.
Old commits still contain the folder in the history.
