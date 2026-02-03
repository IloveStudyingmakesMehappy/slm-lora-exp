import os
# HuggingFace 官方数据集库，用于加载 json/jsonl 等数据
from datasets import load_dataset


def format_prompt(example: dict) -> str:
    """
    将单条样本格式化为「指令微调 Prompt」

    目的：
    - 明确区分【指令】和【回复】
    - 强制模型学习「指令 → 回答」的映射
    - 推理阶段必须使用完全一致的格式
    """

    # 指令文本（必需字段）
    instruction = example["instruction"]

    # 输入文本（可选字段，有些指令不需要额外输入）
    input_text = example.get("input", "")

    # 模型期望输出（监督信号）
    output = example["output"]

    # 如果存在 input，则构造「指令 + 输入 + 回复」
    if input_text:
        return (
            "### 指令:\n"
            f"{instruction}\n\n"
            "### 输入:\n"
            f"{input_text}\n\n"
            "### 回复:\n"
            f"{output}"
        )
    else:
        # 无 input 时，只保留「指令 + 回复」
        return (
            "### 指令:\n"
            f"{instruction}\n\n"
            "### 回复:\n"
            f"{output}"
        )


def load_train_dataset(tokenizer, dataset_path="./datasets/train.jsonl", max_length=512):
    """
    加载并 tokenize 训练数据，返回 Trainer 可用的数据集

    参数说明：
    - tokenizer:
        HuggingFace tokenizer，用于文本转 token
    - dataset_path:
        本地 jsonl 训练数据路径
    - max_length:
        最大 token 长度，控制显存占用（RTX3060 建议 ≤512）

    返回：
    - HuggingFace Dataset（包含 input_ids / attention_mask / labels）
    """

    # 如果数据文件不存在，直接报错
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(dataset_path)

    # 使用 datasets 加载 jsonl 文件
    dataset = load_dataset(
        "json",                   # 数据格式
        data_files=dataset_path,  # 文件路径
        split="train"             # 划分（这里只有 train）
    )

    def tokenize_fn(example):
        """
        对单条样本进行：
        1. Prompt 构造
        2. tokenizer 编码
        3. 构造 labels（用于 causal LM）
        """

        # 构造完整 prompt 文本
        text = format_prompt(example)

        # tokenizer 编码
        tokenized = tokenizer(
            text,
            truncation=True,       # 超过 max_length 自动截断
            max_length=max_length,
            padding=False,         # 不做 padding（Trainer 会自动处理）
        )

        # causal LM 训练：labels 与 input_ids 完全一致
        tokenized["labels"] = tokenized["input_ids"].copy()

        return tokenized

    # 对整个数据集执行 tokenize_fn
    dataset = dataset.map(
        tokenize_fn,
        remove_columns=dataset.column_names,  # 移除原始文本字段
    )

    return dataset
