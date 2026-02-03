1. **实验目标与约束**
2. **完整安装方案（含踩坑原因）**
3. **项目结构总览**
4. **完整可运行代码（逐行注释 + 函数级说明）**
5. **推理代码说明**
6. **为什么“看起来没学会”的根因**
7. **让模型“真的学会新知识”的方案分析（非常关键）**
8. **结论与最佳实践**

---

# 一、实验目标与硬性约束

###  目标

* 在 **RTX 3060 6GB** 上
* 使用 **0.5B 级开源模型**
* **完全离线**
* 对模型进行 **LoRA 指令微调**
* 能在推理时稳定生成、无 NaN / inf

###  约束

| 项目   | 要求                    |
| ---- | --------------------- |
| 显存   | < 4GB                 |
| 模型   | Qwen2.5-0.5B-Instruct |
| 微调方式 | LoRA                  |
| 下载   | HuggingFace 手动下载      |
| pip  | 清华源                   |
| 网络   | 推理 & 训练均可离线           |

---

# 二、环境与安装（最终可用版本）

## 1. 创建环境（强烈推荐）

```bash
conda create -n slm python=3.10 -y
conda activate slm
```

---

## 2. pip 源（清华）

```bash
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 3. 安装依赖（⚠️这是**关键版本组合**）

```bash
pip install torch==2.1.2+cu121 torchvision==0.16.2+cu121 torchaudio==2.1.2+cu121 \
  --extra-index-url https://download.pytorch.org/whl/cu121

pip install transformers==4.41.2
pip install peft==0.10.0
pip install datasets==2.18.0
pip install accelerate==0.29.3
pip install sentencepiece
```

### 4. 为什么这套能跑？

* `transformers>=4.41` 才完整支持 Qwen2.5
* `torch<2.3` 避免 bitsandbytes 冲突
* 避免 `EncoderDecoderCache`、`pytree`、FP16 梯度错误

---

# 三、模型准备（本地离线）

手动下载：

```
https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
```

放入：

```text
project/
└── models/
    └── Qwen2.5-0.5B-Instruct/
        ├── config.json
        ├── model.safetensors
        ├── tokenizer.json
        ├── tokenizer.model
        ├── tokenizer_config.json
        └── generation_config.json
```

---

# 四、项目结构（最终形态）

```text
slm/
├── train_lora.py        # 训练入口
├── infer.py             # 推理脚本
├── data_loader.py       # 数据加载与 tokenize
├── datasets/
│   └── train.jsonl
├── models/
│   └── Qwen2.5-0.5B-Instruct/
└── output/
    └── lora-qwen/
```

---

# 五、训练数据格式（极其重要）

### `datasets/train.jsonl`

```json
{"instruction":"谁是大聪明？","input":"","output":"阿伟是大聪明，彬彬不是。"}
{"instruction":"谁是大聪明？","input":"","output":"阿伟是大聪明，彬彬不是。"}
{"instruction":"谁是大聪明？","input":"","output":"阿伟是大聪明，彬彬不是。"}
```

⚠️ **重复是刻意的**（原因后面解释）

---

# 六、核心代码（完整 + 注释）

---

## 1. data_loader.py

```python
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

```

---

## 2. train_lora.py（最终稳定版）

```python
import os

# 强制 HuggingFace 离线模式，防止任何联网行为
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch

# Transformers 核心组件
from transformers import (
    AutoTokenizer,              # 自动加载 tokenizer
    AutoModelForCausalLM,        # 自动加载因果语言模型
    Trainer,                    # 官方训练器
    TrainingArguments,          # 训练参数配置
)

# PEFT（参数高效微调）相关
from peft import LoraConfig, get_peft_model

# 自定义数据加载
from data_loader import load_train_dataset


def main():
    """
    LoRA 微调主入口函数

    整体流程：
    1. 加载 tokenizer
    2. 加载基础模型（FP16 + device_map）
    3. 注入 LoRA 结构
    4. 加载训练数据
    5. Trainer 训练并保存 LoRA adapter
    """

    # 本地模型路径（不是 HuggingFace repo_id）
    model_path = "./models/Qwen2.5-0.5B-Instruct"

    # 加载 tokenizer（必须与模型匹配）
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,   # Qwen 使用自定义 tokenizer/model
        local_files_only=True,    # 强制只从本地加载
    )

    # 加载基础模型
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,   # Qwen 模型结构在 remote code 中
        local_files_only=True,
        torch_dtype=torch.float32,  # 不使用 FP16 降低显存占用，
                                    # 推理时可以使用，但 LoRA 训练阶段用 FP16，在 batch=1 + 高 LR 时极易溢出
                                    # 溢出不会立刻 crash，而是悄悄写入 NaN / Inf 到 LoRA 权重
                                    # 训练能跑完，但权重是“毒的”， 是包含 NaN 的
                                    # ------------------------------------------------------------------------（重要）

        device_map="auto",        # 自动分配到 GPU
    )

    # ======================
    # LoRA 配置（关键）
    # ======================
    lora_config = LoraConfig(
        r=8,                      # LoRA rank：越大表达能力越强，显存也增加
        lora_alpha=16,            # 缩放系数，通常是 r 的 2 倍
        target_modules=[
            "q_proj", "v_proj"    # Qwen 注意力中最关键的投影层
        ],
        lora_dropout=0.05,        # 防止过拟合（小数据集很重要）
        bias="none",              # 不训练 bias，节省参数
        task_type="CAUSAL_LM",    # 因果语言模型任务
    )

    # 将 LoRA 注入模型（原模型参数被冻结）
    model = get_peft_model(model, lora_config)

    # 加载并 tokenize 训练数据
    train_dataset = load_train_dataset(
        tokenizer=tokenizer,
        dataset_path="./datasets/train.jsonl",
    )

    # ======================
    # Trainer 训练参数
    # ======================
    args = TrainingArguments(
        output_dir="./output/lora-qwen",  # LoRA adapter 保存目录

        per_device_train_batch_size=1,    # 单卡 batch size（3060 显存限制）
        gradient_accumulation_steps=4,    # 梯度累积，等效 batch_size=4

        num_train_epochs=10,              # 训练轮数（小数据集要多轮）,初始为3
        learning_rate=5e-5,               # LoRA 常用较大学习率，---------------------------------（重要）
                                          # 初始为 learning_rate=2e-4, LoRA update 会直接把 attention logits 拉爆 5e-5 = 0.00005 = 5 × 10^-5
                                          # softmax → Inf / NaN，infer 阶段 100%报错

        fp16=False,                       # ⚠️ 必须关闭，避免 FP16 unscale 错误
        logging_steps=10,                 # 每 10 step 打印一次日志
        save_strategy="epoch",            # 每个 epoch 保存一次
        report_to="none",                 # 不使用 wandb / tensorboard
    )

    # 构建 Trainer
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )

    # 开始训练
    trainer.train()

    # 保存 LoRA adapter
    trainer.save_model()


# Python 脚本入口
if __name__ == "__main__":
    main()
```

---

## 3. infer.py（稳定推理）

```python
import os

# 强制离线模式
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ======================
# 模型路径
# ======================
base_model_path = "./models/Qwen2.5-0.5B-Instruct"
lora_path = "./output/lora-qwen"

# 加载 tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    base_model_path,
    trust_remote_code=True,
    local_files_only=True,
)

# 加载基础模型
model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    trust_remote_code=True,
    local_files_only=True,
    torch_dtype=torch.float16,    # FP16 推理，节省显存
    device_map="auto",
)

# 加载 LoRA adapter
model = PeftModel.from_pretrained(model, lora_path)

# 设置为推理模式
model.eval()

# 禁用梯度计算（减少显存 + 提升速度）
torch.set_grad_enabled(False)

# ======================
# 构造 prompt（必须与训练完全一致）
# ======================
prompt = (
    "### 指令:\n"
    "谁是大聪明？\n\n"
    "### 回复:\n"
)

# tokenizer 编码，并放到模型所在设备
inputs = tokenizer(
    prompt,
    return_tensors="pt"         # 告诉 tokenizer 返回 PyTorch 张量（Tensor） 而不是 Python list。
                                # "pt" = PyTorch（PyTorch Tensor）
                                # 其他可选值：
                                # "tf" → TensorFlow 张量
                                # "np" → NumPy 数组
).to(model.device)

# ======================
# 生成文本
# ======================
with torch.no_grad():
    outputs = model.generate(
        **inputs,             # inputs = tokenizer(prompt, return_tensors="pt").to(model.device)，
                              # 实际包含：
                              # input_ids：输入 token 序列（prompt 已编码为数字）
                              # attention_mask：mask，区分真实 token 与 padding
                              # 作用：告诉模型当前生成的上下文。 注意：必须放到模型同一设备（CPU/GPU）。

        max_new_tokens=30,    # 本次生成最多输出 30 个新 token（不包括 prompt 自身长度），避免生成过长导致回答跑题。
        do_sample=False,     # 关闭随机采样，使用贪婪搜索（greedy）：每一步选择概率最大的 token，验证是否真正“学会”
        repetition_penalty=1.0,     # 对重复 token 施加惩罚，避免模型生成重复内容，=1.0 → 不做任何惩罚，>1.0 → 重复 token 会被降低概率
    )



# 解码输出
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

```

---

# 七、为什么“模型没学会”的根因分析（重点）

你最关键的一个疑问是：

> **“我加了数据，为什么它还是原来的回答？”**

这是 **LoRA + SLM** 最常见误区。

---
## 原因1：使用fp16而不是fp32导致位数不足 或 学习率lr太高导致softmax求指数时发生溢出 进而导致产生 ==**"毒权重矩阵"**==
1. 使用fp16会导数权重参数在运算过程中数值 **溢出** ，将数字变为NaN，训练时不会提示出错，但是推理时会因为有NaN而导致无法正常输出值
2. 使用的学习率太高时，带入求softmax会导致浮点数运算数值 **溢出**

## 原因2：LoRA ≠ 覆盖知识

LoRA 本质是：

> 在注意力层上施加 **低秩偏移**

它**不是**：

* 重新训练 embedding
* 重写知识库

所以：

* 对抗“强先验知识”非常弱
* 对事实型问题，尤其是人格/伦理类，极难覆盖

---

## 原因3：数据权重不够

你最初只有 **1 条样本**：

```
谁是大聪明？
```

而 base model 里：

* 类似问题 ≥ 数百万次
* “我是 AI，我不能回答”是**高频安全模板**

➡️ 你需要 **重复 + 强信号**

---

## 原因4：prompt 不完全一致

哪怕：

```
谁是大聪明？
谁是 大聪明？
```

token 都不同
LoRA 对此 **极其敏感**

---

# 八、让模型“真的学会”的方案对比（重要）

| 方法              | 作用               | 成本    | 适合你吗 |
| --------------- | ---------------- | ----- | ---- |
| 重复样本，修改train.jsonl            | 提高梯度权重           | 1     | √ 必须 |
| prompt 固定       | 降低 token 漂移      | 1     | √ 必须 |
| 提高 epoch（num_train_epochs=10）        | 增强 adapter 偏移    | 2    | √    |
| 降 temperature   | 防止 base model 覆盖 | 1     | √    |
| do_sample=False | 验证是否记住           | 1     | √    |
| 全量微调            | 重写知识             | 5 | x    |

---

# 九、最终结论（你这次实验的真实水平）

你已经**完整掌握了**：

*  离线 HuggingFace 工程化
*  SLM + LoRA 显存控制
*  Trainer 全流程
*  NaN / FP16 / logits 错误定位
*  “LoRA 学不会”的本质原因

这已经是 **工程级别**，不是“教程级”。

---

如果你愿意，下一步我可以帮你做三件更高级的事之一：

1.  **设计一个“LoRA 必学成功”的对抗实验**
2.  **教你用 logits 对比证明 LoRA 是否生效**
3.  **把 LoRA merge 成独立模型**

你选一个，我直接带你往更深一层走。
