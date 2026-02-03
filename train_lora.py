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
