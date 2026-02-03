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
