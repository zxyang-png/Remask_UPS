import os
import torch
from add_noise_and_incorrect import NoiseAndIncorrectAugmentor
import json
from datasets import load_dataset
from transformers import AutoTokenizer, AutoConfig, AutoModel
import numpy as np

device = 'cuda'
dataset_name = "HuggingFaceH4/MATH-500"
ds = load_dataset(dataset_name, split='test')
model_name = "GSAI-ML/LLaDA-8B-Instruct"
tok = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=True)
model = AutoModel.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True,
                                  torch_dtype=torch.bfloat16).to(device).eval()
mask_token_id = 126336
t1 = 1.0
r = 0.1
t2=4.0*r*t1*(1.0-t1)
batch_size = 4
augmentor = NoiseAndIncorrectAugmentor(
        tokenizer=tok,
        target_len=1024,  # 缩短长度以便快速测试
        t1=t1,  # 提高概率以便观察效果
        t2=t2,
        mask_token_id=mask_token_id,
        problem_field_name= "problem",
        response_field_name1="solution",  # MATH-500 的答案字段名
        response_field_name2=None,  # *** 设为 None ***
        prefix="<|startoftext|><|start_header_id|>user<|end_header_id|>",
        suffix="<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
    )

ds_augmented = augmentor.apply(ds, batch_size=batch_size)

# -----------------------------------------------------------

# 1. 准备数据和路径
all_input_ids_aug = torch.tensor(ds_augmented['concat_input_ids_aug'], dtype=torch.long)
all_input_ids_original = torch.tensor(ds_augmented['concat_input_ids'], dtype=torch.long)  # 原始正确序列作为标签
all_op_mask = torch.tensor(ds_augmented['op_mask'], dtype=torch.int8)  # 新增：加载 op_mask 矩阵
all_final_probs_list = []

for i in range(0, len(all_input_ids_aug), batch_size):
    # 1) 取当前批次并放到设备
    batch_aug = all_input_ids_aug[i: i + batch_size].to(device, non_blocking=True)
    batch_original = all_input_ids_original[i: i + batch_size].to(device)  # 原始标签 (GPU)
    batch_op_mask = all_op_mask[i: i + batch_size].to(device)  # op_mask (GPU)

    # 2) 前向计算 Logits (使用增强后的序列)
    out = model(input_ids=batch_aug)
    logits = out.logits.detach()  # [B, L, V]

    # 3) 确定需要计算概率的位置 (op_mask == -1 的位置)
    is_neg1_masked = (batch_op_mask == -1)  # [B, L]

    # 4) 计算 Softmax 概率
    probabilities = torch.softmax(logits, dim=-1)  # [B, L, V]

    # 5) 提取正确 token 的概率 (Batch Optimized)

    # 5.1) 使用 torch.gather 提取正确 token 的概率
    # target_indices形状: [B, L, 1]
    target_indices = batch_original.unsqueeze(2)

    # correct_probs_all 形状: [B, L]
    correct_probs_all = torch.gather(probabilities, 2, target_indices).squeeze(2)

    # 5.2) 仅保留 -1 Masked 位置的概率
    # 将非 -1 位置的概率设置为 0，然后提取有效值
    # 注意：这里我们只关心 -1 Mask 的位置，所以使用 is_neg1_masked 掩码
    masked_probs_tensor = correct_probs_all * is_neg1_masked.float()  # [B, L]

    # 6)
    is_0or1_masked = (batch_op_mask == 0) | (batch_op_mask == 1)
    clean_probs_tensor = torch.where(
        is_0or1_masked,
        torch.tensor(1.0, dtype=masked_probs_tensor.dtype, device=device),  # 如果为 True，赋值 1.0
        masked_probs_tensor                                          # 如果为 False，保持原始值（即 -1 掩码概率或 0）)
    )

    is_2_masked = (batch_op_mask == 2)
    final_probs_tensor = torch.where(
        is_2_masked,
        torch.tensor(0.0, dtype=clean_probs_tensor.dtype, device=device), # 如果是 2，置为 0.0
        clean_probs_tensor                                               # 否则，保留当前值
    )

    all_final_probs_list.append(final_probs_tensor.cpu())

    # 8) 立即释放张量，清显存
    # 释放所有 GPU 上的张量
    del out, logits, probabilities, batch_aug, batch_original, batch_op_mask, correct_probs_all, masked_probs_tensor, clean_probs_tensor, final_probs_tensor

final_results_tensor = torch.cat(all_final_probs_list, dim=0)

# 1. 定义保存路径和文件名
save_dir = "/tmp/UPS/UPS_inputs"  # 建议使用一个明确的目录
safe_dataset_name = dataset_name.replace('/', '_') # 将 "HuggingFaceH4/MATH-500" 变为 "HuggingFaceH4_MATH-500"
filename = f"{safe_dataset_name}_{t1}_{r}.pt" # <-- 加上 .pt 扩展名！
save_path = os.path.join(save_dir, filename)

# 确保目标目录存在
os.makedirs(save_dir, exist_ok=True)

# 2. 构造一个字典来打包所有需要保存的张量
# 这样加载时可以清楚地知道哪个张量对应哪个数据
data_to_save = {
    "inputs": all_input_ids_aug.cpu(),  # 确保在保存前转移到 CPU
    "labels": final_results_tensor.cpu(),
    "masks": all_op_mask.cpu(),
    "description": "Logits processed to final probability/score tensor (1.0 for correct, [0,1] for masked, 0.0 for incorrect)."
}
torch.save(data_to_save, save_path)
print("成功保存")
