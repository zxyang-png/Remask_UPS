import os
import torch
from ..train_UPS.add_noise_and_incorrect import NoiseAndIncorrectAugmentor
import json
from datasets import load_dataset
from transformers import AutoTokenizer, AutoConfig, AutoModel

dataset_name = "HuggingFaceH4/MATH-500"
ds = load_dataset(dataset_name,split='test')
model_name = "GSAI-ML/LLaDA-8B-Instruct"
tok = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=True)

mask_token_id = 126336
t1 = 1.0
r = 0
t2 = 0
batch_size = 32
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

# --- 要保存的列名 ---
cols_to_save = ['concat_input_ids_aug', 'concat_input_ids', 'op_mask']

# --- 检查列是否存在 ---
missing_cols = [col for col in cols_to_save if col not in ds_augmented.column_names]
if missing_cols:
    raise ValueError(f"错误: 数据集 'ds_augmented' 中缺少以下列: {missing_cols}。"
                     f"请检查 NoiseAndIncorrectAugmentor.apply 方法是否移除了这些列，"
                     f"特别是 'concat_input_ids'。")

# --- 1. 定义保存路径和文件名 ---
save_dir = r"/Data/LoRA_LLaDA_8B_Instruct_Math500"  # 您可以修改为您想要的目录
safe_dataset_name = dataset_name.replace('/', '_')
filename = f"{safe_dataset_name}_{t1}_{r}.pt"
save_path = os.path.join(save_dir, filename)

# 确保目标目录存在
os.makedirs(save_dir, exist_ok=True)
print(f"准备将数据保存到: {save_path}")

# --- 2. 提取数据、转换为张量并打包 ---

print("正在提取列数据...")
# 从 Dataset 中获取列数据 (通常是列表形式)
input_ids_aug_list = ds_augmented['concat_input_ids_aug']
input_ids_orig_list = ds_augmented['concat_input_ids']
op_mask_list = ds_augmented['op_mask']

print("正在转换为 PyTorch 张量 (在 CPU 上)...")
# 转换为 PyTorch 张量
# input ids 通常是 Long 类型
input_ids_add_noise_tensor = torch.tensor(input_ids_aug_list, dtype=torch.long)
input_ids_orig_tensor = torch.tensor(input_ids_orig_list, dtype=torch.long)
# op_mask 包含 -1, 0, 1
op_mask_tensor = torch.tensor(op_mask_list, dtype=torch.int8) # 使用 int8 节省空间

# 创建要保存的字典
data_to_save = {
    'input_ids_add_noise_tensor': input_ids_add_noise_tensor,
    'input_ids_orig_tensor': input_ids_orig_tensor, # 原始 (未增强) 的拼接后 IDs
    'op_mask': op_mask_tensor, # 操作掩码 (-1, 0, 1)
    'description': 'Augmented data including original IDs, augmented IDs, and op_mask.'
}
print("张量转换完成。")

# --- 3. 使用 torch.save() 保存文件 ---
print("正在保存文件...")
torch.save(data_to_save, save_path)
print(f"数据成功保存到: {save_path}")
print("   保存的内容:")
for key, tensor in data_to_save.items():
    if isinstance(tensor, torch.Tensor):
        print(f"    - '{key}': 形状={tensor.shape}, 类型={tensor.dtype}")
    else:
        print(f"    - '{key}': {tensor}")


