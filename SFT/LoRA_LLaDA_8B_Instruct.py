import json
from transformers import AutoTokenizer, AutoModel
from peft import LoraConfig, get_peft_model, TaskType
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer # AutoModel is not needed here
from peft import LoraConfig, get_peft_model # TaskType might not be needed or correct
from tqdm import tqdm
import torch.nn.functional as F
import os
import glob # 导入 glob 库来查找文件
# --- 导入 Accelerate ---
from accelerate import Accelerator
from accelerate.logging import get_logger
# Model loading with LoRA integration
model_name="GSAI-ML/LLaDA-8B-Instruct"
def load_ups_model_with_lora(model_name):
    #Load toenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, padding_side="right", trust_remote_code=True, use_fast=True
    )

    # Load model
    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    # LoRA configuration
    lora_config = LoraConfig(
        r=64, #添加的新矩阵的秩
        lora_alpha=128, #缩放因子,LoRA的输出会先乘以 $\frac{\alpha}{r}$
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    # Applying LoRA model
    model = get_peft_model(model, lora_config)
    # model = model.to(torch.bfloat16)  # Cast fp32 lora params to bf16

    return tokenizer, model


# --- 数据加载函数 (已修改) ---
def load_processed_data(data_dir=None, batch_size=16):
    """
    从指定目录加载所有预处理好的 .pt 文件，
    合并它们，添加加噪比率 t1，并创建 DataLoader。
    """
    print(f"从以下目录加载所有 .pt 数据: {data_dir}")
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"数据目录未找到: {data_dir}")

    # 查找所有匹配的文件
    # 根据您的图片，文件名格式为 ..._t1_r.pt (r=0)
    file_pattern = os.path.join(data_dir, "HuggingFaceH4_MATH-500_*_0.pt")
    data_files = sorted(glob.glob(file_pattern))  # 排序以确保加载顺序一致

    if not data_files:
        raise FileNotFoundError(f"在 '{data_dir}' 中未找到匹配 '{file_pattern}' 的文件。")

    print(f"找到了 {len(data_files)} 个数据文件。")

    # 用于收集所有数据的列表
    all_input_ids_aug = []
    all_input_ids_orig = []
    all_loss_masks = []
    all_actual_ratios = []

    for file_path in data_files:
        filename = os.path.basename(file_path)
        print(f"  - 正在加载: {filename} ...")

        # 在 CPU 上加载以节省 GPU 显存
        loaded_data = torch.load(file_path, map_location='cpu')

        # 检查必要的键是否存在
        required_keys = ['input_ids_add_noise_tensor', 'input_ids_orig_tensor', 'op_mask']
        if not all(key in loaded_data for key in required_keys):
            print(f"    警告: 文件 {filename} 缺少必需的键。跳过此文件。")
            continue

        # 提取张量
        input_ids_aug = loaded_data['input_ids_add_noise_tensor'].long()
        input_ids_orig = loaded_data['input_ids_orig_tensor'].long()
        op_mask = loaded_data['op_mask'].long()

        # --- 关键修改：计算实际加噪比例 ---
        # 1. 计算 loss_mask (op_mask == -1)
        loss_mask = (op_mask == -1).float()  # [N, L]

        # 2. 计算每条样本的 -1 数量
        count_neg_1 = loss_mask.sum(dim=1)  # [N]

        # 3. 计算每条样本的 0 数量
        count_0 = (op_mask == 0).sum(dim=1).float()  # [N]

        # 4. 计算分母 (0 的数量 + -1 的数量)
        sum_0_and_neg_1 = count_0 + count_neg_1

        # 5. 处理分母为 0 的情况 (避免除以零，例如某个样本完全没有 solution/padding)
        #    如果分母为 0，我们将比例设为 0 (或 NaN，取决于您的定义)
        #    使用 torch.where 避免原地修改
        actual_ratios = torch.where(
            count_neg_1 > 0,
            sum_0_and_neg_1 / count_neg_1,  # 计算实际比例
            torch.tensor(0.0)  # 分母为 0 时的默认值
        )

        # 创建目标标签 (loss_mask)
        loss_mask = (op_mask == -1).float()  # op_mask == -1 的位置为 1.0

        # 添加到总列表
        all_input_ids_aug.append(input_ids_aug)
        all_input_ids_orig.append(input_ids_orig)
        all_loss_masks.append(loss_mask)
        all_actual_ratios.append(actual_ratios) # 实际比例

    print("所有文件加载完毕，正在合并张量...")

    # 将列表中的所有张量合并成一个大张量
    final_input_ids_aug = torch.cat(all_input_ids_aug, dim=0)
    final_input_ids_orig = torch.cat(all_input_ids_orig, dim=0)
    final_loss_masks = torch.cat(all_loss_masks, dim=0)
    final_actual_ratios = torch.cat(all_actual_ratios, dim=0)

    print(f"数据合并完成。总样本数: {len(final_input_ids_aug)}")

    # 创建 TensorDataset 和 DataLoader
    # 现在 dataset 包含 4 个元素
    dataset = TensorDataset(
        final_input_ids_aug,
        final_input_ids_orig,
        final_loss_masks,
        final_actual_ratios  # 添加 t1 比率
    )

    # DataLoader 会在每个 epoch 自动打乱 (shuffle=True)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    print("DataLoader 创建完成 (包含 实际加噪 比率, 已启用 shuffle)。")
    return dataloader


# --- 训练函数 ---
def train():

    # --- 1. 初始化 Accelerator ---
    # bf16=True 假设您的 GPU 支持 (如 A100/H100/4090)
    # 如果不支持，Accelerator 会自动降级为 fp16 或 fp32
    accelerator = Accelerator(mixed_precision="bf16")
    # 使用 Accelerator 的日志记录器
    logger = get_logger("train")

    # --- 参数配置 ---
    data_file = r"/tmp/UPS/LoRA_LLaDA_8B_Instruct_Math500"  # 您保存的文件路径
    # data_file = r"D:\WhaleLearning\Data\LoRA_LLaDA_8B_Instruct_Math500"  # 您保存的文件路径
    output_dir = r"/tmp/UPS/LoRA_LLaDA_8B_Adapter_Output_low_lr"  # LoRA 适配器保存路径
    batch_size = 3  # 根据您的 GPU 显存调整 (LLaDA 8B LoRA 可能需要较小 batch size)
    num_epochs = 1  # 训练轮数
    lr = 1e-5  # LoRA 训练常用的学习率

    # 移除 device 定义, accelerator.device 会自动处理
    # device = torch.device(...)
    logger.info(f"使用设备: {accelerator.device}")
    print(accelerator.device)
    logger.info(f"分布式状态: {accelerator.state}")
    print(accelerator.state)
    logger.info(f"Num processes: {accelerator.num_processes}")
    print(accelerator.num_processes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # --- 加载数据 ---
    dataloader = load_processed_data(data_dir=data_file, batch_size=batch_size)

    # 加载带 LoRA 的 UPSModel
    tokenizer, model = load_ups_model_with_lora(model_name)
    model = model.to(device)

    # --- 优化器和损失函数 ---
    optimizer = AdamW(model.parameters(), lr=lr)  # AdamW 通常用于 Transformer
    # reduction='none' 以便我们可以手动应用 mask

    # --- 2. 使用 Accelerator 准备所有组件 ---
    model, optimizer, dataloader = accelerator.prepare(
        model, optimizer, dataloader
    )

    # --- 训练循环 ---
    if accelerator.is_main_process:
        logger.info("\n--- 开始训练 ---")
    model.train()  # 设置模型为训练模式

    # --- 用于存储损失的列表 ---
    batch_losses = []  # 存储每个 batch 的 loss
    epoch_avg_losses = []  # 存储每个 epoch 的平均 loss

    for epoch in range(num_epochs):
        total_loss = 0.0
        masked_tokens_count = 0  # 记录实际计算损失的 token 数量
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}",
                    disable=not accelerator.is_main_process)

        for batch_data in pbar:
            # 从 dataloader 获取数据并移动到设备
            input_ids_aug, input_ids_orig, loss_mask, actual_ratios = [item.to(accelerator.device) for item in batch_data]

            outputs = model(input_ids=input_ids_aug)
            logits = outputs.logits  # [B, L, V]

            # 2) 用交叉熵（token 分类），不是 BCE
            B, L, V = logits.shape

            # 先展平成 [B*L, V] 对 [B*L]，reduction='none' 以便逐 token 加权
            loss_matrix = F.cross_entropy(
                logits.view(-1, V),  # [B*L, V]
                input_ids_orig.view(-1),  # [B*L]  (整数token id)
                reduction="none"
            ).view(B, L)

            # 4. 应用掩码到损失矩阵
            actual_ratios_expanded = actual_ratios.unsqueeze(1)
            masked_loss_matrix = actual_ratios_expanded * loss_matrix * loss_mask

            # 5. 计算平均损失 (只在被 mask 的位置上)
            # 对掩码求和，得到当前批次中被 mask 的 token 总数
            num_masked_tokens = loss_mask.sum()

            if num_masked_tokens > 0:
                # 对被 mask 的损失求和，然后除以被 mask 的 token 数量
                loss = masked_loss_matrix.sum() / num_masked_tokens
            else:
                # 如果当前批次没有被 mask 的 token，则损失为 0
                loss = torch.tensor(0.0, device=device)  # 或者 continue 跳过这个 batch

            # 6. 反向传播和优化
            optimizer.zero_grad()
            if num_masked_tokens > 0:  # 只有在有损失时才反向传播
                loss.backward()
                optimizer.step()

                if accelerator.is_main_process:
                    batch_losses.append(loss.item())

                # --- 6. 聚合所有 GPU 的统计数据 ---
                # 使用 accelerator.gather 收集所有卡上的总损失和总 token 数
                batch_total_loss = accelerator.gather(masked_loss_matrix.sum())
                batch_masked_tokens = accelerator.gather(num_masked_tokens)

                total_loss += batch_total_loss.sum().item()
                masked_tokens_count += batch_masked_tokens.sum().item()
                # ---------------------------------

                if accelerator.is_main_process:
                    pbar.set_postfix(masked_loss=loss.item() if num_masked_tokens > 0 else 0.0)

            # 更新进度条显示 (显示当前 batch 的平均 masked loss)
            pbar.set_postfix(masked_loss=loss.item() if num_masked_tokens > 0 else 0.0)

        # 计算整个 epoch 的平均 masked loss
        avg_epoch_loss = total_loss / masked_tokens_count if masked_tokens_count > 0 else 0.0
        # --- 7. 只在主进程打印和记录 ---
        if accelerator.is_main_process:
            epoch_avg_losses.append(avg_epoch_loss)
            logger.info(f"Epoch {epoch + 1} Average Masked Loss: {avg_epoch_loss:.4f}")
        # ------------------------------

    # --- 8. 训练完成后的保存和绘图 (只在主进程) ---
    if accelerator.is_main_process:
        logger.info("\n--- 训练完成 ---")
        logger.info(f"正在将 LoRA 适配器保存到: {output_dir}...")

        os.makedirs(output_dir, exist_ok=True)

        # --- 9. 解包模型 (Unwrap) ---
        # 保存时，需要保存 PEFT 包装下的原始模型
        unwrapped_model = accelerator.unwrap_model(model)
        unwrapped_model.save_pretrained(output_dir)
        # ---------------------------

        tokenizer.save_pretrained(output_dir)
        logger.info(f"适配器 (Adapter) 和分词器 (Tokenizer) 已成功保存到: {output_dir}")

        # --- 10. 保存损失 JSON (不变) ---
        logger.info("\n--- 正在保存损失数据 ---")
        losses_to_save = {
            "batch_losses": batch_losses,
            "epoch_avg_losses": epoch_avg_losses
        }
        loss_save_path = os.path.join(output_dir, "training_losses.json")
        with open(loss_save_path, 'w', encoding='utf-8') as f:
            json.dump(losses_to_save, f, indent=4, ensure_ascii=False)
        logger.info(f"原始损失数据已保存到: {loss_save_path}")



# --- 主程序入口 ---
if __name__ == "__main__":
    train()
