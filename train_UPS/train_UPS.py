import glob
import os
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch.optim import AdamW
from tqdm import tqdm
from SELF_REFLECTIVE_RE_MASKING_FOR_DIFFUSION_LANGUAGE_MODELS.models.UPS_model import UPSModel, ModelConfig


def loadDataset(data_dir=None, batch_size=32, train_split_ratio=0.8):
    """
    加载一个目录中所有 .pt 文件, 将它们合并,
    然后划分训练集和测试集, 并创建 DataLoader。

    Args:
        data_dir (str): 包含所有 .pt 文件的目录路径。
        batch_size (int): 批次大小。
        train_split_ratio (float): 训练集所占比例 (0 到 1 之间)。

    Returns:
        tuple: (train_dataloader, test_dataloader)
    """
    print(f"--- 开始加载数据 ---")
    print(f"目标目录: {data_dir}")

    # --- 1. 查找所有 .pt 文件 ---
    # 根据您的图片，文件名前缀是 "HuggingFaceH4_MATH-500_"
    file_pattern = os.path.join(data_dir, "HuggingFaceH4_MATH-500_*.pt")
    data_files = sorted(glob.glob(file_pattern))  # 使用 glob 查找所有匹配的文件，并排序

    if not data_files:
        raise FileNotFoundError(f"在目录 '{data_dir}' 中未找到匹配 '{file_pattern}' 的文件。")

    print(f"找到了 {len(data_files)} 个数据文件。")

    # --- 2. 循环加载并聚合数据 ---
    # 创建空列表来收集所有文件的张量
    all_input_ids = []
    all_final_probs = []
    all_pr_masks = []

    for file_path in data_files:
        print(f"  - 正在加载文件: {os.path.basename(file_path)} ...")
        try:
            loaded_data = torch.load(file_path, map_location='cpu')

            # 检查所需键是否存在
            if "inputs" not in loaded_data or "labels" not in loaded_data or "masks" not in loaded_data:
                print(
                    f"    警告: 文件 {file_path} 缺少一个或多个必需的键 ('input_ids_aug', 'final_probs', 'pr_mask')。跳过此文件。")
                continue

            # 将张量添加到列表中
            all_input_ids.append(loaded_data["inputs"])
            all_final_probs.append(loaded_data["labels"])
            all_pr_masks.append(loaded_data["masks"])

        except Exception as e:
            print(f"    警告: 加载或处理文件 {file_path} 时出错: {e}。跳过此文件。")

    if not all_input_ids:
        raise ValueError("没有成功加载任何数据。请检查文件内容和格式。")

    # --- 3. 合并所有张量 ---
    print("所有文件加载完毕。正在合并张量...")
    # 使用 torch.cat 将列表中的所有张量沿维度 0 (批次维度) 拼接起来
    full_input_ids = torch.cat(all_input_ids, dim=0)
    full_final_probs = torch.cat(all_final_probs, dim=0)
    full_pr_masks = torch.cat(all_pr_masks, dim=0)

    # --- 4. 转换类型 (与您原代码一致) ---
    full_input_ids = full_input_ids.long()
    full_final_probs = full_final_probs.float()
    full_pr_masks = full_pr_masks.bool()

    print(f"  - 合并后 input_ids shape: {full_input_ids.shape}")
    print(f"  - 合并后 final_probs shape: {full_final_probs.shape}")
    print(f"  - 合并后 pr_masks shape: {full_pr_masks.shape}")

    # --- 5. 创建完整数据集 (与您原代码一致) ---
    full_dataset = TensorDataset(full_input_ids, full_final_probs, full_pr_masks)
    total_size = len(full_dataset)
    print(f"  - 合并后总数据集大小: {total_size}")

    # --- 6. 划分训练集和测试集 (与您原代码一致) ---
    train_size = int(total_size * train_split_ratio)
    test_size = total_size - train_size
    print(f"  - 正在划分为 训练集 ({train_size}) 和 测试集 ({test_size})...")

    # 使用 random_split 进行划分
    train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])

    # --- 7. 创建 DataLoaders (与您原代码一致) ---
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)  # 测试集通常不 shuffle

    print("  - DataLoaders 创建成功。")
    print("--- 数据加载完成 ---")

    return train_dataloader, test_dataloader


def train_ups_model():
    # 参数设置
    seq_len = 1024
    batch_size = 8
    eval_batch_size = 16
    num_epochs = 1
    lr = 1e-4
    train_split = 0.9
    data_file = r"D:\WhaleLearning\Data\UPS_inputs"
    output_dir = r"D:\WhaleLearning\SELF_REFLECTIVE_RE_MASKING_FOR_DIFFUSION_LANGUAGE_MODELS\models\UPS_Checkpoints" # 不再需要保存目录
    os.makedirs(output_dir, exist_ok=True) # 不再需要创建目录

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 数据加载
    train_dataloader, test_dataloader = loadDataset(
        data_dir=data_file,
        batch_size=batch_size,
        train_split_ratio=train_split
    )
    test_dataloader = DataLoader(test_dataloader.dataset, batch_size=eval_batch_size, shuffle=False)

    # 模型配置与实例化
    ups_config = ModelConfig(
        d_model=1024,
        n_layers=4,
        n_heads=16,
        effective_n_kv_heads=16,
        vocab_size=126464, # <<< 再次确认这个值是否正确！
    )
    model = UPSModel(config=ups_config).to(device)
    print(f"Model created with {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters.")

    # 优化器和损失函数 (假设 MSELoss 合适)
    optimizer = AdamW(model.parameters(), lr=lr)
    criterion = nn.MSELoss(reduction="none")
    print("Using MSELoss for training.")

    # --- 训练与评估循环 ---

    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch+1}/{num_epochs} ---")

        # --- 训练阶段 ---
        model.train()
        total_train_loss = 0.0
        train_pbar = tqdm(train_dataloader, desc=f"Training Epoch {epoch+1}")

        for input_ids, labels, pr_mask in train_pbar:
            input_ids = input_ids.to(device)
            labels = labels.to(device).float()
            pr_mask = pr_mask.to(device)

            logits = model(input_ids)
            loss_matrix = criterion(logits, labels)

            # 只计算 pr_mask == 0 的部分
            mask = (pr_mask == 0).float()
            loss = (loss_matrix * mask).sum() / mask.sum().clamp(min=1.0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            train_pbar.set_postfix(train_loss=loss.item())

        avg_train_loss = total_train_loss / len(train_dataloader)
        print(f"Epoch {epoch+1} Average Training Loss: {avg_train_loss:.4f}")

        # --- 评估阶段 ---
        model.eval()
        total_test_loss = 0.0
        test_pbar = tqdm(test_dataloader, desc=f"Evaluating Epoch {epoch+1}")

        with torch.inference_mode():
            for input_ids, labels, pr_mask in test_pbar:
                input_ids = input_ids.to(device)
                labels = labels.to(device).float()
                pr_mask = pr_mask.to(device)

                logits = model(input_ids)
                loss_matrix = criterion(logits, labels)
                mask = (pr_mask == 0).float()
                loss = (loss_matrix * mask).sum() / mask.sum().clamp(min=1.0)

                total_test_loss += loss.item()
                test_pbar.set_postfix(test_loss=loss.item())

        avg_test_loss = total_test_loss / len(test_dataloader)
        print(f"Epoch {epoch+1} Average Test Loss: {avg_test_loss:.4f}")

    print("\n--- Training Finished ---")
    best_model_path = os.path.join(output_dir, "ups_model_best.pt")
    # 保存模型的状态字典
    torch.save(model.state_dict(), best_model_path)
    print("模型训练完成，本次运行保存模型。")


if __name__ == "__main__":
    train_ups_model()