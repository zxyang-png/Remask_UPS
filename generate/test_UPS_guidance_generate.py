import torch
import numpy as np
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from SELF_REFLECTIVE_RE_MASKING_FOR_DIFFUSION_LANGUAGE_MODELS.models.UPS_model import UPSModel, ModelConfig

import logging
from logging.handlers import RotatingFileHandler
import os
# -------------------------
# Logging setup
# -------------------------
def init_logger(log_dir="./logs", log_name="ups_generate.log", level=logging.INFO):
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_name)

    logger = logging.getLogger("UPS")
    logger.setLevel(level)
    logger.propagate = False

    # 清空旧 handler（避免重复）
    for h in list(logger.handlers):
        logger.removeHandler(h)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 覆盖写入（mode='w'），只写文件
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    file_handler.setLevel(level)
    logger.addHandler(file_handler)

    # 如需同时打印到控制台，取消下面三行注释
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    logger.info(f"Logging (overwrite) to {log_path}")
    return logger

@torch.no_grad()  # 关键：在推理时禁用梯度计算
def ups_score_sequence(model, input_ids, attention_mask):
    """
    使用训练好的 UPSModel 对单个文本字符串进行评分。
    """
    model.eval()  # 确保模型处于评估模式
    device = next(model.parameters()).device  # 获取模型所在的设备

    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device) # (可选)

    # 2. 模型推理
    # 假设模型只需要 input_ids
    # 如果您的 UPSModel forward 方法接受 attention_mask，请传入
    scores = model(input_ids, attention_mask)  # [B, L]

    return scores

def get_num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    '''
    在逆向过程中（例如去噪），时间间隔 [0, 1] 被均匀离散化为 steps 个区间。
    此外，由于（假设的）LLaDA 模型采用线性噪声调度（如 Eq. (8) 定义），
    每一步预期转换（例如，去噪或加噪）的 token 数量应该是恒定的。

    本函数旨在预先计算出在逆向过程的每一步中，需要转换的 token 数量。
    它将总的 mask 数量尽可能均匀地分配到 'steps' 步中。
    '''

    # --- 1. 计算每个样本中被 mask 的 token 总数 ---
    # mask_index 是一个形状为 [B, L] (批次大小, 序列长度) 的张量，值为 0 或 1
    # dim=1 表示沿着序列长度 L 的维度求和
    # keepdim=True 保持维度，使得 mask_num 的形状为 [B, 1]，而不是 [B]
    # 示例：如果一个样本有 103 个 token 被 mask，mask_num[i] 就是 [103]
    mask_num = mask_index.sum(dim=1, keepdim=True)

    # --- 2. 计算平均分配到每一步的 "基础" 数量 ---
    # 使用整数除法 (//) 得到每个步骤至少应分配多少 token
    # 示例：103 个 token / 10 步 = 10 (base)
    base = mask_num // steps

    # --- 3. 计算无法被平均分配的 "剩余" 数量 ---
    # 使用模运算 (%) 得到剩余的 token 数
    # 示例：103 个 token % 10 步 = 3 (remainder)
    remainder = mask_num % steps

    # --- 4. 初始化 token 分配张量 ---
    # 创建一个形状为 [B, steps] 的全零张量
    # 然后，将其所有元素初始化为 "基础" 数量 (base)
    # 示例 (B=1, steps=10, base=10):
    #   [[10, 10, 10, 10, 10, 10, 10, 10, 10, 10]]
    num_transfer_tokens = torch.zeros(
        mask_num.size(0),  # 批次大小 B
        steps,  # 总步数
        device=mask_index.device,  # 确保张量在同一设备上
        dtype=torch.int64  # 使用整数类型
    ) + base

    # --- 5. 分配剩余的 token ---
    # 遍历批次中的每个样本 (因为每个样本的 remainder 可能不同)
    for i in range(mask_num.size(0)):
        # 获取当前样本的剩余 token 数 (remainder[i] 是一个 [1] 的张量)
        # 例如：remainder[i] = tensor([3])

        # 将这 'remainder' 个 token 逐个分配给前 'remainder' 个步骤
        # num_transfer_tokens[i, :remainder[i]] 选中了第 i 个样本的前 remainder[i] 步
        # += 1 给这些步骤的 token 数量加 1
        # 示例 (remainder=3):
        #   [10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
        # 变为:
        #   [11, 11, 11, 10, 10, 10, 10, 10, 10, 10]
        # 这样总和就是 103，且分配得尽可能均匀
        num_transfer_tokens[i, :remainder[i]] += 1

    # --- 6. 返回最终的分配方案 ---
    # 形状为 [B, steps]，每一行代表一个样本在每一步应该转换的 token 数量
    return num_transfer_tokens


@torch.no_grad()
def generate(model, ups_model, tokenizer, prompt, attention_mask=None, steps=128, gen_length=1024, block_length=1024, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336, padding_id= 126081, logits_eos_inf=False,
             confidence_eos_eot_inf=False,logger: logging.Logger = None,):
    '''
    Args:
        model: Mask 预测器 (即您训练的 UPSModel 或类似模型)。
        prompt: 输入的提示序列，形状为 (1, L_prompt) 的张量。
        attention_mask: 提示序列的注意力掩码，形状 (1, L_prompt)，用于处理 prompt 中的 padding。
        steps: 总的采样步数 (迭代次数)。
        gen_length: 要生成的答案的目标长度 (L_gen)。
        block_length: 块长度。如果 L_gen=128, L_block=128, 则为“一次性”生成 (在128步内)。
                      如果 L_gen=128, L_block=32, 则为半自回归：先生成32个, 再生成32个, ...
        temperature: 分类分布采样的温度。 temperature=0. 通常意味着贪婪采样 (argmax)。
        cfg_scale: 无监督的分类器自由指导 (CFG) 强度。 0. 表示禁用。
        remasking: 重掩码策略。 'low_confidence' (低置信度) 或 'random' (随机)。
        mask_id: [MASK] 标记的 token ID (例如 126336)。
        logits_eos_inf: 是否将 EOS token (句子结尾) 的 logits 设为负无穷。详见 LLaDA 附录 B.4。
        confidence_eos_eot_inf: 是否将 EOS 和 EoT (文本结尾) token 的 *置信度* 设为负无穷。详见 LLaDA 附录 B.4。
    '''
    logger = logger or logging.getLogger("UPS")

    # 1. 初始化目标序列 x
    # 创建一个形状为 (B, L_prompt + L_gen) 的完整张量
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    # 将 x 的前半部分 (prompt 区域) 替换为用户提供的 prompt 内容
    x[:, :prompt.shape[1]] = prompt.clone()
    # 2. 准备注意力掩码
    if attention_mask is not None:
        # 如果 prompt 有掩码 (例如因为 padding)，则扩展该掩码以覆盖整个生成长度
        # 新生成的部分用全 1 填充，表示这些位置都应该被注意到
        attention_mask = torch.cat([attention_mask,
                                    torch.ones((prompt.shape[0], gen_length), dtype=attention_mask.dtype,
                                               device=model.device)], dim=-1)

    # 创建一个布尔掩码，标记所有非 [MASK] 的位置 (即 prompt token 的位置)
    prompt_index = (x != mask_id)
    attention_mask_ups = (x != mask_id) & (x != padding_id)

    # 3. 计算块 (Blocks) 和步数
    # 确保总生成长度可以被块长度整除
    assert gen_length % block_length == 0
    # 计算总共需要多少个生成块
    num_blocks = gen_length // block_length  # 例如 128 / 32 = 4 个块

    # 确保总步数可以被块数整除
    assert steps % num_blocks == 0
    # 计算 *每个块* 内部要迭代多少步
    steps = steps // num_blocks  # 例如 128 步 / 4 块 = 每块 32 步

    # --- 4. 开始半自回归循环 (逐块生成) ---
    for num_block in range(num_blocks):

        # --- 4.1 计算当前块需要转换的 token 总数 ---
        # (假设原始代码的 '...length:]' 是 '...length]' 的拼写错误)
        # 找出 *当前块* 中所有 [MASK] 的位置
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (
                    num_block + 1) * block_length] == mask_id)

        # 调用辅助函数，计算在 `steps` 步内，每一步需要转换 (demask) 多少个 token
        # 返回形状 [B, steps]
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        # --- 4.2 在当前块上开始迭代去噪/预测 ---
        for i in range(steps):

            # (在每一步开始时) 重新计算整个序列 x 中所有剩余 [MASK] 的位置
            mask_index = (x == mask_id)

            # --- 4.3 (可选) Classifier-Free Guidance (CFG) ---
            if cfg_scale > 0.:
                # 如果启用 CFG (cfg_scale > 0)
                # a) 创建一个 "无条件" (unconditional) 的输入 `un_x`
                un_x = x.clone()
                # 将 `un_x` 中的 prompt 部分也用 [MASK] 替换掉
                un_x[prompt_index] = mask_id

                # b) 将 "有条件" (x) 和 "无条件" (un_x) 拼成一个批次
                x_ = torch.cat([x, un_x], dim=0)
                if attention_mask is not None:
                    # 同样复制 attention_mask
                    attention_mask_ = torch.cat([attention_mask, attention_mask], dim=0)

                # c) 执行一次模型前向传播，同时获取有条件和无条件的 logits
                logits = model(x_, attention_mask=attention_mask_).logits

                # d) 将输出的 logits 拆分回两部分
                logits, un_logits = torch.chunk(logits, 2, dim=0)

                # e) 应用 CFG 公式 (LLaDA 的特定实现)
                # z = z_uncond + (scale + 1) * (z_cond - z_uncond)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                # 如果不使用 CFG，则只执行一次标准的有条件前向传播
                logits = model(x, attention_mask=attention_mask).logits

            # --- 4.4 处理 Logits 和 采样 (Gumbel-Argmax) ---

            # (可选) 将 EOS (126081) token 的 logit 强制设为负无穷，防止模型提前停止
            if logits_eos_inf:
                logits[:, :, 126081] = -torch.inf

            # 通过 argmax 从加噪的 logits 中选择最可能的 token
            # 这等效于 Gumbel-Max 采样
            # x0 是模型对 *所有* 位置 (包括 prompt) 的 "完整" 预测
            x0 = torch.argmax(logits, dim=-1)  # 形状: [B, L]

            # --- 4.5 计算置信度 (Confidence) 用于重掩码 ---

            # (可选) 在计算置信度时，忽略 EOS 和 EoT token
            if confidence_eos_eot_inf:
                # (代码原文如此) 将 *加噪后* 的 logits 的 EOS 设为 -inf，
                # 并将 *原始* logits 的 EoT (126348) 设为 -inf
                # (这可能是拼写错误，也许两者都应在 logits_with_noise 上操作)
                logits[:, :, 126081] = logits[:, :, 126348] = -torch.inf

            if remasking == 'low_confidence':
                # 如果使用“低置信度”重掩码策略
                # 1. 计算 *原始* logits (未经 Gumbel 噪声) 的 Softmax 概率
                p = F.softmax(logits, dim=-1)  # 形状: [B, L, V]

                # 2. 从概率矩阵 p 中，提取出我们刚预测的 token (x0) 对应的概率
                # 这就是模型对 x0 预测的“置信度”
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)  # 形状: [B, L]

            elif remasking == 'random':
                # 如果使用“随机”重掩码策略
                # 则置信度 x0_p 直接由 [0, 1] 均匀分布的随机数替代
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)

            elif remasking == 'ups':
                score = ups_score_sequence(ups_model, x0, attention_mask_ups)

                # 1. 获取总序列长度 L
                B, L = score.shape
                # 2. 计算末尾 gen_length 切片的起始索引
                #    (例如: L=10, gen_length=6, start_index = 4)
                start_index = L - gen_length
                # 3. 仅获取每行末尾 gen_length 的部分
                #    形状: [B, gen_length]
                score_suffix = score[:, -gen_length:]
                # 4. 在这个切片上执行 topk
                #    topk_relative_indices 是相对于 *切片* 的索引 (值在 0 到 gen_length-1 之间)
                #    形状: [B, k]
                k = (i+1) * gen_length // steps
                _, topk_relative_indices = torch.topk(score_suffix, k=k, dim=-1)
                # 5. (关键) 将相对索引转换回原始的绝对索引
                #    通过加上切片的起始索引
                #    [B, k] + [1] -> (广播) -> [B, k]
                topk_original_indices = topk_relative_indices + start_index
                x0_p = torch.full_like(x0, mask_id)
                values_to_keep = torch.gather(x0, dim=1, index=topk_original_indices)
                x0_p.scatter_(dim=1, index=topk_original_indices, src=values_to_keep)
                x0_p = x0_p.float()

            else:
                raise NotImplementedError(remasking)

            # 重要：将 *未来块* (非当前块及之后) 的置信度设为负无穷
            # 确保我们只在当前块内或之前的位置“传输” (demask) token
            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf

            # --- 4.6 确定要“传输”(Demask) 的 Token ---

            # 构造最终的预测 x0：
            # 只保留 `x` 中 `[MASK]` 位置 (mask_index=True) 的新预测 (`x0`)
            # 其他位置 (prompt 和已生成的 token) 保持 `x` 中的原样
            x0 = torch.where(mask_index, x0, x)

            # 构造置信度张量 `confidence`：
            # 只保留 `x` 中 `[MASK]` 位置的置信度 (`x0_p`)
            # 其他位置 (prompt, 已生成 token, 未来块) 设为负无穷
            confidence = torch.where(mask_index, x0_p, -np.inf)

            # 初始化一个全 False 的布尔张量，用于标记本轮要“传输”的 token
            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)

            # 遍历批次中的每个样本
            for j in range(confidence.shape[0]):
                # 核心步骤：
                # 1. 从 `confidence` 张量中，选择置信度最高 (或随机策略下, 值最高) 的 `k` 个 token
                # 2. `k` 的值由 `num_transfer_tokens[j, i]` 决定，即本步要传输的数量
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])

                # 3. 将这些被选中的位置在 `transfer_index` 中标记为 True
                transfer_index[j, select_index] = True

            # --- 4.7 执行传输 (Demask) ---
            # 将主序列 `x` 中 `transfer_index` 为 `True` 的位置 (即本轮选中的 [MASK] 位置)，
            # 用 `x0` 中预测的 token ID 替换掉。
            x[transfer_index] = x0[transfer_index]
            # (x 中其他 [MASK] 位置保持不变，等待下一轮迭代)
            # === logging (原 print -> logger) ===
            logger.info("=" * 65)
            tokens = tokenizer.batch_decode(x[:, prompt.shape[1]:], skip_special_tokens=True)
            logger.info(f"step={i + 1}/{steps} ")
            for idx, o in enumerate(tokens):
                sep = "-" * 50
                logger.info(f"[Decoded {idx}] {sep}\n{o}\n{sep}")
                # logger.info(f"[Decoded {idx}] {logits}")
            logger.info("=" * 65)
    # 5. 所有块和步数循环结束后，返回已完全去噪 (demasked) 的序列 x
    return x


def main():
    logger = init_logger(log_dir="./logs", log_name="ups_generate.log", level=logging.INFO)
    device = 'cuda'

    model = AutoModel.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True,
                                      torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True)

    # The LLaDA architecture theoretically supports both left-padding and right-padding.
    # However, the sampling code implementation is simpler with left-padding.
    if tokenizer.padding_side != 'left':
        tokenizer.padding_side = 'left'

    # If the padding ID equals the mask ID, you need to modify our generate function to achieve correct inference.
    assert tokenizer.pad_token_id != 126336

    prompts = [
        r"Convert the point $(0,3)$ in rectangular coordinates to polar coordinates. Enter your answer in the form $(r,\theta),$ where $r > 0$ and $0 \le \theta < 2 \pi.$",
        r"If $f(x) = \frac{3x-2}{x-2}$, what is the value of $f(-2) +f(-1)+f(0)$? Express your answer as a common fraction."]

    # Add special tokens for the Instruct model. The Base model does not require the following two lines.
    messages = [{"role": "user", "content": prompt} for prompt in prompts]
    prompts = [tokenizer.apply_chat_template([message], add_generation_prompt=True, tokenize=False) for message in
               messages]

    encoded_outputs = tokenizer(
        prompts,
        add_special_tokens=False,
        padding=True,
        return_tensors="pt"
    )
    input_ids = encoded_outputs['input_ids'].to(device)
    attention_mask = encoded_outputs['attention_mask'].to(device) # 到时候看一下

    UPS_MODEL_PATH = r"/tmp/UPS/SELF_REFLECTIVE_RE_MASKING_FOR_DIFFUSION_LANGUAGE_MODELS/models/UPS_Checkpoints/ups_model_best.pt"
    VOCAB_SIZE = 126464  # 必须匹配

    ups_config = ModelConfig(
        d_model=1024,
        n_layers=4,
        n_heads=16,
        effective_n_kv_heads=16,
        vocab_size=VOCAB_SIZE,
        rope=True
    )

    # 2. 实例化 UPSModel (创建骨架)
    #    确保 UPSModel 类定义在文件的顶部或已导入
    ups_model = UPSModel(config=ups_config).to(device).eval()
    ups_model.load_state_dict(torch.load(UPS_MODEL_PATH, map_location=device))

    out = generate(model, ups_model, tokenizer,input_ids, attention_mask, steps=256, gen_length=1024, block_length=1024, temperature=0.,
                   cfg_scale=0., padding_id = tokenizer.pad_token_id, remasking='ups',logger=logger,)
    output = tokenizer.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=True)

    for idx, o in enumerate(output):
        sep = "-" * 50
        logger.info(f"[Decoded {idx}] {sep}\n{o}\n{sep}")


if __name__ == '__main__':
    main()