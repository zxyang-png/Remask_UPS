# ----------------------------------------------------------------------
# 文件名: ups_model.py
#
# 这是一个独立的 Python 文件。
# 它包含了 LLaDA 框架的核心组件，并用它们构建了一个
# [B, L] -> [B, L] 的 UPS 评分模型。
# 解决了 nn.Linear 初始化时的 device TypeError。
# ----------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import einsum
import math
from typing import (
    Dict,
    Optional,
    Tuple,
)
from dataclasses import dataclass
from collections.abc import MutableMapping  # For BufferCache


print(f"PyTorch Version: {torch.__version__}")


# -- 1. 简化的配置和辅助类 --

@dataclass
class ModelConfig:
    """
    简化的配置对象，定义 UPSModel 架构。
    """
    # 核心 Transformer 参数
    d_model: int = 768
    n_layers: int = 4
    n_heads: int = 12
    vocab_size: int = 32000

    # Llama 风格特定参数
    mlp_hidden_size: Optional[int] = None
    mlp_ratio: float = 4
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_full_precision: bool = True

    # --- 添加缺失的 'rope' 属性 ---
    rope: bool = True  # Llama 风格模型通常启用 RoPE
    # ---------------------------------

    # GQA/MQA
    effective_n_kv_heads: int = 12

    # Dropout
    embedding_dropout: float = 0.1
    residual_dropout: float = 0.1
    attention_dropout: float = 0.1

    # 偏置
    include_bias: bool = False
    include_qkv_bias: bool = False

    # 注意：移除了 init_device 参数


class BufferCache(dict, MutableMapping[str, torch.Tensor]):
    """
    用于 RoPE 和注意力偏置的缓存字典。
    """
    pass


# 检查并启用 Flash Attention (如果可用)
# 注意：这依赖于 PyTorch 版本 >= 2.0
use_flash_attn = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
if use_flash_attn:
    try:
        # 尝试启用，如果环境支持
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(False)  # 通常 mem_efficient 较慢
        print("Flash Attention (SDPA) 已启用。")
    except Exception as e:
        print(f"启用 Flash Attention 失败: {e}. 将使用标准 Attention。")
        use_flash_attn = False
else:
    print("警告: 您的 PyTorch 版本不支持 Flash Attention (scaled_dot_product_attention)。将使用标准 Attention。")


# -- 2. LLaDA 框架的核心组件 (已复制和修正) --

# 2.1: RMSNorm
class RMSLayerNorm(nn.Module):
    """ RMS layer norm (Llama-style) """

    def __init__(
            self,
            config: ModelConfig,
            size: Optional[int] = None, # 可选参数，指定归一化的维度大小，默认为 d_model
            eps: float = 1e-5,  # eps 参数现在未使用, 取自 config
    ):
        """
            初始化 RMSLayerNorm 层。

            Args:
                config (ModelConfig): 包含模型配置的对象，需要 config.rms_norm_eps 和 config.d_model。
                size (Optional[int]): 归一化的特征维度大小。如果为 None，则使用 config.d_model。
                eps (float): 防止除以零的小值 (此实现中被 config.rms_norm_eps 覆盖)。
        """
        super().__init__()
        self.eps = config.rms_norm_eps
        self.normalized_shape = (size or config.d_model,)
        # 注意：这里没有指定 device，默认会在 CPU 上创建，之后通过 model.to(device) 移动
        # 可学习的缩放参数
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 使用 RMSNorm 的标准实现
        # 注意：权重会自动根据模型 `.to(device)` 移动
        """
            执行前向传播，进行 RMS 归一化。

            Args:
                x (torch.Tensor): 输入张量，通常形状为 [..., normalized_shape]。

            Returns:
                torch.Tensor: 归一化并缩放后的张量，形状与输入相同。
        """
        input_dtype = x.dtype
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (self.weight * x).to(input_dtype)


# 2.2: RotaryEmbedding
class RotaryEmbedding(nn.Module):
    """ Rotary positional embeddings (RoPE) """

    def __init__(self, config: ModelConfig, cache: BufferCache):
        """
            初始化 RoPE 模块。

            Args:
                config (ModelConfig): 包含 RoPE 相关参数 (如 d_model, n_heads, rope_theta) 的配置对象。
                cache (BufferCache): 用于存储预计算的 sin/cos 表的缓存字典。
        """
        super().__init__()
        self.config = config # 存储配置
        self.__cache = cache # 存储缓存对象
        self.rope_theta = config.rope_theta # 获取 theta 值 (旋转频率的基础)

    def get_rotary_embedding(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """
            获取或计算给定序列长度和设备的 RoPE sin/cos 旋转表。

            Args:
                seq_len (int): 需要的序列长度。
                device (torch.device): 目标设备 (CPU 或 GPU)。

            Returns:
                Tuple[torch.Tensor, torch.Tensor]: 包含 pos_sin 和 pos_cos 张量的元组，
                                                形状均为 [1, 1, seq_len, head_dim]。
        """
        # 1. 检查缓存中是否已有足够长的 sin/cos 表
        if (
                (pos_sin := self.__cache.get("rope_pos_sin")) is not None
                and (pos_cos := self.__cache.get("rope_pos_cos")) is not None
                and pos_sin.shape[-2] >= seq_len  # 检查缓存的序列长度维度是否 >= 当前需要
                and pos_cos.shape[-2] >= seq_len
        ):
            # 1.1 如果缓存命中且长度足够，检查设备是否匹配
            # 如果设备不匹配，将缓存移动到当前设备并更新缓存
            if pos_sin.device != device:
                pos_sin = pos_sin.to(device)
                self.__cache["rope_pos_sin"] = pos_sin
            if pos_cos.device != device:
                pos_cos = pos_cos.to(device)
                self.__cache["rope_pos_cos"] = pos_cos
            return pos_sin[:, :, :seq_len, :], pos_cos[:, :, :seq_len, :]

        # 2. 如果缓存未命中或长度不足，则重新计算 sin/cos 表
        # print(f"计算 RoPE (seq_len={seq_len}, device={device})...") # Debug
        with torch.autocast(device.type, enabled=False):  # 确保 RoPE 计算使用 float32
            dim = self.config.d_model // self.config.n_heads
            if dim % 2 != 0:
                raise ValueError(f"RoPE 要求 head_dim ({dim}) 必须是偶数")

            # 计算频率倒数: 1 / (theta^(2i / dim))，i in [0, dim/2 - 1]
            inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float) / dim))
            # 生成绝对位置序列: [0, 1, ..., seq_len - 1]
            seq = torch.arange(seq_len, device=device, dtype=torch.float)
            # seq * inv_freq
            freqs = einsum("i , j -> i j", seq, inv_freq)  # [seq_len, dim / 2]
            # Llama/Mistral 风格: 扩展 freqs 以匹配 head_dim 因为前半部分和后半部分的每对的频率应该相同
            emb = torch.cat((freqs, freqs), dim=-1)  # [seq_len, dim]

            # 转换为 [1, 1, seq_len, dim] 以便广播
            pos_cos = emb.cos()[None, None, :, :]
            pos_sin = emb.sin()[None, None, :, :]

        self.__cache["rope_pos_sin"] = pos_sin
        self.__cache["rope_pos_cos"] = pos_cos
        return pos_sin, pos_cos

    def rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        # 将最后一个维度劈成两半
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        # 旋转: [-x2, x1]
        return torch.cat((-x2, x1), dim=-1)

    def apply_rotary_pos_emb(self, t: torch.Tensor, pos_sin: torch.Tensor, pos_cos: torch.Tensor) -> torch.Tensor:
        """
            对输入张量 t 应用旋转位置编码。

            Args:
                t (torch.Tensor): 输入张量 (Query 或 Key)，形状 [B, H, L, D_head]。
                pos_sin (torch.Tensor): 预计算的 sin 表，形状 [1, 1, L, D_head]。
                pos_cos (torch.Tensor): 预计算的 cos 表，形状 [1, 1, L, D_head]。

            Returns:
                torch.Tensor: 应用 RoPE 旋转后的张量。
        """
        return (t * pos_cos) + (self.rotate_half(t) * pos_sin)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
            模块的前向传播函数，对输入的 Query (q) 和 Key (k) 应用 RoPE。

            Args:
                q (torch.Tensor): Query 张量，形状 [B, H, L, D_head]。
                k (torch.Tensor): Key 张量，形状 [B, H, L, D_head]。

            Returns:
                Tuple[torch.Tensor, torch.Tensor]: 旋转后的 Query 和 Key 张量。
        """
        # 获取当前输入的序列长度和设备
        # 注意：q 和 k 的序列长度可能不同 (如果使用了 KV 缓存)，但 RoPE 通常基于 Key 的长度计算
        # 这里假设 q 和 k 的 L 相同，或者 RoPE 基于 q 的 L 计算 (取决于具体模型实现)
        seq_len = q.shape[-2]  # 当前输入的序列长度
        device = q.device

        # 获取 sin/cos 表
        pos_sin, pos_cos = self.get_rotary_embedding(seq_len, device)

        # 确保数据类型匹配
        orig_dtype = q.dtype
        # 根据配置决定是否强制使用 float32 进行旋转计算
        if self.config.rope_full_precision:
            q = q.float()
            k = k.float()
            pos_sin = pos_sin.float()
            pos_cos = pos_cos.float()
        else:
            pos_sin = pos_sin.to(orig_dtype)
            pos_cos = pos_cos.to(orig_dtype)

        # 应用旋转
        q_embed = self.apply_rotary_pos_emb(q, pos_sin, pos_cos)
        k_embed = self.apply_rotary_pos_emb(k, pos_sin, pos_cos)

        return q_embed.to(orig_dtype), k_embed.to(orig_dtype)


# 2.3: Dropout (来自 LLaDA, p=0 时跳过)
class Dropout(nn.Dropout):
    """
        对 PyTorch 内置的 nn.Dropout 进行的简单包装 (Wrapper)。
        主要优化：当 dropout 概率 p 为 0 或模型处于评估模式 (eval) 时，
        直接返回输入，跳过 F.dropout 函数调用以提高效率。
        继承自 nn.Dropout，因此初始化时仍需传入 dropout 概率 p。
    """
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
            执行 Dropout 的前向传播。

            Args:
                input (torch.Tensor): 输入张量。

            Returns:
                torch.Tensor: 经过 Dropout 处理（或直接返回）的张量。
        """
        if self.p == 0.0 or not self.training:  # 在评估模式也不应 dropout
            return input
        else:
            # 使用 functional dropout
            return F.dropout(input, self.p, self.training, self.inplace)


# 2.4: Llama 风格的 Transformer 块 (来自 LLaDA)
class LLaDALlamaBlock(nn.Module):
    """
        Llama 风格的 Transformer 块 (Pre-Normalization)
        实现了 Llama 模型中的一个 Transformer 层，采用前置归一化 (Pre-Norm) 结构。
    """

    def __init__(self, layer_id: int, config: ModelConfig, cache: BufferCache):
        """
            初始化 LLaDALlamaBlock。

            Args:
                layer_id (int): 当前层的索引 (从 0 开始)。
                config (ModelConfig): 包含模型配置参数的对象。
                cache (BufferCache): 用于 RoPE 的共享缓存对象。
        """
        super().__init__()
        self.layer_id = layer_id # 存储层 ID
        self.config = config # 存储配置
        # SwiGLU FFN 的中间维度 (Llama 论文中的定义)
        self.hidden_size = (
            config.mlp_hidden_size if config.mlp_hidden_size is not None else config.mlp_ratio * config.d_model
        )
        self.__cache = cache  # 传递缓存给 RoPE
        assert config.d_model % config.n_heads == 0, "d_model 必须能被 n_heads 整除"

        # # 定义层归一化模块 (Pre-Normalization 结构)
        self.attn_norm = RMSLayerNorm(config) # 注意力块之前的 RMSNorm
        self.ff_norm = RMSLayerNorm(config) # FFN 块之前的 RMSNorm

        # Attention 投影层 (QKV)
        head_dim = config.d_model // config.n_heads # 计算每个头的维度
        # Q 投影输出维度 (等于 d_model)
        q_proj_out_dim = config.d_model
        # K 投影输出维度 (考虑 GQA/MQA, kv 头数可能少于 q 头数)
        k_proj_out_dim = config.effective_n_kv_heads * head_dim
        # V 投影输出维度 (同 K)
        v_proj_out_dim = config.effective_n_kv_heads * head_dim

        # Q 投影层
        self.q_proj = nn.Linear(
            config.d_model, q_proj_out_dim, bias=config.include_bias | config.include_qkv_bias
        )
        # K 投影层
        self.k_proj = nn.Linear(
            config.d_model, k_proj_out_dim, bias=config.include_bias | config.include_qkv_bias
        )
        # V 投影层
        self.v_proj = nn.Linear(
            config.d_model, v_proj_out_dim, bias=config.include_bias | config.include_qkv_bias
        )
        # 注意力输出投影层
        self.attn_out = nn.Linear(
            config.d_model, config.d_model, bias=config.include_bias
        )

        # SwiGLU FFN 层 W1, W2, W3 (gate_proj, down_proj, up_proj)
        self.ff_proj = nn.Linear(  # W1 / gate_proj
            config.d_model, self.hidden_size, bias=config.include_bias
        )
        self.up_proj = nn.Linear(  # W3 / up_proj
            config.d_model, self.hidden_size, bias=config.include_bias
        )
        self.ff_out = nn.Linear(  # W2 / down_proj
            self.hidden_size, config.d_model, bias=config.include_bias
        )

        # RoPE
        if self.config.rope:
            self.rotary_emb = RotaryEmbedding(config, self.__cache)

        # Dropout
        self.dropout = Dropout(config.residual_dropout)

    def _scaled_dot_product_attention(
            self,
            q: torch.Tensor,  # [B, H_q, L, D_head]
            k: torch.Tensor,  # [B, H_kv, L, D_head]
            v: torch.Tensor,  # [B, H_kv, L, D_head]
            attn_mask: Optional[torch.Tensor] = None,  # 注意力掩码/偏置，形状: [B, 1, L_q, L_kv] 或可广播
            dropout_p: float = 0.0,
    ) -> torch.Tensor:  # [B, H_q, L, D_head]

        """
            计算缩放点积注意力 (Scaled Dot-Product Attention)。
            包含对 GQA/MQA (分组/多查询注意力) 的适配。
            优先使用 PyTorch 2.0+ 的 Flash Attention 实现 (F.scaled_dot_product_attention)。
        """

        # GQA/MQA 适配 (如果 n_heads != n_kv_heads)
        num_kv_heads = k.size(1)
        num_q_heads = q.size(1)
        if num_q_heads != num_kv_heads:
            # 确保 Q 头数是 KV 头数的整数倍
            assert num_q_heads % num_kv_heads == 0, "Q 头数必须是 KV 头数的整数倍"
            # 重复 KV 头以匹配 Q 头
            repeat_factor = num_q_heads // num_kv_heads
            # 将 K 和 V 的头维度重复 repeat_factor 次，使其头数与 Q 匹配
            # [B, H_kv, L, D_head] -> [B, H_q, L, D_head]
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)

        # 使用 PyTorch 2.0+ 的 Flash Attention (如果可用)
        # 关键: UPS 是双向模型, is_causal=False
        if use_flash_attn:
            # F.scaled_dot_product_attention (SDPA) 期望 attn_mask 是布尔类型 (True=保留, False=掩盖)
            # 但我们的 attn_bias 是 float, -inf 表示掩盖
            # 因此, 如果 attn_mask 是 float 类型, 需要转换或使用 add_bias=True (如果支持)
            # 为了简单起见, 我们在这里使用 add_bias=False 并传入 mask
            # 注意：attn_mask 的形状必须能被 SDPA 正确广播

            # 将 attn_bias (-inf/0) 转换为 SDPA 期望的布尔掩码 (True/False)
            # 注意: SDPA 的 mask 是 True=保留, False=掩盖
            sdpa_mask = None
            if attn_mask is not None:
                # 假设 attn_mask 是 [B, 1, 1, L] 或 [B, 1, L, L] 等形状
                # -inf 的位置应该被掩盖 (False), 0 的位置应该保留 (True)
                sdpa_mask = attn_mask > -1e9  # 简单阈值判断

            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=sdpa_mask, dropout_p=dropout_p, is_causal=False
            )
        else:
            # 手动实现 Scaled Dot-Product Attention (兼容旧版 PyTorch)
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
            if attn_mask is not None:
                # attn_mask 是加性偏置 (-inf/0)
                attn_scores = attn_scores + attn_mask
            attn_weights = F.softmax(attn_scores, dim=-1)
            if dropout_p > 0.0:
                attn_weights = F.dropout(attn_weights, p=dropout_p, training=self.training)
            attn_output = torch.matmul(attn_weights, v)
            return attn_output

    def attention(
            self,
            q: torch.Tensor,  # [B, L, D]
            k: torch.Tensor,  # [B, L, D_kv] (D_kv 通常 = D)
            v: torch.Tensor,  # [B, L, D_kv]
            attention_bias: Optional[torch.Tensor] = None,  # [B, 1, 1, L] 或 [B, 1, L, L]
    ) -> torch.Tensor:  # [B, L, D]
        B, L, _ = q.size()
        head_dim = self.config.d_model // self.config.n_heads

        # 1. 投影并重塑 QKV
        # Q: [B, L, D] -> [B, L, H_q, D_head] -> [B, H_q, L, D_head]
        query_states = self.q_proj(q).view(B, L, self.config.n_heads, head_dim).transpose(1, 2)
        # K: [B, L, D] -> [B, L, H_kv, D_head] -> [B, H_kv, L, D_head]
        key_states = self.k_proj(k).view(B, L, self.config.effective_n_kv_heads, head_dim).transpose(1, 2)
        # V: [B, L, D] -> [B, L, H_kv, D_head] -> [B, H_kv, L, D_head]
        value_states = self.v_proj(v).view(B, L, self.config.effective_n_kv_heads, head_dim).transpose(1, 2)

        # 2. 应用 RoPE
        if self.config.rope:
            query_states, key_states = self.rotary_emb(query_states, key_states)

        # 3. 计算注意力
        attn_output = self._scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attention_bias,
            dropout_p=self.config.attention_dropout if self.training else 0.0,
        )  # [B, H_q, L, D_head]

        # 4. 重塑并应用输出投影
        # [B, H_q, L, D_head] -> [B, L, H_q, D_head] -> [B, L, D]
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, L, self.config.d_model)
        attn_output = self.attn_out(attn_output)  # 应用 O 投影

        return attn_output

    def forward(
            self,
            x: torch.Tensor,  # [B, L, D]
            attention_bias: Optional[torch.Tensor] = None,  # [B, 1, 1, L] 或 [B, 1, L, L]
            # UPS 模型不需要 layer_past 和 use_cache
            layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:

        # 1. 残差连接 (输入)
        residual = x

        # 2. 前置归一化 (Attention)
        hidden_states_norm = self.attn_norm(x)

        # 3. 计算注意力
        attn_output = self.attention(
            q=hidden_states_norm,
            k=hidden_states_norm,
            v=hidden_states_norm,
            attention_bias=attention_bias
        )

        # 4. 第一个残差连接 (应用 Dropout)
        hidden_states = residual + self.dropout(attn_output)

        # 5. 残差连接 (FFN 输入)
        residual = hidden_states

        # 6. 前置归一化 (FFN)
        hidden_states_norm = self.ff_norm(hidden_states)

        # 7. Llama SwiGLU FFN 优化: 合并计算
        gate = self.ff_proj(hidden_states_norm)
        up = self.up_proj(hidden_states_norm)
        ffn_output = self.ff_out(F.silu(gate) * up)

        # 8. 第二个残差连接 (应用 Dropout)
        hidden_states = residual + self.dropout(ffn_output)

        # UPS 模型不使用 KV 缓存
        return hidden_states, None

# -- 3. 您的 UPSModel (使用 LLaDA 组件) --
class UPSModel(nn.Module):
    """
    使用 LLaDA 框架组件构建的序列评分模型。

    输入: input_ids [B, L]
    输出: scores    [B, L]
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # 共享缓存，LLaDALlamaBlock 需要它
        self.__cache = BufferCache()

        # 1. 词嵌入层
        self.embed = nn.Embedding(
            config.vocab_size,
            config.d_model
        )

        # 2. Dropout
        self.embed_drop = Dropout(config.embedding_dropout)

        # 3. Transformer 块列表 (使用 LLaDALlamaBlock)
        self.layers = nn.ModuleList([
            LLaDALlamaBlock(i, config, self.__cache)
            for i in range(config.n_layers)
        ])

        # 4. 最终归一化层 (使用 RMSNorm)
        self.ln_final = RMSLayerNorm(config)

        # 5. 评分头 (D -> 1)
        self.output = nn.Linear(
            config.d_model,
            1,
            bias=config.include_bias
        )

        # (权重初始化可以在模型实例化后单独进行)

    def get_bidirectional_attention_bias(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """为双向注意力创建或缓存一个全零的偏置"""
        cache_key = f"bidirectional_attention_bias_{seq_len}"  # 按长度缓存
        if (bidirectional_bias := self.__cache.get(cache_key)) is not None:
            if bidirectional_bias.device != device:
                bidirectional_bias = bidirectional_bias.to(device)
                self.__cache[cache_key] = bidirectional_bias
            return bidirectional_bias

        # print(f"计算 Bidirectional Bias (seq_len={seq_len}, device={device})...") # Debug
        with torch.autocast(device.type, enabled=False):
            # 创建形状 [1, 1, seq_len, seq_len] 的全零张量
            bidirectional_bias = torch.zeros((1, 1, seq_len, seq_len), device=device, dtype=torch.float)

        self.__cache[cache_key] = bidirectional_bias
        return bidirectional_bias

    def forward(self, input_ids: torch.LongTensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        input_ids: [B, L]
        attention_mask: [B, L] (可选, 1=有效, 0=padding)
        """
        B, L = input_ids.shape
        device = input_ids.device  # 获取当前输入所在的设备

        # 1. 嵌入
        x = self.embed(input_ids)  # [B, L, D]
        x = self.embed_drop(x)

        # 2. 处理注意力掩码
        attn_bias = None
        if attention_mask is not None:
            # 确保 attention_mask 在同一设备
            attention_mask = attention_mask.to(device)
            # 转换为 LLaDA 期望的 Attn Bias 形状 [B, 1, 1, L]
            # 注意力偏置：padding (0) 变为 -inf, 非 padding (1) 变为 0
            attn_bias = attention_mask.view(B, 1, 1, L).to(dtype=x.dtype)  # 使用 x 的 dtype
            attn_bias = (1.0 - attn_bias) * torch.finfo(x.dtype).min
        else:
            # 获取全通 (双向) 掩码, 确保在当前设备
            attn_bias = self.get_bidirectional_attention_bias(L, device).to(dtype=x.dtype)

        # 3. 逐层通过 Transformer
        for layer in self.layers:
            # LLaDALlamaBlock.forward 返回 (x, cache=None)
            x, _ = layer(
                x,
                attention_bias=attn_bias,
                use_cache=False  # UPS 模型不需要 KV 缓存
            )

        # 4. 最终归一化
        x = self.ln_final(x)  # [B, L, D]

        # 5. 计算评分
        scores = self.output(x)  # [B, L, 1]
        # print(scores.device)

        # 6. 返回 [B, L]
        return scores.squeeze(-1)


# -- 4. 使用示例 --

if __name__ == "__main__":

    print("--- UPSModel (使用 LLaDA 框架组件) 测试 ---")

    # 1. 检测设备
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("使用 CPU")

    # 2. 定义配置 (使用您要求的小型模型)
    VOCAB_SIZE = 32000  # 假设的词汇表大小

    ups_config = ModelConfig(
        d_model=768,
        n_layers=4,
        n_heads=12,
        effective_n_kv_heads=12,
        vocab_size=VOCAB_SIZE,
    )

    # 3. 实例化模型 (在 CPU)
    model = UPSModel(config=ups_config)

    # 4. 将模型移动到目标设备
    model.to(device)

    print(f"\n模型已创建并移动到: {device}")
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {param_count:,}")

    # 5. 创建模拟输入 (在目标设备)
    B, L = 4, 1024
    input_ids = torch.randint(0, VOCAB_SIZE, (B, L), device=device)
    # 模拟 padding 掩码 (1=有效, 0=padding)
    attn_mask = torch.ones(B, L, device=device)
    attn_mask[:, -200:] = 0  # 假设最后 200 个是 padding

    # 6. 运行模型
    model.eval()  # 设置为评估模式
    with torch.inference_mode():  # 禁用梯度计算以节省内存
        try:
            scores = model(input_ids)

            print("\n--- 运行测试 ---")
            print(f"输入 `input_ids` 形状: {input_ids.shape}")
            print(f"输入 `attention_mask` 形状: {attn_mask.shape}")
            print(f"输出 `scores` 形状: {scores.shape}")

            # 检查输出
            assert scores.shape == (B, L)
            print("模型运行成功，输入和输出形状及设备匹配！")

            # (可选) 打印一些分数看看
            print("\n部分输出分数预览 (第一行前 10 个):")
            print(scores[0, :10])
            print("\n部分输出分数预览 (第一行最后 10 个, 可能含 padding):")
            print(scores[0, -10:])

        except Exception as e:
            print(f"\n模型运行时发生错误: {e}")
            import traceback

            traceback.print_exc()