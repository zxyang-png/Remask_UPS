from typing import Optional, List, Dict, Any
import numpy as np
from datasets import Dataset, Features, Value
from transformers import AutoTokenizer
from transformers import PreTrainedTokenizerBase

class NoiseAndIncorrectAugmentor:
    """
    一个集成了分词、过滤、填充和噪声增强的数据处理类。

    处理流程:
    1. 对指定字段 ('problem', 'solution') 进行分词，'problem' 可选添加模板。
    2. 过滤掉 'problem' + 'solution' 长度超过 target_len 的样本。
    3. 拼接 'problem' 和 'solution' 的 token ID，并填充到 target_len。
    4. 创建一个区分 'problem' 和 'solution/padding' 的 mask。
    5. 对 'solution/padding' 部分 (mask=0) 应用噪声和错误替换。

    - t1: 将 mask==0 的位置以概率 t1 置为 -1 (标记为 mask_token_id)
    - t2: 将 mask==0 的位置以概率 t2 置为 2  (标记为随机 token)
    """

    def __init__(
            self,
            tokenizer: PreTrainedTokenizerBase,  # 使用基类进行类型提示
            target_len: int = 1024,
            problem_field_name: str = "problem",  # Problem 字段名
            response_field_name1: str = "solution",  # 主要 Response (如最终答案)
            response_field_name2: Optional[str] = None,  # 可选次要 Response (如思维链)
            prefix: str = "<|startoftext|><|start_header_id|>user<|end_header_id|>",
            suffix: str = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>",
            t1: float = 0.15,
            t2: float = 0.10,
            mask_token_id: int = 126336,
            seed: int = 42,
            forbidden_token_ids: Optional[list] = None,  # 额外禁用 id 列表
    ):
        """
                初始化 Augmentor。

                Args:
                    tokenizer: Hugging Face Tokenizer 实例。
                    target_len: 目标序列长度 (用于过滤和填充)。
                    special_field_name: 需要添加 prefix/suffix 的字段名 (通常是 'problem')。
                    prefix: 添加到 special_field_name 前面的字符串。
                    suffix: 添加到 special_field_name 后面的字符串。
                    t1: 应用 mask_token_id 的概率。
                    t2: 应用随机 token 的概率。
                    mask_token_id: 用于替换的 mask token ID。
                    seed: 随机数生成器种子。
                    forbidden_token_ids: 随机替换时不应选择的 token ID 列表。
                """
        assert 0.0 <= t1 <= 1.0 and 0.0 <= t2 <= 1.0
        self.tok = tokenizer
        self.target_len = target_len
        self.problem_field = problem_field_name
        self.response1_field = response_field_name1
        self.response2_field = response_field_name2
        self.prefix = prefix
        self.suffix = suffix
        self.t1 = float(t1)
        self.t2 = float(t2)
        self.mask_token_id = mask_token_id
        self.rng = np.random.default_rng(seed)
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            # 如果 tokenizer 没有 pad_token_id, 尝试使用 eos_token_id
            self.pad_id = tokenizer.eos_token_id
            print(f"警告: Tokenizer 没有 pad_token_id。使用 eos_token_id ({self.pad_id}) 进行填充。")
        if self.pad_id is None:
            raise ValueError("Tokenizer 必须设置 pad_token_id 或 eos_token_id 用于填充。")

        # --- 内部使用的列名 (更动态化) ---
        self._problem_ids_col = f"{self.problem_field}_input_ids"
        self._problem_len_col = f"{self.problem_field}_length"
        self._response1_ids_col = f"{self.response1_field}_input_ids"
        self._response1_len_col = f"{self.response1_field}_length"
        self._response2_ids_col = f"{self.response2_field}_input_ids" if self.response2_field else None
        self._response2_len_col = f"{self.response2_field}_length" if self.response2_field else None

        self._concat_ids_col = "concat_input_ids"  # 拼接填充后的原始 IDs
        self._problem_mask_col = "concat_attention_mask"  # 区分 P/S 的 mask (用于增强)
        self._op_mask_col = "op_mask"  # 增强操作 mask (-1/0/1/2)
        self._output_ids_col = "concat_input_ids_aug"  # 增强后的 IDs
        self._op_stats_col = "op_stats"  # 增强统计
        self._prompt_len_col = "problem_len_tokens"  # 最终记录的 problem 部分长度
        # ------------------------

        # 构建随机可选 token 的候选集合（排除特殊 token）
        self.forbidden = {
            getattr(tokenizer, "pad_token_id", None),
            getattr(tokenizer, "eos_token_id", None),
            getattr(tokenizer, "bos_token_id", None),
            getattr(tokenizer, "unk_token_id", None),
            self.mask_token_id,
        }
        if forbidden_token_ids:
            self.forbidden.update(int(x) for x in forbidden_token_ids)
        self.forbidden = {x for x in self.forbidden if x is not None}

        # 从 vocab 里拿所有 token id，过滤 forbidden，作为随机替换候选池
        # 注意：某些 tokenizer 的 get_vocab() 返回 token->id dict
        vocab_ids = list(self.tok.get_vocab().values())
        self.random_pool = np.array([i for i in vocab_ids if i not in self.forbidden], dtype=np.int64)

        if self.random_pool.size == 0:
            raise ValueError("无法构建随机 token 池，请检查 forbidden_token_ids 和 tokenizer 配置。")

    # --- 1. 分词函数 (内部方法) ---
    def _tokenize_field(self, batch: Dict[str, List[Any]], field_name: str) -> Dict[str, List[Any]]:
        """对指定字段进行分词，可选应用模板，不填充。"""
        texts = batch[field_name]
        is_problem = (field_name == self.problem_field)

        if is_problem:
            texts = [self.prefix + text + self.suffix for text in texts]

        enc = self.tok(
            texts,
            padding=False,
            truncation=False,
            return_attention_mask=False,
            add_special_tokens=True,  # 通常模板已包含特殊 token，设为 False
        )

        return {
            f"{field_name}_input_ids": enc["input_ids"],
            f"{field_name}_length": [len(x) for x in enc["input_ids"]],
        }

    # --- 2. 长度过滤函数 (内部方法, 已修改) ---
    def _keep_under_length(self, batch: Dict[str, List[Any]]) -> List[bool]:
        """
        检查 problem + [response2] + response1 总 token 长度是否 <= target_len。
        """
        pl = batch[self._problem_len_col]
        s1l = batch[self._response1_len_col]

        # 检查 response2 是否存在且被处理
        if self._response2_len_col and self._response2_len_col in batch:
            s2l = batch[self._response2_len_col]
            # 确保长度一致
            assert len(pl) == len(s1l) == len(s2l), "Tokenized field lengths mismatch!"
            # 返回基于problem + response2 + response1之和的布尔列表
            return [(p + s2 + s1) <= self.target_len for p, s1, s2 in zip(pl, s1l, s2l)]
        else:
            # 只检查 problem + response1
            assert len(pl) == len(s1l), "Tokenized field lengths mismatch!"
            return [(p + s1) <= self.target_len for p, s1 in zip(pl, s1l)]

    # --- 3. 拼接与填充函数 (内部方法) ---
    def _build_concat_and_pad(self, batch: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
        """拼接 problem + [response2] + response1, 填充, 创建区分 mask。"""
        prob_ids_list = batch[self._problem_ids_col]
        resp1_ids_list = batch[self._response1_ids_col]
        # 检查 response2 是否存在
        resp2_ids_list = batch.get(self._response2_ids_col, None)  # Use .get for safety

        out_tokens = []
        out_mask = []
        out_prob_lens = []  # Store final problem length (including response2 if present)

        use_resp2 = resp2_ids_list is not None

        iterator = zip(prob_ids_list, resp1_ids_list, resp2_ids_list if use_resp2 else [None] * len(prob_ids_list))

        for p_ids, s1_ids, s2_ids in iterator:
            # 记录 problem 部分的原始长度 (用于 mask)
            p_len_original = len(p_ids)

            # 拼接: problem + response2 (if exists) + response1
            ids = p_ids
            if use_resp2 and s2_ids is not None:
                ids += s2_ids
            ids += s1_ids

            L = len(ids)

            # 截断 (理论上不应触发)
            if L > self.target_len:
                ids = ids[:self.target_len]
                L = self.target_len
                print(f"警告: 样本长度 {L} 超出 target_len {self.target_len}，已被截断。")

            # 填充
            pad_needed = self.target_len - L
            ids_padded = ids + [self.pad_id] * pad_needed

            # 创建 mask: 1 表示原始 problem, 0 表示 response(s) 或 padding
            mask = [1] * p_len_original + [0] * (self.target_len - p_len_original)

            out_tokens.append(ids_padded)
            out_mask.append(mask)
            # 记录 problem 长度 (只包含原始 problem 部分) - 用于下游模型区分 prompt/response
            out_prob_lens.append(p_len_original)

        return {
            self._prompt_len_col: out_prob_lens,  # "problem_len_tokens" (只含原始 P)
            self._concat_ids_col: out_tokens,  # "concat_input_tokens" (P + [S2] + S1 + Pad)
            self._problem_mask_col: out_mask,  # "concat_attention_mask" (Mask for Augmentation: 1=P, 0=Rest)
        }

    # --- 4. 噪声与错误增强函数 ---
    def _augment_batch(self, batch: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
        """对拼接填充后的序列应用噪声和错误。"""
        # 使用内部定义的列名获取输入
        masks = batch[self._problem_mask_col]  # Shape: (N, target_len), Values: 1/0
        tokens = batch[self._concat_ids_col]  # Shape: (N, target_len), Original token IDs

        op_masks = []
        out_ids = []
        stats = []

        for m_row, token_row in zip(masks, tokens):
            m = np.array(m_row, dtype=np.int8)  # Mask (1 for problem, 0 for response/padding)
            x = np.array(token_row, dtype=np.int64)  # Token IDs

            # --- 核心增强逻辑 ---
            # Generate random numbers for sampling based on probabilities t1 and t2
            u = self.rng.random(m.shape, dtype=np.float64)  # For t1
            u2 = self.rng.random(m.shape, dtype=np.float64)  # For t2 (independent sample)

            # Find positions where mask is 0 (response or padding)
            zero_pos = (m == 0)

            # Apply t1 probability: mark positions with -1 for masking
            to_neg1 = zero_pos & (u < self.t1)
            m[to_neg1] = -1  # Mark for masking

            # Apply t2 probability: find remaining mask==0 positions and mark with 2 for random replacement
            zero_pos_remaining = (m == 0)  # Check again, as some zeros are now -1
            to_two = zero_pos_remaining & (u2 < self.t2)
            m[to_two] = 2  # Mark for random replacement

            # --- Perform token replacements based on the modified mask m ---
            # Replace -1 marked positions with mask_token_id
            neg_idx = np.where(m == -1)[0]
            if neg_idx.size > 0:
                x[neg_idx] = self.mask_token_id

            # Replace 2 marked positions with random tokens
            two_idx = np.where(m == 2)[0]
            if two_idx.size > 0:
                # Sample random tokens from the pool
                rand_tokens = self.random_pool[self.rng.integers(0, self.random_pool.size, size=two_idx.size)]
                # Attempt to avoid replacing with the original token (simple retry)
                same = (rand_tokens == x[two_idx])
                if np.any(same):
                    retry = self.random_pool[self.rng.integers(0, self.random_pool.size, size=int(np.sum(same)))]
                    rand_tokens[same] = retry
                x[two_idx] = rand_tokens
            # --- End token replacements ---

            op_masks.append(m.tolist())  # Store the final operational mask (-1/0/1/2)
            out_ids.append(x.tolist())  # Store the augmented token IDs
            stats.append({  # Store statistics for this sample
                "neg1_cnt": int(neg_idx.size),
                "two_cnt": int(two_idx.size),
            })

        # Return dictionary with results
        return {
            self._op_mask_col: op_masks,  # Operational mask for each sample
            self._output_ids_col: out_ids,  # Augmented token IDs for each sample
            self._op_stats_col: stats,  # Augmentation stats for each sample
        }

    # --- 5. 应用处理流程的主方法 (已修改) ---
    def apply(self, ds: Dataset, batched: bool = True, batch_size: int = 1000) -> Dataset:
        """
        对输入的数据集应用完整的分词、过滤、填充和增强流程。
        """
        print("开始数据处理流程...")
        dataset_features = ds.features  # 获取数据集的列信息

        # 检查必要的输入字段是否存在
        required_fields = {self.problem_field, self.response1_field}
        if self.response2_field:
            required_fields.add(self.response2_field)

        missing_fields = required_fields - set(dataset_features.keys())
        if missing_fields:
            raise ValueError(f"输入数据集中缺少必要的字段: {missing_fields}")

        # 步骤 1: 分词
        print("步骤 1/4: 分词字段...")
        # Tokenize problem field (with template)
        ds = ds.map(
            self._tokenize_field,
            fn_kwargs={"field_name": self.problem_field},
            batched=batched,
            batch_size=batch_size,
            desc=f"Tokenizing '{self.problem_field}'"
        )
        # Tokenize response field 1 (without template)
        ds = ds.map(
            self._tokenize_field,
            fn_kwargs={"field_name": self.response1_field},
            batched=batched,
            batch_size=batch_size,
            desc=f"Tokenizing '{self.response1_field}'"
        )
        # Conditionally tokenize response field 2 (if specified and exists)
        if self.response2_field and self.response2_field in dataset_features:
            print(f"  检测到并处理可选字段: '{self.response2_field}'")
            ds = ds.map(
                self._tokenize_field,
                fn_kwargs={"field_name": self.response2_field},
                batched=batched,
                batch_size=batch_size,
                desc=f"Tokenizing '{self.response2_field}'"
            )
        elif self.response2_field:
            print(f"  警告: 指定了可选字段 '{self.response2_field}' 但数据集中不存在，将跳过。")

        # 步骤 2: 过滤长度超限的样本
        print(f"步骤 2/4: 过滤总长度超过 {self.target_len} 的样本...")
        original_count = len(ds)
        ds = ds.filter(
            self._keep_under_length,  # 使用已更新的 _keep_under_length
            batched=batched,
            batch_size=batch_size,
            desc=f"Filtering length > {self.target_len}"
        )
        filtered_count = len(ds)
        print(f"  过滤完成，保留 {filtered_count}/{original_count} 条样本。")
        if filtered_count == 0:
            raise ValueError("过滤后没有剩余样本，请检查 target_len 或数据。")

        # 步骤 3: 拼接、填充并创建区分 mask
        print(f"步骤 3/4: 拼接字段并填充至 {self.target_len}...")
        ds = ds.map(
            self._build_concat_and_pad,  # 使用已更新的 _build_concat_and_pad
            batched=batched,
            batch_size=batch_size,
            remove_columns=[  # 移除分词后不再需要的中间列
                               self._problem_ids_col, self._problem_len_col,
                               self._response1_ids_col, self._response1_len_col
                           ] + ([self._response2_ids_col,
                                 self._response2_len_col] if self._response2_ids_col and self._response2_ids_col in ds.column_names else []),
            desc=f"Concatenating and Padding to {self.target_len}"
        )

        # 步骤 4: 应用噪声和错误增强
        print(f"步骤 4/4: 应用噪声 (t1={self.t1}) 和错误 (t2={self.t2})...")
        ds = ds.map(
            self._augment_batch,  # _augment_batch 不需要修改
            batched=batched,
            batch_size=batch_size,
            remove_columns=[self._problem_mask_col],  # 移除用于增强的 0/1 mask
            desc="Augmenting data"
        )

        print("数据处理流程完成。")
        return ds


# --- 使用示例 ---
if __name__ == '__main__':
    from datasets import load_dataset
    from transformers import AutoTokenizer

    # 1. 加载 MATH-500 数据集和分词器
    print("加载 MATH-500 数据集和分词器...")
    # ds_raw = load_dataset("HuggingFaceH4/MATH-500", split="test[:1%]") # 加载少量数据测试
    ds_raw = load_dataset("HuggingFaceH4/MATH-500", split="test")  # 加载完整测试集
    print(f"原始数据集大小: {len(ds_raw)}")
    print(f"原始数据集列名: {ds_raw.column_names}")  # 确认列名，通常是 'problem', 'solution'

    # --- 选择您的分词器 ---
    # model_name = "mistralai/Mistral-7B-v0.1" # Mistral 示例
    model_name = "GSAI-ML/LLaDA-8B-Instruct"  # 您的 LLaDA 分词器
    # ----------------------

    print(f"加载分词器: {model_name}")
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=True)

    # 确保有 pad token
    if tok.pad_token is None:
        if tok.eos_token is not None:
            tok.pad_token = tok.eos_token
            print(f"Tokenizer 没有 pad token, 使用 eos token ({tok.pad_token}) 代替。")
        else:
            raise ValueError("Tokenizer 既没有 pad_token 也没有 eos_token，无法填充！")

    print(f"Tokenizer pad_token_id: {tok.pad_token_id}")
    # 确定 mask_token_id (如果需要的话，LLaDA 可能没有标准 mask token)
    mask_tok_id_example = getattr(tok, 'mask_token_id', 126336)  # 使用 getattr 安全获取，提供默认值
    if mask_tok_id_example == 126336:
        print(f"使用默认 mask_token_id: {mask_tok_id_example}")
    elif mask_tok_id_example is None:
        mask_tok_id_example = -100  # 如果 tokenizer 没有 mask token，使用 -100
        print(f"警告: Tokenizer 没有 mask_token_id。增强时使用 {mask_tok_id_example} 代替。")
    else:
        print(f"使用 Tokenizer 的 mask_token_id: {mask_tok_id_example}")

    # 2. 实例化 Augmentor
    # --- 重要：response_field_name2 设为 None，因为 MATH-500 没有思维链 ---
    augmentor = NoiseAndIncorrectAugmentor(
        tokenizer=tok,
        target_len=1024,  # 使用您之前定义的目标长度
        problem_field_name="problem",  # MATH-500 的问题字段名
        response_field_name1="solution",  # MATH-500 的答案字段名
        response_field_name2=None,  # *** 设为 None ***
        mask_token_id=mask_tok_id_example,
        t1=0.15,  # 使用您之前的概率
        t2=0.10,
        # prefix 和 suffix 使用 Llama 3 风格示例，您可以根据需要修改
        prefix="<|startoftext|><|start_header_id|>user<|end_header_id|>",
        suffix="<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
    )

    # 3. 应用处理流程
    # 处理整个测试集可能需要一些时间
    ds_augmented = augmentor.apply(ds_raw, batch_size=500)  # 可以调整 batch_size

    # 4. 打印结果信息和示例
    print("\n处理后的数据集信息:")
    print(ds_augmented)
    print("\n数据集列名:", ds_augmented.column_names)

    print("\n查看第一条样本:")
    try:
        sample = ds_augmented[0]
        # 打印原始文本以供对比
        print("原始 Problem:", ds_raw[0]['problem'][:200] + "...")  # 只打印前200字符
        print("原始 Solution:", ds_raw[0]['solution'][:200] + "...")
        print("-" * 20)
        print("Problem 长度 (tokens):", sample[augmentor._prompt_len_col])
        print("Concat Tokens (前 50):", sample[augmentor._concat_ids_col][:50])
        # print("Concat Mask (用于增强, 前 50):", sample[augmentor._mask_col_for_aug][:50]) # 已被移除
        print("-" * 20)
        print("Op Mask (操作掩码, 前 50):", sample[augmentor._op_mask_col][:50])
        print("Augmented Tokens (增强后, 前 50):", sample[augmentor._output_ids_col][:50])
        print("Op Stats (增强统计):", sample[augmentor._op_stats_col])

        # 解码增强后的文本预览
        print("\n解码增强后的文本 (前 200 tokens):")
        decoded_text = tok.decode(sample[augmentor._output_ids_col][:200], skip_special_tokens=False)
        print(decoded_text + "...")

    except IndexError:
        print("无法获取第一条样本，可能是数据集为空或处理失败。")
    except Exception as e:
        print(f"打印样本时出错: {e}")