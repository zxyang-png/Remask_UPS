# -*- coding: utf-8 -*-
import numpy as np


def calculate_pi_token(x_t_minus_1_state, x_t_state, tps_prob_distributions, MASK_TOKEN="[M]"):
    """
    计算 pi_token (Eq. 7) 的概率。

    它只关心那些在 t-1 时刻是 [M] 且在 t 时刻被 unmaskRL (填充) 的位置。

    Args:
        x_t_minus_1_state (list): t-1 时刻的序列状态 (例如: ['The', '[M]', 'cat', 'on', '[M]'])
        x_t_state (list): t 时刻的序列状态 (例如: ['The', 'sat', 'cat', '[M]', '[M]'])
        tps_prob_distributions (list[dict]): TPS 的概率分布。
            这是一个长度为 L 的列表。
            如果 x_t_minus_1_state[i] 不是 [M], 字典可以为空 {}
            如果 x_t_minus_1_state[i] 是 [M], 字典为 {token: prob, ...}
            (例如: [ {}, {'sat': 0.6, ...}, {}, {}, {'the': 0.5, ...} ])
        MASK_TOKEN (str): MASK 标记的字符串。

    Returns:
        float: 最终连乘的概率。
    """

    print("--- 开始计算 pi_token ---")

    total_probability = 1.0

    if len(x_t_minus_1_state) != len(x_t_state) or len(x_t_minus_1_state) != len(tps_prob_distributions):
        raise ValueError("所有输入列表的长度必须一致 (L)")

    # 遍历所有位置 i
    for i in range(len(x_t_minus_1_state)):

        # 核心逻辑：找到那些 "t-1 时是 [M]" 并且 "t 时不是 [M]" 的位置
        # 这完全等价于公式中的 "i in U_n" 且 "x_{t-1}^i == [M]"
        if x_t_minus_1_state[i] == MASK_TOKEN and x_t_state[i] != MASK_TOKEN:

            # 1. 获取在 t 时刻被采样到的新 token
            sampled_token = x_t_state[i]

            # 2. 从 TPS 概率分布中查找这个 token 的概率
            #    p_theta^i(x_t^i | x_{t-1})
            try:
                # 获取位置 i 的概率字典
                pos_i_probs = tps_prob_distributions[i]
                # 在该字典中查找 sampled_token 的概率
                token_prob = pos_i_probs[sampled_token]

            except (KeyError, TypeError) as e:
                print(f"**错误**: 在位置 {i} 查找 token '{sampled_token}' 的概率时出错。")
                print(f"  tps_prob_distributions[{i}] 的内容是: {tps_prob_distributions[i]}")
                print(f"  错误详情: {e}")
                token_prob = 0.0  # 没找到概率，设为 0

            # --- 打印详细步骤 ---
            print(f"\n[位置 i={i}]")
            print(f"  状态: '{MASK_TOKEN}' -> '{sampled_token}' (新 unmaskRL)")
            print(f"  查询 TPS 概率: p^{i}('{sampled_token}') = {token_prob:.4f}")
            # ---------------------

            # 3. 累积连乘
            total_probability *= token_prob

        # --- 打印被忽略的位置 ---
        elif x_t_minus_1_state[i] != MASK_TOKEN and x_t_state[i] == MASK_TOKEN:
            print(f"\n[位置 i={i}] (状态: '{x_t_minus_1_state[i]}' -> '{MASK_TOKEN}', Remasked. pi_token 忽略此位置)")
        else:
            print(f"\n[位置 i={i}] (状态: '{x_t_minus_1_state[i]}' -> '{x_t_state[i]}', 保持不变. pi_token 忽略此位置)")

    print("\n=====================================")
    print(f"计算完成。")
    # print(f"最终的 pi_token 概率: {total_probability:.4f}")
    return total_probability

if __name__ == '__main__':
    # --- 示例测试 ---

    # 1. 定义 t-1 时刻的状态 (L=5)
    # 位置:    0      1      2       3      4
    # Token: 'The'  '[M]'  'cat'   'on'   '[M]'
    x_tm1_state = ['The', '[M]', 'cat', 'on', '[M]','[M]']




    # 2. 定义 t 时刻的状态
    # 假设 U_n = [0, 2, 1] (即 'The', 'cat' 和 pos 1)
    # 'The' (pos 0) -> 保持 'The'
    # 'cat' (pos 2) -> 保持 'cat'
    # '[M]' (pos 1) -> 假设被采样为 'sat'
    # 'on'  (pos 3) -> 被 Remask 为 '[M]'
    # '[M]' (pos 4) -> 保持 '[M]'
    x_t_state = ['The', 'sat', 'cat', '[M]', '[M]','cozy']
    # 3. "随便设计"：我们需要的 TPS 概率分布
    # 只需要为 t-1 时刻的 [M] 位置 (即 1 和 4) 提供概率
    # (我们假设 TPS 预测 pos 1 为 'sat' 的概率是 0.6)
    # (我们假设 TPS 预测 pos 4 为 'the' 的概率是 0.5)
    tps_probs = [
        {},  # pos 0: 不是 [M]，Tps 不预测
        {'sat': 0.6, 'is': 0.3, 'ran': 0.1},  # pos 1: 是 [M]，Tps 预测
        {'the': 0.5, 'a': 0.4, 'dog': 0.1},  # pos 4: 是 [M]，Tps 预测
        {},  # pos 2: 不是 [M]，Tps 不预测
        {},
        {'the':0.2,'confidently':0.1,'cozy':0.7}
    ]
    #以上两部分内容在实际情况，是要通过Xt-1的状态，经过TPS采样生成多种logits，然后生成多种方案（也就是Xt的状态）
    #在实际的强化学习过程当中，




    # 4. 运行计算
    # 预期结果：
    # - 遍历 5 个位置
    # - 只有位置 1 满足 (x_tm1 == [M] AND x_t != [M])
    # - 在位置 1, x_t 是 'sat'
    # - 在 tps_probs[1] 中查找 'sat' 的概率, 得到 0.6
    # - 最终结果 = 1.0 * 0.6 = 0.6
    final_pi_token = calculate_pi_token(x_tm1_state, x_t_state, tps_probs)
    print(final_pi_token)
    # 5. 验证
    # assert np.isclose(final_pi_token, 0.6)
    # print(f"验证成功：计算结果 {final_pi_token:.4f} 与目标 0.6000 一致。")