import numpy as np
from pai_unmask import calculate_pi_unmask, get_sampled_order
from pai_token import calculate_pi_token



def calculate_joint_policy(pi_unmask, pi_token):

    return pi_unmask * pi_token




def construct_x_t_state(x_t_minus_1_state, U_n_set, token_samples, MASK_TOKEN):
    """
    一个辅助函数，用于根据采样决策 *构造* t 时刻的状态 x_t。
    这是为了给 calculate_pi_token 提供正确的输入。
    """
    # 复制一份作为新状态
    x_t_state = list(x_t_minus_1_state)

    # 遍历所有位置
    for i in range(len(x_t_state)):
        if i in U_n_set:
            # 位置 i 在 U_n 名单中 (被选中)
            if x_t_state[i] == MASK_TOKEN:
                # 它是 [M]，需要被填充
                # 从我们预设的 token_samples 中获取新 token
                x_t_state[i] = token_samples.get(i, MASK_TOKEN)  # 如果没提供样本，就保持 MASK
        else:
            # 位置 i 不在 U_n 名单中 (未被选中)
            # 强制设为 [M] (无论是保持 [M] 还是 remask)
            x_t_state[i] = MASK_TOKEN

    return x_t_state


# -----------------------------------------------------------------
# 4. 主函数 (main) 用于测试
# -----------------------------------------------------------------

if __name__ == "__main__":
    print("--- [joint_policy.py] 测试开始 ---")

    # --- 1. 构造测试所需的所有参数 ---

    print("\n--- 1. 构造测试场景 (L=5, K_n=3) ---")

    MASK_TOKEN = "[M]"
    L = 5  # 序列总长
    K_n = 3  # 本轮 unmaskRL 后的总数

    # 场景: t-1 时刻的状态 (K_{n-1} = 3, 但 'on' 是错的)
    x_tm1_state = ['The', '[M]', 'cat', 'on', '[M]','[M]']





    # 模拟 TPS 的输出: 概率分布 p (L=5)
    # (只需要为 t-1 时的 [M] 位置提供概率)
    tps_probs = [
        {},  # pos 0: 不是 [M]
        {'sat': 0.6, 'is': 0.3, 'ran': 0.1},  # pos 1: 是 [M]
        {},  # pos 2: 不是 [M]
        {},  # pos 3: 不是 [M]
        {'the': 0.5, 'a': 0.4, 'dog': 0.1},  # pos 4: 是 [M]
        {'pat': 0.7, 'ground': 0.15, 'blanket': 0.15}
    ]
    # 模拟 UPS 的输出: 置信度分数 h (L=5)
    # 位置索引:   0      1      2       3      4
    # Token:   'The'  '[M]'  'cat'   'on'   '[M]'
    # h_scores: 3.0,   2.5,   2.8,   -1.0,   1.5
    h_scores = [3.0, 2.5, 2.8, -1.0, 1.5]


    #在实际的强化学习过程当中，上述两个结果是TPS采样取得的，因此需要根据当前的句子状态进行多次采样





    sample_policy="default"
    U_n_sampled_order = get_sampled_order(sample_policy, h_scores, K_n)
    pi_unmask = calculate_pi_unmask(h_scores, U_n_sampled_order, sample_policy)

    #x_tm1_state和经过UPS模型预测得到的h_scores会被送入一个采样模型获得x_t_state，就是下一步的实际采样结果
    x_t_state = ['The', '[M]', 'cat', 'on', 'the','pat']
    pi_token = calculate_pi_token(x_tm1_state, x_t_state, tps_probs)
    final_joint_res=calculate_joint_policy(pi_unmask,pi_token)


    print(pi_unmask)
    print(pi_token)
    print(final_joint_res)