# -*- coding: utf-8 -*-
import numpy as np


def calculate_pi_unmask(all_scores_h, sampled_indices_U_n, sample_policy):
    """
    计算 pi_unmask (Eq. 6) 的概率。

    Args:
        all_scores_h (list): UPS 为所有 L 个位置生成的置信度分数 (logits)。
        sampled_indices_U_n (list): 一个*有序*列表，包含 K_n 个被采样的位置索引。
        sample_policy :采样策略，默认从置信度高的往下采样
    """

    print("--- 开始计算 pi_unmask ---")

    # 1. 将所有 logits 分数 h 转换为 exp(h) 权重。
    # 我们使用一个字典，键是索引(0到L-1)，值是exp(h)权重。
    # 这样方便我们模拟“无放回”采样。
    exp_scores = {i: np.exp(h) for i, h in enumerate(all_scores_h)}

    # 2. 复制一份作为“可采样池” (available pool)
    # 字典 available_scores 模拟了公式中的求和下标 j
    available_scores = dict(exp_scores)

    # 3. 初始化总概率为 1.0，用于连乘
    total_probability = 1.0

    if sample_policy == "default":
        # 4. 遍历这个 *有序* 的采样列表 U_n
        # k 从 1 到 K_n
        for step_k, sampled_index in enumerate(sampled_indices_U_n):
            # 5. 计算分母：
            #    公式中的 sum_{j not in {u_n(1)...u_n(k-1)}} exp(h_j)
            #    这等价于“可采样池”中所有值的总和
            denominator = sum(available_scores.values())

            # 6. 计算分子：
            #    公式中的 exp(h_{u_n(k)})
            #    即本次被采样的索引对应的 exp(h) 权重
            numerator = available_scores[sampled_index]

            # 7. 计算当前步骤 k 的概率
            step_prob = numerator / denominator

            # --- 打印详细的计算步骤 ---
            print(f"\n[第 k={step_k + 1} 步采样]")
            print(f"  采样的索引 (u_n(k)): {sampled_index}")
            print(f"  分子 (exp[h_{sampled_index}]): {numerator:.4f}")
            print(f"  可采样池中的索引 j: {list(available_scores.keys())}")
            print(f"  分母 (Sum(exp[h_j])): {denominator:.4f}")
            print(f"  本步概率 (P_k): {step_prob:.4f}")
            # ------------------------

            # 8. 累积连乘总概率
            total_probability *= step_prob

            # 9. 关键：无放回采样。
            #    将这个索引从“可采样池”中移除，保证它不会被下次的分母计算在内。
            del available_scores[sampled_index]

    print("\n=====================================")
    print(f"计算完成。")
    print(f"最终的 pi_unmask 概率: {total_probability:.4f}")
    return total_probability


def get_sampled_order(sample_policy, h_scores, K_n):
    if sample_policy == "default":
        # "default" 策略：贪婪地选择分数最高的 K_n 个

        # 1. 将分数与它们的原始索引配对
        #    使用 enumerate() 得到 [(0, 3.0), (1, 2.5), (2, 2.8), ...]
        indexed_scores = list(enumerate(h_scores))

        # 2. 根据分数（元组的第二个元素 x[1]）进行降序排序
        #    key=lambda x: x[1] 表示按元组的第2项(score)排序
        #    reverse=True 表示降序（分数从高到低）
        sorted_indexed_scores = sorted(indexed_scores, key=lambda x: x[1], reverse=True)

        # 3. 提取排序后的前 K_n 个元组
        top_k_tuples = sorted_indexed_scores[:K_n]

        # 4. 从元组中仅提取索引（元组的第一个元素 x[0]）
        #    这个列表的顺序是按照分数从高到低排列的
        sampled_indices = [index for index, score in top_k_tuples]

        return sampled_indices

    elif sample_policy == "stochastic":
        # 这是一个占位符，用于未来的随机采样（如 Plackett-Luce）
        # 在 RL 训练中会用到
        print(f"警告：尚未实现 'stochastic' 策略。")
        # 我们可以返回 "default" 作为后备
        return get_sampled_order("default", h_scores, K_n)

    else:
        raise ValueError(f"未知的采样策略: {sample_policy}")


if __name__ == '__main__':
    # --- 主程序 ---

    # 1. "随便设计"：我们使用前一个例子中的置信度分数 h (L=5)
    # 位置索引:   0      1      2       3      4
    # Token:   'The'  '[M]'  'cat'   'on'   '[M]'
    # h_scores: 3.0,   2.5,   2.8,   -1.0,   1.5
    # h_scores是由ups得到的置信度分数
    h_scores = [5.0,3.0, 2.5, 2.8, -1.0, 1.5,6.5,7.8]

    # 2. 设定我们 *假定* 的采样顺序 U_n (K_n=3)
    # 我们假定模型按此顺序采样了 3 个位置：
    # 第1个采样: 位置 0 ('The')
    # 第2个采样: 位置 2 ('cat')
    # 第3个采样: 位置 1 ('[M]')
    # (位置 3 和 4 未被选中)



    print(f"输入置信度 (h_scores): {h_scores}")
    sample_policy="default"
    K_n=5
    U_n_sampled_order=get_sampled_order(sample_policy,h_scores,K_n)
    print(U_n_sampled_order)
    # 3. 运行计算
    final_prob = calculate_pi_unmask(h_scores, U_n_sampled_order, sample_policy)
    print(final_prob)
    # # 4. 验证结果
    # target_prob = 0.1317
    # assert np.isclose(final_prob, target_prob, atol=0.0001)
    # print(f"验证成功：计算结果 {final_prob:.4f} 与目标 {target_prob} 一致。")


