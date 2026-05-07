import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


def calculate_quality_metrics(series, sample_size=50000):
    """
    计算平稳性(ADF)和可预测性(Permutation Entropy)
    """
    # 清洗数据
    data = series.dropna().values
    n = len(data)


    # --- 1. ADF 平稳性检测 ---
    # 对于 60w 条数据，全量 ADF 极慢。我们取最近的或随机采样的 5000 点进行估计
    if n > sample_size:
        adf_data = data[-sample_size:]
    else:
        adf_data = data

    unique, counts = np.unique(data, return_counts=True)
    max_proportion = np.max(counts) / len(data)
    if max_proportion >= 0.8:
        # 常数序列是平稳的，且完全可预测
        return {
            'Is_Stationary': True,
            'ADF_p_value': 0.0,          # 原假设被拒绝，p 值极小
            'adf_stats': -np.inf,         # 统计量可设为负无穷
            'Predictability_Score': 1.0   # 完全可预测
        }

    res_adf = adfuller(adf_data,autolag='AIC')
    adf_stats = res_adf[0]
    adf_p_value = res_adf[1]
    is_stationary = adf_p_value < 0.05

    # --- 2. 排列熵 (Permutation Entropy) 计算可预测性 ---
    # 逻辑：观察长度为 m 的序列中，升降序模式的丰富度
    def permutation_entropy(time_series, m=3, delay=1):
        n = len(time_series)
        patterns = []
        for i in range(n - delay * (m - 1)):
            # 提取一个小片段的排序索引
            chunk = time_series[i: i + delay * m: delay]
            patterns.append(tuple(np.argsort(chunk)))

        # 计算模式出现的频率
        _, counts = np.unique(patterns, axis=0, return_counts=True)
        probs = counts / len(patterns)
        # 计算香农熵
        pe = -np.sum(probs * np.log2(probs))
        # 归一化到 [0, 1]
        return pe / np.log2(np.math.factorial(m))

    # 取样计算可预测性 (提高效率)
    pe_value = permutation_entropy(data[:sample_size], m=3)
    predictability = 1 - pe_value  # 转化：熵越低，可预测性越高

    return {
        "adf_stats":adf_stats,
        "ADF_p_value": adf_p_value,
        "Is_Stationary": is_stationary,
        "Predictability_Score": predictability
    }

# === 使用示例 ===
# metrics = calculate_quality_metrics(df['17TT_1057A'])
# print(f"平稳性: {'是' if metrics['Is_Stationary'] else '否'} (p={metrics['ADF_p_value']:.4f})")
# print(f"可预测性得分 (0-1): {metrics['Predictability_Score']:.4f}")