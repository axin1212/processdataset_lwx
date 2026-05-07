import numpy as np
import pandas as pd


def detect_periodicity(series, nlags=2000, threshold=0.3):
    """
    基于快速 ACF 自动判定信号是否有周期性

    返回:
    is_periodic (bool): 是否检测到周期
    period (int): 检测到的主周期步数 (若无则为 None)
    confidence (float): 周期性的强度 (0-1)
    """
    # 1. 快速 FFT ACF 计算 (复用之前的极速算子)
    x = series.dropna().values
    n = len(x)
    if n < nlags: nlags = n // 2

    n_fft = 2 ** int(np.ceil(np.log2(2 * n - 1)))
    x_centered = x - np.mean(x)
    X_freq = np.fft.fft(x_centered, n=n_fft)
    S = X_freq * np.conj(X_freq)
    acf_raw = np.fft.ifft(S).real
    acf_vals = acf_raw[:nlags + 1] / acf_raw[0]

    # 2. 统计显著性基准 (95% 置信区间阈值)
    ci_bound = 1.96 / np.sqrt(n)

    # 3. 寻找局部最大值 (排除 Lag 0 附近的数据)
    # 我们从 Lag 5 开始寻找，避开紧邻 Lag 0 的高相关区域
    from scipy.signal import find_peaks

    # 寻找所有波峰
    # height 设置为 max(threshold, ci_bound)，确保波峰既具有物理意义又具有统计意义
    search_threshold = max(threshold, ci_bound)
    peaks, properties = find_peaks(acf_vals[5:], height=search_threshold, distance=10)

    if len(peaks) > 0:
        # 获取最高波峰的位置
        best_peak_idx = np.argmax(properties['peak_heights'])
        main_period = peaks[best_peak_idx] + 5  # 补偿偏移量
        strength = properties['peak_heights'][best_peak_idx]

        return True, main_period, strength
    else:
        return False, None, 0.0

# === 实战调用 ===
# is_periodic, period, score = detect_periodicity(df['sensor_signal'])

# if is_periodic:
#     print(f"✅ 检测到周期性！主周期为 {period} 个采样点，相关强度: {score:.2f}")
# else:
#     print("❌ 未检测到明显周期性，该数据倾向于随机噪声或纯趋势。")