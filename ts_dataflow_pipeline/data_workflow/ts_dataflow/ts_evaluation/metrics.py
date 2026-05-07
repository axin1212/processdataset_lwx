# -*- coding: utf-8 -*-
"""
evaluation_metrics 包的核心指标计算函数
提供独立的指标计算函数，可以单独调用
"""

import numpy as np
try:
    from scipy.integrate import simpson
except ImportError:
    from scipy.integrate import simps as simpson
from scipy.spatial.distance import jensenshannon
from scipy.stats import skew, kurtosis
from scipy.signal import find_peaks
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Union, Tuple
import warnings
import pandas as pd
from typing import List, Optional
from numba import jit  # 引入 numba


# 将计算逻辑提取为独立的静态函数，并加上装饰器
@jit(nopython=True)
def _calculate_dtw_jit(y_true, y_pred, window):
    n = len(y_true)
    m = len(y_pred)
    
    # 保持原有的窗口逻辑
    if window is None:
        window = max(n, m)
    window = max(window, abs(n - m))
    
    # 使用 float64 以保证精度一致
    D = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    D[0, 0] = 0.0
    
    for i in range(1, n + 1):
        jmin = max(1, i - window)
        jmax = min(m, i + window)
        ai = y_true[i - 1]
        
        for j in range(jmin, jmax + 1):
            cost = abs(ai - y_pred[j - 1])
            # Numba 会自动优化这个 min 操作
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
            
    return D[n, m]

def calculate_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算均方误差 MSE"""
    y_true, y_pred = _validate_arrays(y_true, y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算均方根误差 RMSE"""
    return float(np.sqrt(calculate_mse(y_true, y_pred)))


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算平均绝对误差 MAE"""
    y_true, y_pred = _validate_arrays(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算平均绝对百分比误差 MAPE"""
    y_true, y_pred = _validate_arrays(y_true, y_pred)
    mask_nonzero = y_true != 0
    if np.any(mask_nonzero):
        return float(np.mean(np.abs((y_true[mask_nonzero] - y_pred[mask_nonzero]) / y_true[mask_nonzero])) * 100)
    else:
        return float('nan')


def calculate_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算对称平均绝对百分比误差 SMAPE"""
    y_true, y_pred = _validate_arrays(y_true, y_pred)
    denominator = (np.abs(y_true) + np.abs(y_pred))
    mask_nonzero = denominator != 0
    if np.any(mask_nonzero):
        return 100 * float(np.mean(2 * np.abs(y_true[mask_nonzero] - y_pred[mask_nonzero]) / denominator[mask_nonzero]))
    else:
        return float('nan')


def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算决定系数 R²"""
    y_true, y_pred = _validate_arrays(y_true, y_pred)
    return float(r2_score(y_true, y_pred))


def calculate_tda(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算趋势方向准确率 TDA"""
    y_true, y_pred = _validate_arrays(y_true, y_pred)
    if len(y_true) < 2:
        return float('nan')
    true_dir = np.sign(np.diff(y_true))
    pred_dir = np.sign(np.diff(y_pred))

    # 检查是否为常数序列
    def is_constant(arr):
        return np.all(arr == arr[0]) or np.std(arr) < 1e-8
        
    is_true_constant = is_constant(y_true)
    is_pred_constant = is_constant(y_pred)

    # 处理各种常数序列情况
    if is_true_constant and is_pred_constant:
        # 两个都是常数序列
        return 0.0 if np.abs(y_true[0] - y_pred[0]) < 1e-8 else 1.0
    elif is_true_constant or is_pred_constant:
        # 一个常数一个非常数，趋势完全不同
        return 1.0

    valid_indices = ~(np.isnan(true_dir) | np.isnan(pred_dir))
    if not np.any(valid_indices):
        return float('nan')
    correct = np.sum(true_dir[valid_indices] == pred_dir[valid_indices])
    return float(correct / np.sum(valid_indices))


def calculate_tid(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算趋势强度偏差率 TID"""
    y_true, y_pred = _validate_arrays(y_true, y_pred)
    if len(y_true) < 2:
        return float('nan')
    delta_true = np.diff(y_true)
    delta_pred = np.diff(y_pred)

    # 检查是否为常数序列
    def is_constant(arr):
        return np.all(arr == arr[0]) or np.std(arr) < 1e-8
        
    is_true_constant = is_constant(y_true)
    is_pred_constant = is_constant(y_pred)
        
    # 处理各种常数序列情况
    if is_true_constant and is_pred_constant:
        # 两个都是常数序列
        return 0.0 if np.abs(y_true[0] - y_pred[0]) < 1e-8 else 1.0
    elif is_true_constant or is_pred_constant:
        # 一个常数一个非常数，趋势完全不同
        return 1.0

    mask_nonzero = (delta_true != 0) & ~np.isnan(delta_true) & ~np.isnan(delta_pred)
    if np.any(mask_nonzero):
        deviations = np.abs(delta_pred[mask_nonzero] / delta_true[mask_nonzero] - 1)
        return float(np.mean(deviations))
    else:
        return float('nan')


def calculate_tipd(y_true: np.ndarray, y_pred: np.ndarray, tolerance: int = 2) -> float:
    """计算趋势转折点检测率 TIPD"""
    y_true, y_pred = _validate_arrays(y_true, y_pred)

    # 检查是否为常数序列
    def is_constant(arr):
        return np.all(arr == arr[0]) or np.std(arr) < 1e-8
        
    is_true_constant = is_constant(y_true)
    is_pred_constant = is_constant(y_pred)
        
    # 处理各种常数序列情况
    if is_true_constant and is_pred_constant:
        return 1.0 if np.abs(y_true[0] - y_pred[0]) < 1e-8 else 0.0
    elif is_true_constant or is_pred_constant:
        # 一个常数一个非常数，转折点完全不匹配
        return 0.0

    true_ips = _detect_inflection_points(y_true)
    pred_ips = _detect_inflection_points(y_pred)

    matched = 0
    for t in true_ips:
        if any(abs(t - p) <= tolerance for p in pred_ips):
            matched += 1

    total_true = len(true_ips)
    return float(matched / total_true if total_true > 0 else float('nan'))


def calculate_vas(y_true: np.ndarray, y_pred: np.ndarray,
                  weights: Tuple[float, float, float, float] = (0.4, 0.25, 0.2, 0.15),
                  ssim_win=None, dtw_window=None, normalize: bool = True) -> float:
    """计算视觉对齐评分 VAS（综合 SSIM + DTW + Peak + GlobalStat）"""
    result = _compute_VAS_plus(y_true, y_pred, weights, ssim_win, dtw_window, normalize)
    return result["VAS"]


def calculate_ssim(y_true: np.ndarray, y_pred: np.ndarray, win=None, K1=0.01, K2=0.03) -> float:
    """计算一维结构相似性 SSIM"""
    return _ssim_1d(y_true, y_pred, win, K1, K2)


def calculate_dtw_similarity(y_true: np.ndarray, y_pred: np.ndarray, window=None) -> float:
    """计算 DTW 相似度（DTW 距离的指数衰减形式）"""
    dtw = _dtw_distance(y_true, y_pred, window)
    dtw_scale = len(y_true) * (np.std(y_true) + 1e-8)
    return float(np.exp(-dtw / (dtw_scale + 1e-12)))


def calculate_peak_score(x: np.ndarray, y: np.ndarray, max_peaks=10, max_lag_ratio=0.1, min_tau_a=0.05) -> float:
    """计算峰值匹配得分"""
    return _peak_score(x, y, max_peaks, max_lag_ratio, min_tau_a)


def calculate_global_stat_score(x: np.ndarray, y: np.ndarray) -> float:
    """计算全局统计结构相似度"""
    return _global_stat_score(x, y)


def calculate_trend_matching(y_true: np.ndarray, y_pred: np.ndarray, k=0.03) -> float:
    """计算趋势匹配度"""
    y_true = y_true.astype(np.float64)
    y_pred = y_pred.astype(np.float64)

    arr1_diff = np.diff(y_true)
    arr2_diff = np.diff(y_pred)

    angle_deg = _get_angle(arr1_diff, arr2_diff)
    score = _get_score(angle_deg, k)

    mask = np.sign(arr1_diff * arr2_diff)
    score[mask == -1] *= 0.7

    return float(np.mean(score))


def calculate_amplitude_matching(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算幅值匹配度"""
    y_true = y_true.astype(np.float64)
    y_pred = y_pred.astype(np.float64)

    periods_true = _total_segment_max_period(y_true.reshape(1, -1, 1)).squeeze()
    periods_pred = _total_segment_max_period(y_pred.reshape(1, -1, 1)).squeeze()

    normal_true, normal_pred = _normalization_1d(y_true, y_pred, periods_true, periods_pred)

    diff = np.abs(normal_true - normal_pred)
    area = simpson(diff)
    amplitude = 1 - area / (len(diff) - 1)
    return float(amplitude)

def prediction_hit_rate(y_true, y_pred, threshold_percent=0.05, return_count=False):
    """
    预测命中率 - 计算预测值落在真实值阈值范围内的比例或个数
    
    参数:
        y_true: 真实值序列
        y_pred: 预测值序列  
        threshold_percent: 阈值百分比，默认5%
        return_count: 是否返回命中个数，默认False返回命中率
    
    返回:
        命中率 (0-1之间的浮点数) 或命中个数 (整数)
    """
    # y_true = np.asarray(y_true, dtype=float)
    # y_pred = np.asarray(y_pred, dtype=float)
    assert len(y_true) == len(y_pred)
    
    if len(y_true) == 0:
        return 0 if return_count else 1.0
    
    # 计算每个真实值的阈值范围
    threshold_ranges = np.abs(y_true) * threshold_percent
    
    # 计算预测值与真实值的绝对误差
    absolute_errors = np.abs(y_pred - y_true)
    
    # 判断是否命中：绝对误差 <= 阈值范围
    hits = absolute_errors <= threshold_ranges
    
    # 根据参数返回命中个数或命中率
    if return_count:
        hits_num = int(np.sum(hits))
        return hits_num
    else:
        hit_ratio = float(np.mean(hits.astype(float)))
        return hit_ratio

# ==================== 内部辅助函数 ====================
def _total_segment_max_period(data):
    """获取最大纵坐标范围"""
    if data.ndim == 1:
        data = data.reshape(1, -1, 1)
    delta = np.max(data, axis=1) - np.min(data, axis=1)
    return np.percentile(delta, 99.9, axis=0)

def _validate_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """验证并预处理数组"""
    y_true = np.asarray(y_true, dtype=np.float64).flatten()
    y_pred = np.asarray(y_pred, dtype=np.float64).flatten()

    if len(y_true) != len(y_pred):
        min_len = min(len(y_true), len(y_pred))
        y_true = y_true[:min_len]
        y_pred = y_pred[:min_len]

    # 过滤 NaN
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    return y_true[mask], y_pred[mask]


def _detect_inflection_points(y: np.ndarray) -> np.ndarray:
    """检测趋势转折点"""
    if len(y) < 3:
        return np.array([])
    first_diff = np.diff(y)
    second_diff = np.diff(first_diff)
    valid_indices = ~(np.isnan(second_diff[:-1]) | np.isnan(second_diff[1:]))
    inflection_indices = np.where((second_diff[:-1] * second_diff[1:] < 0) & valid_indices)[0] + 1
    return inflection_indices


def _get_score(angle_deg, k):
    """根据角度计算得分"""
    numerator = 1 - np.exp(-k * angle_deg)
    denominator = 1 - np.exp(-k * 180)
    score = 1 - numerator / denominator
    return score


def _get_angle(arr1_diff, arr2_diff):
    """计算角度"""
    dot = arr1_diff * arr2_diff + 1
    mag1 = np.sqrt(arr1_diff ** 2 + 1)
    mag2 = np.sqrt(arr2_diff ** 2 + 1)
    cos_theta = dot / (mag1 * mag2 + 1e-8)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    angle_rad = np.arccos(cos_theta)
    angle_deg = np.degrees(angle_rad)
    return angle_deg


def _dtw_distance(y_ture, y_pred, window=None):
    """
    计算 DTW 距离 - Numba 加速版
    """
    # 确保输入是 float 类型 numpy 数组
    y_ture = np.asarray(y_ture, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
        
    # 处理 window 默认值，传给 jit 函数时 window 不能为 None (Numba 类型限制)
    # 但为了保证逻辑完全一致，我们在 jit 函数内部处理或在这里处理皆可
    # 这里为了配合上面的 jit 函数签名，我们传入 -1 代表 None，或者直接计算好
    n, m = len(y_ture), len(y_pred)
    if window is None:
        calc_window = max(n, m) # 这里的逻辑传进去即可
    else:
        calc_window = window
            
    # 调用加速后的函数
    return _calculate_dtw_jit(y_ture, y_pred, calc_window)


def _ssim_1d(y_true, y_pred, win=None, K1=0.01, K2=0.03):
    """
    一维版 SSIM - 优化版本，使用向量化滑动窗口
    """
    x = np.asarray(y_true, dtype=float)
    y = np.asarray(y_pred, dtype=float)
    assert len(x) == len(y)
    N = len(x)
        
    if win is None:
        win = max(3, N // 20)
        
    # 如果窗口大于序列长度，直接计算全局SSIM
    if win >= N:
        if N == 0:
            return 1.0
        mu_x = x.mean()
        mu_y = y.mean()
        sigma_x = x.std(ddof=1) if N > 1 else 0.0
        sigma_y = y.std(ddof=1) if N > 1 else 0.0
        cov = np.cov(x, y, ddof=1)[0, 1] if N > 1 else 0.0
            
        L = max(np.max(x) - np.min(x), 1e-8)
        C1 = (K1 * L) ** 2 + 1e-12
        C2 = (K2 * L) ** 2 + 1e-12
            
        if sigma_x == 0 and sigma_y == 0:
            return 1.0 if abs(mu_x - mu_y) < 1e-8 else 0.0
            
        num = (2 * mu_x * mu_y + C1) * (2 * cov + C2)
        den = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x ** 2 + sigma_y ** 2 + C2)
        return float(np.clip(num / (den + 1e-12), 0.0, 1.0))
        
    # 向量化滑动窗口计算
    L = max(np.max(x) - np.min(x), 1e-8)
    C1 = (K1 * L) ** 2 + 1e-12
    C2 = (K2 * L) ** 2 + 1e-12
        
    # 创建滑动窗口视图 (避免内存复制)
    def sliding_window_view(arr, window_size):
        return np.lib.stride_tricks.sliding_window_view(arr, window_size)
        
    try:
        # 使用NumPy的sliding_window_view (1.20.0+)
        x_windows = sliding_window_view(x, win)
        y_windows = sliding_window_view(y, win)
    except AttributeError:
        # 兼容旧版本NumPy
        shape = (N - win + 1, win)
        strides = (x.strides[0], x.strides[0])
        x_windows = np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)
        y_windows = np.lib.stride_tricks.as_strided(y, shape=shape, strides=strides)
        
    # 批量计算均值
    mu_x = np.mean(x_windows, axis=1)
    mu_y = np.mean(y_windows, axis=1)
        
    # 批量计算标准差和协方差
    if win > 1:
        # 中心化数据
        x_centered = x_windows - mu_x[:, None]
        y_centered = y_windows - mu_y[:, None]
            
        # 计算标准差
        sigma_x = np.sqrt(np.sum(x_centered ** 2, axis=1) / (win - 1))
        sigma_y = np.sqrt(np.sum(y_centered ** 2, axis=1) / (win - 1))
            
        # 计算协方差
        cov = np.sum(x_centered * y_centered, axis=1) / (win - 1)
    else:
        # 窗口大小为1的特殊情况
        sigma_x = np.zeros_like(mu_x)
        sigma_y = np.zeros_like(mu_y)
        cov = np.zeros_like(mu_x)
        
    # 处理标准差为0的情况
    zero_std_mask = (sigma_x == 0) & (sigma_y == 0)
        
    # 计算SSIM分子和分母
    num = (2 * mu_x * mu_y + C1) * (2 * cov + C2)
    den = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x ** 2 + sigma_y ** 2 + C2)
        
    # 计算SSIM值
    ssim_vals = np.zeros_like(mu_x)
        
    # 正常情况
    normal_mask = ~zero_std_mask
    ssim_vals[normal_mask] = num[normal_mask] / (den[normal_mask] + 1e-12)
        
    # 标准差都为0的情况
    ssim_vals[zero_std_mask] = np.where(
        np.abs(mu_x[zero_std_mask] - mu_y[zero_std_mask]) < 1e-8, 1.0, 0.0
    )
        
    return float(np.clip(np.mean(ssim_vals), 0.0, 1.0)) if len(ssim_vals) > 0 else 1.0

def _peak_score(x, y, max_peaks=10, max_lag_ratio=0.1, min_tau_a=0.05):
    """
    峰值匹配得分 - 优化版本
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    N = len(x)

    # 先检查是否为常数序列
    def is_constant(arr):
        return np.all(arr == arr[0]) or np.std(arr) < 1e-8
    
    is_x_constant = is_constant(x)
    is_y_constant = is_constant(y)
    
    # 如果两个都是常数序列
    if is_x_constant and is_y_constant:
        # 值相等则给满分
        if np.abs(x[0] - y[0]) < 1e-8:
            return 1.0
        else:
            # 基于相对误差的比例评分
            base_value = max(np.abs(x[0]), np.abs(y[0]), 1e-8)
            relative_error = np.abs(x[0] - y[0]) / base_value
            
            # 根据相对误差大小给分
            if relative_error < 0.01:    # 1%以内
                return 0.9
            elif relative_error < 0.02:  # 2%以内
                return 0.8
            elif relative_error < 0.05:  # 5%以内
                return 0.6
            elif relative_error < 0.1:   # 10%以内
                return 0.4
            elif relative_error < 0.2:   # 20%以内
                return 0.2
            else:                        # 超过20%
                return 0.0

    prom_x = max(0.05 * np.std(x), 1e-6)
    prom_y = max(0.05 * np.std(y), 1e-6)
    px, _ = find_peaks(x, prominence=prom_x)
    py, _ = find_peaks(y, prominence=prom_y)

    if len(px) > 0:
        px = px[np.argsort(x[px])][::-1][:max_peaks]
    if len(py) > 0:
        py = py[np.argsort(y[py])][::-1][:max_peaks]

    if len(px) == 0 and len(py) == 0:
        return 1.0
    if len(px) == 0 or len(py) == 0:
        if np.std(x) < 1e-3 and np.std(y) < 1e-3:
            return 0.8
        return 0.0

    sigma_y = np.std(x) if np.std(x) > 0 else 1.0
    max_lag = max(1, int(max_lag_ratio * N))
    tau_t = max(1, 0.02 * N)
    tau_a = max(0.5 * sigma_y, min_tau_a)

    # 向量化优化：为每个px找到最近的py
    # 使用广播计算所有px和py之间的距离矩阵
    dist_matrix = np.abs(px[:, None] - py[None, :])
    
    # 找到每个px对应的最近py的索引
    nearest_indices = np.argmin(dist_matrix, axis=1)
    nearest_py = py[nearest_indices]
    
    # 计算时间差和幅度差
    dt = np.abs(px - nearest_py)
    da = y[nearest_py] - x[px]
    
    # 应用条件计算得分
    valid_mask = dt <= max_lag
    
    # 计算时间和幅度的相似度得分
    s_t = np.exp(-(dt ** 2) / (2 * tau_t ** 2))
    s_a = np.exp(-(da ** 2) / (2 * tau_a ** 2))
    
    # 组合得分，对于超过max_lag的设为0
    scores = s_t * s_a
    scores[~valid_mask] = 0.0
    
    return float(np.mean(scores)) if len(scores) > 0 else 0.0

def _global_stat_score(x, y):
    """
    全局统计结构相似度 (GlobalStatSim)
    综合均值、方差、偏度、峰度和分布相似性
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y):
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
    
    # 检查是否为常数序列
    def is_constant(arr):
        return np.all(arr == arr[0]) or np.std(arr) < 1e-8

    is_x_constant = is_constant(x)
    is_y_constant = is_constant(y)
    
    # 均值、方差计算
    mean_x, mean_y = np.mean(x), np.mean(y)
    std_x, std_y = np.std(x), np.std(y)

    # 偏度和峰度处理：常数序列置为0
    if is_x_constant:
        skew_x, kurt_x = 0.0, 0.0
    else:
        try:
            skew_x = skew(x) if std_x > 1e-8 else 0.0
            kurt_x = kurtosis(x) if std_x > 1e-8 else 0.0
        except:
            skew_x, kurt_x = 0.0, 0.0
    
    if is_y_constant:
        skew_y, kurt_y = 0.0, 0.0
    else:
        try:
            skew_y = skew(y) if std_y > 1e-8 else 0.0
            kurt_y = kurtosis(y) if std_y > 1e-8 else 0.0
        except:
            skew_y, kurt_y = 0.0, 0.0

    # 均值、方差、偏度、峰度
    stats_x = np.array([mean_x, std_x, skew_x, kurt_x])
    stats_y = np.array([mean_y, std_y, skew_y, kurt_y])

    diff = np.abs(stats_x - stats_y)
    diff_norm = diff / (np.abs(stats_x) + np.abs(stats_y) + 1e-8)
    stat_score = np.exp(-np.mean(diff_norm))

    # 直方图分布相似度（JS 距离）
    hist_x, _ = np.histogram(x, bins=30, range=(min(x.min(), y.min()), max(x.max(), y.max())), density=True)
    hist_y, _ = np.histogram(y, bins=30, range=(min(x.min(), y.min()), max(x.max(), y.max())), density=True)
    hist_x += 1e-8
    hist_y += 1e-8
    hist_x /= hist_x.sum()
    hist_y /= hist_y.sum()
    jsd = jensenshannon(hist_x, hist_y)
    hist_score = np.exp(-3 * jsd)

    return float(0.6 * stat_score + 0.4 * hist_score)

def _compute_VAS_plus(y_true, y_pred,
                      weights=(0.4, 0.25, 0.2, 0.15),
                      ssim_win=None, dtw_window=None, normalize=True):
    """计算 VAS+"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) != len(y_pred):
        n = min(len(y_true), len(y_pred))
        y_true, y_pred = y_true[:n], y_pred[:n]

    if np.allclose(y_true, y_true[0], atol=1e-8) and np.allclose(y_pred, y_true[0], atol=1e-8):
        return {"VAS": 1.0, "SSIM": 1.0, "DTW_sim": 1.0, "Peak_score": 1.0, "GlobalStat": 1.0}

    if normalize:
        y_true = (y_true - np.mean(y_true)) / (np.std(y_true) + 1e-8)
        y_pred = (y_pred - np.mean(y_pred)) / (np.std(y_pred) + 1e-8)

    ssim = _ssim_1d(y_true, y_pred, win=ssim_win)
    dtw = _dtw_distance(y_true, y_pred, window=dtw_window)
    dtw_scale = len(y_true) * (np.std(y_true) + 1e-8)
    dtw_sim = float(np.exp(-dtw / (dtw_scale + 1e-12)))
    pscore = _peak_score(y_true, y_pred)
    gstat = _global_stat_score(y_true, y_pred)

    w1, w2, w3, w4 = weights
    vas = w1 * ssim + w2 * dtw_sim + w3 * pscore + w4 * gstat

    return {
        "VAS": vas,
        "SSIM": ssim,
        "DTW_sim": dtw_sim,
        "Peak_score": pscore,
        "GlobalStat": gstat
    }

def _normalization_1d(y_true, y_pred, periods_true, periods_pred):
    """一维归一化"""
    min_true, max_true = np.min(y_true), np.max(y_true)
    min_pred, max_pred = np.min(y_pred), np.max(y_pred)

    if (max_true - min_true) < periods_true:
        normal_true = (y_true - min_true) / (periods_true + 1e-8)
    else:
        normal_true = (y_true - min_true) / (max_true - min_true + 1e-8)

    if (max_pred - min_pred) < periods_pred:
        normal_pred = (y_pred - min_pred) / (periods_pred + 1e-8)
    else:
        normal_pred = (y_pred - min_pred) / (max_pred - min_pred + 1e-8)

    return normal_true, normal_pred


def test_metrics_calculation():
    """测试VAS及相关指标的计算"""
    
    # 测试数据
    # y_pred = [1.7218, 1.7218, 1.7218, 1.7218, 1.7218, 1.7218, 1.7218, 1.7218,
    #               1.7218, 1.7218, 1.7218, 1.7218]

    # y_true = [0.7214, 0.7214, 0.7214, 0.7214, 0.7214, 0.7214, 0.7214, 0.7214,
    #               0.7214, 0.7214, 0.7214, 0.7214]
    
    
    y_pred = np.array([0.72837591, 0.72843373, 0.72504038, 0.72524422, 0.72723609,
                  0.7296657, 0.72975588, 0.73074377, 0.72664541, 0.72382706,
                  0.72252572, 0.72450048])
    y_true = np.array([0.7214, 0.7214, 0.7214, 0.7214, 0.7214, 0.7214, 0.7214, 0.7214,
                  0.7214, 0.7214, 0.7214, 0.7214])

    
    print("=== 测试数据 ===")
    print(f"y_true: {y_true}")
    print(f"y_pred: {y_pred}")
    print(f"数据长度: true={len(y_true)}, pred={len(y_pred)}")
    print(f"y_true方差: {np.std(y_true):.10f}")
    print(f"y_pred方差: {np.std(y_pred):.10f}")
    print(f"y_true是否恒定: {np.allclose(y_true, y_true[0], atol=1e-8)}")
    print(f"y_pred是否恒定: {np.allclose(y_pred, y_pred[0], atol=1e-8)}")
    print()
    
    # 创建计算器实例
    # 需要将数据转换为3D格式 (patterns, pred_len, num_targets)
    pred_data = np.array(y_pred).reshape(1, len(y_pred), 1)
    true_data = np.array(y_true).reshape(1, len(y_true), 1)
    
    print("=== 直接调用各个指标计算函数 ===")
    
    # 测试单个样本和目标的指标计算
    sample_idx = 0
    target_idx = 0
    
    # 获取单个序列
    y_true_flat = true_data[sample_idx, :, target_idx]
    y_pred_flat = pred_data[sample_idx, :, target_idx]
    
    print(f"处理后的数据形状: true={y_true_flat.shape}, pred={y_pred_flat.shape}")
    print()
    
    # 1. 计算VAS综合指标
    try:
        vas_result = _compute_VAS_plus(y_true_flat, y_pred_flat)
        print("=== VAS综合指标结果 ===")
        for key, value in vas_result.items():
            print(f"{key}: {value:.6f}")
    except Exception as e:
        print(f"VAS计算错误: {e}")
        vas_result = None
    
    print()
    
    # 2. 单独计算各个组件
    print("=== 各个组件单独计算结果 ===")
    
    # SSIM
    try:
        ssim = _ssim_1d(y_true_flat, y_pred_flat)
        print(f"SSIM: {ssim:.6f}")
    except Exception as e:
        print(f"SSIM计算错误: {e}")
        ssim = None
    
    # DTW Similarity
    try:
        dtw = _dtw_distance(y_true_flat, y_pred_flat)
        dtw_scale = len(y_true_flat) * (np.std(y_true_flat) + 1e-8)
        dtw_sim = float(np.exp(-dtw / (dtw_scale + 1e-12)))
        print(f"DTW原始距离: {dtw:.6f}")
        print(f"DTW Similarity: {dtw_sim:.6f}")
    except Exception as e:
        print(f"DTW计算错误: {e}")
        dtw_sim = None
    
    # Peak Score
    try:
        peak_score = _peak_score(y_true_flat, y_pred_flat)
        print(f"Peak Score: {peak_score:.6f}")
    except Exception as e:
        print(f"Peak Score计算错误: {e}")
        peak_score = None
    
    # Global Stat Score
    try:
        global_stat = _global_stat_score(y_true_flat, y_pred_flat)
        print(f"Global Stat Score: {global_stat:.6f}")
    except Exception as e:
        print(f"Global Stat Score计算错误: {e}")
        global_stat = None
    
    # 预测命中率
    try:
        hits_ratio = prediction_hit_rate(y_true_flat, y_pred_flat,threshold_percent=0.02)
        print(f"预测命中率: {hits_ratio:.6f}")
    except Exception as e:
        print(f"Global Stat Score计算错误: {e}")
        global_stat = None


    # 4. 检查恒定序列检测逻辑
    print("=== 恒定序列检测逻辑 ===")
    condition = np.allclose(y_true_flat, y_true_flat[0], atol=1e-8) and np.allclose(y_pred_flat, y_true_flat[0], atol=1e-8)
    print(f"恒定序列检测条件: {condition}")
    print(f"y_true接近自身: {np.allclose(y_true_flat, y_true_flat[0], atol=1e-8)}")
    print(f"y_pred接近y_true[0]: {np.allclose(y_pred_flat, y_true_flat[0], atol=1e-8)}")
    print(f"y_true[0] = {y_true_flat[0]}")
    print(f"y_pred范围: [{np.min(y_pred_flat):.6f}, {np.max(y_pred_flat):.6f}]")
    print(f"最大差异: {np.max(np.abs(y_pred_flat - y_true_flat[0])):.6f}")
    
    print()
    
    # 5. 归一化后的数据检查
    print("=== 归一化检查 ===")
    try:
        y_true_norm = (y_true_flat - np.mean(y_true_flat)) / (np.std(y_true_flat) + 1e-8)
        y_pred_norm = (y_pred_flat - np.mean(y_pred_flat)) / (np.std(y_pred_flat) + 1e-8)
        print(f"归一化后y_true: {y_true_norm}")
        print(f"归一化后y_pred: {y_pred_norm}")
        print(f"归一化后y_true方差: {np.std(y_true_norm):.10f}")
        print(f"归一化后y_pred方差: {np.std(y_pred_norm):.10f}")
    except Exception as e:
        print(f"归一化检查错误: {e}")

if __name__ == "__main__":
    test_metrics_calculation()