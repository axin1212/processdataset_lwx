# -*- coding: utf-8 -*-
"""
增强版时序预测评估指标计算类
支持传统误差指标、趋势分析、视觉对齐评分（VAS）、全局统计相似度等

作者: luwangxing
日期: 2025年
"""

import os
import json
import uuid
import numpy as np
try:
    from scipy.integrate import simpson
except ImportError:
    from scipy.integrate import simps as simpson
from scipy.spatial.distance import jensenshannon
from scipy.stats import skew, kurtosis
from typing import Dict, Any, List, Tuple
import tempfile
import shutil
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.signal import find_peaks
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


class EvaluationMetricsCalculator:
    """
    增强版时序预测评估指标计算器

    本类提供全面的时序预测评估指标，包括：
    - 传统误差指标（MAE、RMSE、R²等）
    - 趋势方向与转折点检测（TDA、TIPD）
    - 视觉对齐评分（VAS）：SSIM + DTW + 峰值匹配 + 全局统计相似度
    - 幅值匹配度、样本排序、异常检测等功能
    """

    def __init__(self, pred_data: np.ndarray, true_data: np.ndarray):
        """
        初始化评估计算器

        参数:
            pred_data: 预测值数组，形状为 (样本数, 预测长度, 目标数)
            true_data: 真实值数组，形状与 pred_data 一致
            session_id: 会话ID，用于临时文件存储（可选，自动生成）
            lookback_data: 回看窗口数据，形状为 (样本数, 回看长度, 目标数)（可选）
        """
        # 转换为 float64 避免 JSON 序列化问题
        self.pred = pred_data.astype(np.float64)
        self.true = true_data.astype(np.float64)
        self.num_patterns, self.pred_len, self.num_targets = self.pred.shape



    def trend_direction_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """趋势方向准确率 TDA：预测趋势方向与真实趋势方向一致的比例"""
        if len(y_true) < 2:
            return float('nan')
        true_dir = np.sign(np.diff(y_true))
        pred_dir = np.sign(np.diff(y_pred))
        valid_indices = ~(np.isnan(true_dir) | np.isnan(pred_dir))
        if not np.any(valid_indices):
            return float('nan')
        correct = np.sum(true_dir[valid_indices] == pred_dir[valid_indices])
        return correct / np.sum(valid_indices)

    def trend_intensity_deviation(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """趋势强度偏差率 TID：预测趋势强度与真实趋势强度的相对偏差"""
        if len(y_true) < 2:
            return float('nan')
        delta_true = np.diff(y_true)
        delta_pred = np.diff(y_pred)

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
            return np.mean(deviations)
        else:
            return float('nan')

    def detect_inflection_points(self, y: np.ndarray) -> np.ndarray:
        """检测趋势转折点（二阶导数变号）"""
        if len(y) < 3:
            return np.array([])
        first_diff = np.diff(y)
        second_diff = np.diff(first_diff)
        valid_indices = ~(np.isnan(second_diff[:-1]) | np.isnan(second_diff[1:]))
        inflection_indices = np.where((second_diff[:-1] * second_diff[1:] < 0) & valid_indices)[0] + 1
        return inflection_indices

    def trend_inflection_point_detection_rate(self, y_true: np.ndarray, y_pred: np.ndarray,
                                              tolerance: int = 2) -> float:
        """趋势转折点检测率 TIPD：在容差范围内正确检测到转折点的比例"""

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

        true_ips = self.detect_inflection_points(y_true)
        pred_ips = self.detect_inflection_points(y_pred)

        matched = 0
        for t in true_ips:
            if any(abs(t - p) <= tolerance for p in pred_ips):
                matched += 1

        total_true = len(true_ips)
        return matched / total_true if total_true > 0 else float('nan')

    def get_score(self, angle_deg, k):
        """根据角度计算趋势匹配得分（0~1）"""
        numerator = 1 - np.exp(-k * angle_deg)
        denominator = 1 - np.exp(-k * 180)
        score = 1 - numerator / denominator
        return score

    def get_angle(self, arr1_diff, arr2_diff):
        """计算两个趋势序列的夹角（度）"""
        dot = arr1_diff * arr2_diff + 1
        mag1 = np.sqrt(arr1_diff ** 2 + 1)
        mag2 = np.sqrt(arr2_diff ** 2 + 1)

        cos_theta = dot / (mag1 * mag2 + 1e-8)
        cos_theta = np.clip(cos_theta, -1.0, 1.0)

        angle_rad = np.arccos(cos_theta)
        angle_deg = np.degrees(angle_rad)
        return angle_deg

    def cal_trend(self, arr1, arr2, k=0.03):
        """计算整体趋势匹配度（考虑方向与强度）"""
        arr1_diff = np.diff(arr1, axis=1)
        arr2_diff = np.diff(arr2, axis=1)

        angle_deg = self.get_angle(arr1_diff, arr2_diff)
        score = self.get_score(angle_deg, k)

        # 方向相反时打7折
        mask = np.sign(arr1_diff * arr2_diff)
        score[mask == -1] *= 0.7

        return np.mean(score, axis=1)

    def total_segment_max_period(self, data):
        """获取每个样本片段的最大纵坐标范围（99.9%分位数）"""
        delta = np.max(data, axis=1) - np.min(data, axis=1)
        return np.percentile(delta, 99.9, axis=0)

    def normalization(self, data, periods):
        """自适应归一化：若范围小于周期，则用周期归一；否则用极差归一"""
        min_datas = np.min(data, axis=1, keepdims=True)
        max_datas = np.max(data, axis=1, keepdims=True)
        deltas = max_datas.squeeze(1) - min_datas.squeeze(1)

        masks = deltas < periods
        masks_expanded = masks[:, None, :]

        normal_period_data = (data - min_datas) / (periods + 1e-8)
        normal_minmax_data = (data - min_datas) / (max_datas - min_datas + 1e-8)

        normal_data = np.where(masks_expanded, normal_period_data, normal_minmax_data)
        return normal_data

    def cal_amplitude(self, true_data, pred_data, periods_true, periods_pred):
        """计算幅值匹配度：归一化后积分误差的反向得分"""
        normal_true = self.normalization(true_data, periods_true)
        normal_pred = self.normalization(pred_data, periods_pred)

        diff = np.abs(normal_true - normal_pred)
        area = simpson(diff, axis=1)
        amplitude = 1 - area / (diff.shape[1] - 1)
        return amplitude, normal_true, normal_pred

    # ==================== 高级视觉对齐指标 ====================

    def dtw_distance(self, y_ture, y_pred, window=None):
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

    def ssim_1d(self, y_true, y_pred, win=None, K1=0.01, K2=0.03):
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

    def peak_score(self, x, y, max_peaks=10, max_lag_ratio=0.1, min_tau_a=0.05):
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


    def global_stat_score(self, x, y):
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


    def compute_VAS_plus(self, y_true, y_pred,
                         weights=(0.4, 0.25, 0.2, 0.15),
                         ssim_win=None, dtw_window=None, normalize=True):
        """
        增强版 VAS（视觉对齐评分）——综合四项指标
        权重分配：SSIM(40%) + DTW相似度(25%) + 峰值匹配(20%) + 全局统计(15%)
        """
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

        ssim = self.ssim_1d(y_true, y_pred, win=ssim_win)
        dtw = self.dtw_distance(y_true, y_pred, window=dtw_window)
        dtw_scale = len(y_true) * (np.std(y_true) + 1e-8)
        dtw_sim = float(np.exp(-dtw / (dtw_scale + 1e-12)))
        pscore = self.peak_score(y_true, y_pred)
        gstat = self.global_stat_score(y_true, y_pred)

        w1, w2, w3, w4 = weights
        vas = w1 * ssim + w2 * dtw_sim + w3 * pscore + w4 * gstat

        return {
            "VAS": vas,
            "SSIM": ssim,
            "DTW_sim": dtw_sim,
            "Peak_score": pscore,
            "GlobalStat": gstat
        }
    
    def prediction_hit_rate(self, y_true, y_pred, threshold_percent=0.05, return_count=False):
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

    # ==================== 核心指标计算 ====================

    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, trend, amplitude) -> Dict[str, float]:
        """计算单个样本-目标的完整评估指标"""
        # 过滤 NaN
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true = y_true[mask]
        y_pred = y_pred[mask]

        # 传统误差指标
        mse = np.mean((y_true - y_pred) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(y_true - y_pred))

        mask_nonzero = y_true != 0
        if np.any(mask_nonzero):
            mape = np.mean(np.abs((y_true[mask_nonzero] - y_pred[mask_nonzero]) / y_true[mask_nonzero])) * 100
        else:
            mape = float('nan')

        denominator = (np.abs(y_true) + np.abs(y_pred))
        mask_nonzero = denominator != 0
        if np.any(mask_nonzero):
            smape = 100 * np.mean(2 * np.abs(y_true[mask_nonzero] - y_pred[mask_nonzero]) / denominator[mask_nonzero])
        else:
            smape = float('nan')

        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        if ss_tot > 0:
            r2 = 1 - (ss_res / ss_tot)
        else:
            r2 = float('nan')

        # 趋势指标
        tda = self.trend_direction_accuracy(y_true, y_pred)
        tid = self.trend_intensity_deviation(y_true, y_pred)
        tipd = self.trend_inflection_point_detection_rate(y_true, y_pred)

        # VAS 增强指标
        result = self.compute_VAS_plus(y_true, y_pred)
        vas = result["VAS"]
        ssim = result["SSIM"]
        dtw_sim = result["DTW_sim"]
        pscore = result["Peak_score"]
        gstat = result["GlobalStat"]
        hits_num = self.prediction_hit_rate(y_true, y_pred)

        return {
            "mse": float(mse),
            "rmse": float(rmse),
            "mae": float(mae),
            "mape": float(mape),
            "smape": float(smape),
            "r2": float(r2),
            "tda": float(tda),
            "tid": float(tid),
            "tipd": float(tipd),
            "trend": float(trend),
            "amplitude": float(amplitude),
            "vas": float(vas),
            "ssim": float(ssim),
            "dtw_sim": float(dtw_sim),
            "pscore": float(pscore),
            "gstat": float(gstat),
            "hits_num": int(hits_num)
        }

    def compute_all_metrics(self) -> Dict[str, Any]:
        """批量计算所有样本和目标的指标（向量化加速）"""
        results = {}

        # 计算趋势和幅值基准
        periods_true = self.total_segment_max_period(self.true)
        periods_pred = self.total_segment_max_period(self.pred)
        trend = self.cal_trend(self.true, self.pred, k=0.03)
        amplitude, _, _ = self.cal_amplitude(self.true, self.pred, periods_true, periods_pred)

        # 重塑为一维数组，便于批量计算
        true_reshaped = self.true.reshape(-1, self.pred_len)
        pred_reshaped = self.pred.reshape(-1, self.pred_len)
        trends_reshaped = trend.reshape(-1)
        amplitudes_reshaped = amplitude.reshape(-1)

        # 批量计算所有样本-目标的指标
        all_metrics = np.array([
            self.calculate_metrics(true_reshaped[i], pred_reshaped[i], trends_reshaped[i], amplitudes_reshaped[i])
            for i in range(true_reshaped.shape[0])
        ])

        # 重构为嵌套字典：{样本号: {目标号: 指标字典}}
        for i in range(self.num_patterns):
            sample_results = {}
            for j in range(self.num_targets):
                idx = i * self.num_targets + j
                sample_results[str(j)] = all_metrics[idx]
            results[str(i)] = sample_results

        return results

    def compute_average_metrics(self) -> Dict[str, float]:
        """计算所有样本和目标的平均指标（忽略 NaN）"""
        all_metrics = self.compute_all_metrics()
        metrics_list = []

        for pattern in all_metrics.values():
            for target in pattern.values():
                metrics_list.append(target)

        if not metrics_list:
            return {}

        avg_metrics = {}
        for metric in metrics_list[0].keys():
            valid_values = [m[metric] for m in metrics_list if m.get(metric) is not None and not np.isnan(m[metric])]
            avg_metrics[metric] = float(np.mean(valid_values)) if valid_values else None

        return avg_metrics

    # ==================== 高级功能 ====================

    def sort_samples_by_metric(self, target_idx: int, sort_metric: str, sort_order: str = "desc", all_metrics=None) -> \
    List[Dict]:
        """
        按指定指标对样本进行排序（用于异常分析、优先排查）

        参数:
            target_idx: 目标变量索引（如 0、1）
            sort_metric: 排序依据的指标名（如 "mae", "vas", "tda", "gstat"）
            sort_order: 排序方式，"asc"升序，"desc"降序
            all_metrics: 可选，传入已计算的全量指标，避免重复计算

        返回:
            列表，每个元素为 {"sample_idx": 样本编号, "metric_value": 指标值}
        """
        if all_metrics is None:
            all_metrics = self.compute_all_metrics()

        sample_metrics = []
        for sample_idx in range(self.num_patterns):
            target_metrics = all_metrics.get(str(sample_idx), {}).get(str(target_idx))
            if not target_metrics:
                continue
            metric_value = target_metrics.get(sort_metric)
            if metric_value is None or np.isnan(metric_value):
                continue
            sample_metrics.append({
                "sample_idx": sample_idx,
                "metric_value": round(metric_value, 6)  # 保留6位小数
            })

        if sort_order == "asc":
            sorted_samples = sorted(sample_metrics, key=lambda x: x["metric_value"])
        else:
            sorted_samples = sorted(sample_metrics, key=lambda x: x["metric_value"], reverse=True)

        return sorted_samples

    def total_directional_accuracy(self, y_true, y_pred):
        """总体方向准确率（整序列）"""
        delta_true = np.diff(y_true, axis=1)
        delta_pred = np.diff(y_pred, axis=1)
        direction_true = np.sign(delta_true)
        direction_pred = np.sign(delta_pred)
        matches = direction_true == direction_pred
        return 100 * np.mean(matches)

    def total_inverted_direction(self, y_true, y_pred):
        """总体反向方向率（整序列）"""
        delta_true = np.diff(y_true, axis=1)
        delta_pred = np.diff(y_pred, axis=1)
        direction_true = np.sign(delta_true)
        direction_pred = np.sign(delta_pred)
        inversions = direction_true != direction_pred
        return 100 * np.mean(inversions)

    def evaluate_all_samples(self, mae_thresh=0.5, tda_thresh=50):
        """批量评估所有样本，返回异常样本列表（MAE过高或TDA过低）"""
        results = []
        for i in range(self.num_patterns):
            for j in range(self.num_targets):
                pred_i = self.pred[i, :, j]
                true_i = self.true[i, :, j]
                mae = mean_absolute_error(true_i, pred_i)
                mse = mean_squared_error(true_i, pred_i)
                r2 = r2_score(true_i, pred_i)
                tda = self.total_directional_accuracy(true_i[np.newaxis, :], pred_i[np.newaxis, :])
                tid = self.total_inverted_direction(true_i[np.newaxis, :], pred_i[np.newaxis, :])

                results.append({
                    "样本号": i,
                    "目标号": j,
                    "MAE": mae,
                    "MSE": mse,
                    "R2": r2,
                    "TDA": tda,
                    "TID": tid
                })

        df = pd.DataFrame(results)
        abnormal_df = df[(df["MAE"] > mae_thresh) | (df["TDA"] < tda_thresh)]
        return abnormal_df

    def save_results(self):
        """保存所有指标到 JSON 文件"""
        all_metrics = self.compute_all_metrics()
        avg_metrics = self.compute_average_metrics()

        results = {
            'all_metrics': all_metrics,
            'avg_metrics': avg_metrics,
            'num_patterns': self.num_patterns,
            'num_targets': self.num_targets,
            'pred_len': self.pred_len
        }

        results_path = os.path.join(self.session_dir, 'results.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, cls=NpEncoder, ensure_ascii=False)
        return results_path

    def cleanup(self):
        """清理临时文件"""
        if os.path.exists(self.session_dir):
            try:
                shutil.rmtree(self.session_dir)
            except Exception as e:
                print(f"清理会话文件时出错: {str(e)}")


class NpEncoder(json.JSONEncoder):
    """JSON 编码器，支持 numpy 类型"""

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, float) and np.isnan(obj):
            return None
        return super().default(obj)
    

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
    
    calculator = EvaluationMetricsCalculator(
        pred_data=pred_data,
        true_data=true_data,
    )
    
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
        vas_result = calculator.compute_VAS_plus(y_true_flat, y_pred_flat)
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
        ssim = calculator.ssim_1d(y_true_flat, y_pred_flat)
        print(f"SSIM: {ssim:.6f}")
    except Exception as e:
        print(f"SSIM计算错误: {e}")
        ssim = None
    
    # DTW Similarity
    try:
        dtw = calculator.dtw_distance(y_true_flat, y_pred_flat)
        dtw_scale = len(y_true_flat) * (np.std(y_true_flat) + 1e-8)
        dtw_sim = float(np.exp(-dtw / (dtw_scale + 1e-12)))
        print(f"DTW原始距离: {dtw:.6f}")
        print(f"DTW Similarity: {dtw_sim:.6f}")
    except Exception as e:
        print(f"DTW计算错误: {e}")
        dtw_sim = None
    
    # Peak Score
    try:
        peak_score = calculator.peak_score(y_true_flat, y_pred_flat)
        print(f"Peak Score: {peak_score:.6f}")
    except Exception as e:
        print(f"Peak Score计算错误: {e}")
        peak_score = None
    
    # Global Stat Score
    try:
        global_stat = calculator.global_stat_score(y_true_flat, y_pred_flat)
        print(f"Global Stat Score: {global_stat:.6f}")
    except Exception as e:
        print(f"Global Stat Score计算错误: {e}")
        global_stat = None

    # 预测命中率
    try:
        hits_num = calculator.prediction_hit_rate(y_true_flat, y_pred_flat)
        print(f"预测命中率: {hits_num:.6f}")
    except Exception as e:
        print(f"Global Stat Score计算错误: {e}")
        global_stat = None

    # # 新的指标（综合形状相似度和形状相似度）
    # try:
    #     combined_scores = calculator.new_combined_score(y_pred_flat, y_true_flat)
    #     Com_shape_similarity = combined_scores["Com_shape_similarity"]
    #     shape_similarity = combined_scores["shape_similarity"]
    #     print(f"Com_shape_similarity: {Com_shape_similarity:.6f}")
    #     print(f"shape_similarity: {shape_similarity:.6f}")
    # except Exception as e:
    #     print(f"新指标计算错误: {e}")
    #     Com_shape_similarity = None
    #     shape_similarity = None
    
    print()
    
    # 3. 使用calculate_metrics方法（包含所有指标）
    print("=== 使用calculate_metrics方法计算所有指标 ===")
    try:
        # 需要先计算trend和amplitude
        periods_true = calculator.total_segment_max_period(true_data)
        periods_pred = calculator.total_segment_max_period(pred_data)
        trend = calculator.cal_trend(true_data, pred_data, k=0.03)
        amplitude, _, _ = calculator.cal_amplitude(true_data, pred_data, periods_true, periods_pred)
        
        all_metrics = calculator.calculate_metrics(y_true_flat, y_pred_flat, 
                                                 trend[sample_idx, target_idx], 
                                                 amplitude[sample_idx, target_idx])  
        for metric, value in all_metrics.items():
            print(f"{metric}: {value:.6f}")
            
    except Exception as e:
        print(f"calculate_metrics计算错误: {e}")
        import traceback
        traceback.print_exc()
    
    print()
    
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