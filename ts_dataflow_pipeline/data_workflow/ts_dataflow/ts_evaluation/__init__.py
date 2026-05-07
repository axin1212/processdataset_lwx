from .calculator import EvaluationMetricsCalculator
from .metrics import (
    # 传统误差指标
    calculate_mse,
    calculate_rmse,
    calculate_mae,
    calculate_mape,
    calculate_smape,
    calculate_r2,
    # 趋势指标
    calculate_tda,
    calculate_tid,
    calculate_tipd,
    # 高级指标
    calculate_vas,
    calculate_ssim,
    calculate_dtw_similarity,
    calculate_peak_score,
    calculate_global_stat_score,
    calculate_trend_matching,
    calculate_amplitude_matching,
    # 补充指标
    prediction_hit_rate
)
__version__ = "0.1.0"
__all__ = [
    # 主要类
    'EvaluationMetricsCalculator',

    # 核心指标函数
    'calculate_mse',
    'calculate_rmse',
    'calculate_mae',
    'calculate_mape',
    'calculate_smape',
    'calculate_r2',
    'calculate_tda',
    'calculate_tid',
    'calculate_tipd',
    'calculate_vas',
    'calculate_ssim',
    'calculate_dtw_similarity',
    'calculate_peak_score',
    'calculate_global_stat_score',
    'calculate_trend_matching',
    'calculate_amplitude_matching',
    'prediction_hit_rate'
]