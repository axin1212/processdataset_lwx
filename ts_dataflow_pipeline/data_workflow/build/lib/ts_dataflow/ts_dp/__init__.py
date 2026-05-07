"""时间序列数据处理(ts_dp)模块

此模块提供时间序列数据的缺失值填充、数据处理和可视化功能。
包含多种填充方法和数据处理工具，用于时间序列数据的预处理和清洗。

主要功能：
- 时间序列缺失值填充
- 数据填充方法应用与比较
- 填充效果可视化
- 数据质量评估
"""

from .Fill import TimeSeriesGapFiller
from .FillVis import DataImputationVisualizer
from .method import (
    linear_interpolation,
    mean_fill,
    backward_fill,
    forward_fill,
    knn_impute,
    spline_interpolation
)

__version__ = "0.2.0"
__author__ = "Data Workflow Team"
__description__ = "Time Series Data Processing Module"

__all__ = [
    "TimeSeriesGapFiller",
    "DataImputationVisualizer",
    "linear_interpolation",
    "mean_fill",
    "backward_fill",
    "forward_fill",
    "knn_impute",
    "spline_interpolation"
]