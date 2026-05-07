from typing import Tuple

import pandas as pd
import os
from collections import defaultdict
import logging
import json
from datetime import datetime
import numpy as np
import traceback
import chardet
from typing import Tuple
from sklearn.impute import KNNImputer

def linear_interpolation(gap_context: pd.DataFrame,
                         gap_range: Tuple,
                         time_index: pd.DatetimeIndex,
                         column: str) -> pd.Series:
    """
    线性插补示例

    Args:
        gap_context: 空缺段附近的上下文数据
        gap_range: 空缺时间段 (start, end)
        time_index: 需要插补的时间点
        column: 当前正在插补的列名

    Returns:
        插补值的Series
    """
    # 假设时间列是gap_context的第一列
    time_column = gap_context.columns[0]

    # 提取空缺前后的数据点
    before_data = gap_context[gap_context[time_column] < gap_range[0]]
    after_data = gap_context[gap_context[time_column] > gap_range[1]]

    if len(before_data) == 0 or len(after_data) == 0:
        # 如果前后数据不足，使用固定值填充
        return pd.Series([gap_context[column].mean()] * len(time_index))

    # 获取前后的时间点和数值
    t1 = before_data[time_column].iloc[-1]
    v1 = before_data[column].iloc[-1]
    t2 = after_data[time_column].iloc[0]
    v2 = after_data[column].iloc[0]

    # 计算线性插补值
    time_diff = (t2 - t1).total_seconds()
    value_diff = v2 - v1

    interpolated_values = []
    for t in time_index:
        ratio = (t - t1).total_seconds() / time_diff
        interpolated_value = v1 + value_diff * ratio
        interpolated_values.append(interpolated_value)

    return pd.Series(interpolated_values)


def mean_fill(gap_context: pd.DataFrame,
              gap_range: Tuple,
              time_index: pd.DatetimeIndex,
              column: str) -> pd.Series:
    """
    均值填充方法

    Args:
        gap_context: 空缺段附近的上下文数据
        gap_range: 空缺时间段 (start, end)
        time_index: 需要插补的时间点
        column: 当前正在插补的列名

    Returns:
        插补值的Series
    """
    # 计算上下文数据的均值
    mean_value = gap_context[column].mean()

    # 用均值填充所有空缺时间点
    interpolated_values = [mean_value] * len(time_index)

    return pd.Series(interpolated_values)


def forward_fill(gap_context: pd.DataFrame,
                 gap_range: Tuple,
                 time_index: pd.DatetimeIndex,
                 column: str) -> pd.Series:
    """
    前向填充方法

    Args:
        gap_context: 空缺段附近的上下文数据
        gap_range: 空缺时间段 (start, end)
        time_index: 需要插补的时间点
        column: 当前正在插补的列名

    Returns:
        插补值的Series
    """
    time_column = gap_context.columns[0]

    # 获取空缺前的最后一个有效值
    before_data = gap_context[gap_context[time_column] < gap_range[0]]

    if len(before_data) == 0:
        # 如果前面没有数据，使用均值
        fill_value = gap_context[column].mean()
    else:
        fill_value = before_data[column].iloc[-1]

    # 用前一个有效值填充所有空缺时间点
    interpolated_values = [fill_value] * len(time_index)

    return pd.Series(interpolated_values)


def backward_fill(gap_context: pd.DataFrame,
                  gap_range: Tuple,
                  time_index: pd.DatetimeIndex,
                  column: str) -> pd.Series:
    """
    后向填充方法

    Args:
        gap_context: 空缺段附近的上下文数据
        gap_range: 空缺时间段 (start, end)
        time_index: 需要插补的时间点
        column: 当前正在插补的列名

    Returns:
        插补值的Series
    """
    time_column = gap_context.columns[0]

    # 获取空缺后的第一个有效值
    after_data = gap_context[gap_context[time_column] > gap_range[1]]

    if len(after_data) == 0:
        # 如果后面没有数据，使用均值
        fill_value = gap_context[column].mean()
    else:
        fill_value = after_data[column].iloc[0]

    # 用后一个有效值填充所有空缺时间点
    interpolated_values = [fill_value] * len(time_index)

    return pd.Series(interpolated_values)


def knn_impute(gap_context: pd.DataFrame,
               gap_range: Tuple,
               time_index: pd.DatetimeIndex,
               column: str) -> pd.Series:
    """
    KNN插补方法

    Args:
        gap_context: 空缺段附近的上下文数据
        gap_range: 空缺时间段 (start, end)
        time_index: 需要插补的时间点
        column: 当前正在插补的列名

    Returns:
        插补值的Series
    """
    time_column = gap_context.columns[0]

    # 创建包含时间特征的DataFrame用于KNN
    gap_context_copy = gap_context.copy()

    # 将时间转换为数值特征（时间戳）
    gap_context_copy['timestamp'] = gap_context_copy[time_column].astype('int64')

    # 准备训练数据（不含缺失值的数据点）
    train_data = gap_context_copy.dropna(subset=[column])

    if len(train_data) < 5:  # 如果数据点太少，使用线性插值
        return linear_interpolation(gap_context, gap_range, time_index, column)

    # 准备需要预测的时间点
    predict_times = pd.DataFrame({
        time_column: time_index,
        'timestamp': time_index.astype('int64')
    })

    # 使用KNNImputer
    knn_imputer = KNNImputer(n_neighbors=min(5, len(train_data)))

    # 准备特征矩阵（时间戳和目标列）
    features = ['timestamp']
    X_train = train_data[features]
    y_train = train_data[column]

    # 合并特征和目标值进行训练
    train_matrix = np.column_stack([X_train, y_train])

    # 准备预测矩阵（目标列用NaN填充）
    predict_matrix = np.column_stack([
        predict_times['timestamp'].values,
        np.full(len(predict_times), np.nan)
    ])

    # 合并训练和预测数据
    combined_matrix = np.vstack([train_matrix, predict_matrix])

    # 使用KNN进行插补
    imputed_matrix = knn_imputer.fit_transform(combined_matrix)

    # 提取预测结果（最后len(time_index)个点）
    interpolated_values = imputed_matrix[-len(time_index):, 1]

    return pd.Series(interpolated_values)


def spline_interpolation(gap_context: pd.DataFrame,
                         gap_range: Tuple,
                         time_index: pd.DatetimeIndex,
                         column: str) -> pd.Series:
    """
    样条插值方法

    Args:
        gap_context: 空缺段附近的上下文数据
        gap_range: 空缺时间段 (start, end)
        time_index: 需要插补的时间点
        column: 当前正在插补的列名

    Returns:
        插补值的Series
    """
    # 创建一个临时的Series用于插值
    time_column = gap_context.columns[0]
    temp_series = gap_context.set_index(time_column)[column]

    try:
        # 使用样条插值
        interpolated_series = temp_series.interpolate(method='spline', order=3)

        # 提取空缺时间段的值
        interpolated_values = []
        for t in time_index:
            if t in interpolated_series.index:
                interpolated_values.append(interpolated_series.loc[t])
            else:
                # 如果时间点不在索引中，使用线性插值
                interpolated_values.append(np.nan)

        # 如果有缺失值，用线性插值填充
        if any(pd.isna(interpolated_values)):
            linear_result = linear_interpolation(gap_context, gap_range, time_index, column)
            return linear_result

        return pd.Series(interpolated_values)

    except:
        # 如果样条插值失败，回退到线性插值
        return linear_interpolation(gap_context, gap_range, time_index, column)