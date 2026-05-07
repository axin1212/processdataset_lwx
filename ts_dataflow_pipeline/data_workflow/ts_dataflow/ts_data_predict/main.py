import json
import pandas as pd
import numpy as np
import os
import gc
from pathlib import Path
from datetime import timedelta
from predictability_chronos_mean_seg import PredictabilityAnalyzer_v1
import pyarrow.parquet as pq
from result_visual import process_data_with_time_ranges
import matplotlib.pyplot as plt
import matplotlib
import re
import shutil
from batch_eval import get_timeseries,calculate_quality_metrics,detect_periodicity,analyze_with_usability
#from down_sample import downsample_dataframe
#from time_series_smooth import smooth_high_freq_noise

matplotlib.font_manager.fontManager.addfont(r'/home/xiatianhao/SimHei.ttf')
# 设置 Matplotlib 使用 SimHei 字体
matplotlib.rc('font', family='SimHei')
plt.rcParams['font.sans-serif'] = ['SimHei']  # 正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False

def extract_after_conclusion(text):
    """提取‘结论’后面的6个字（跳过可能的分隔符）"""
    pos = text.find('结论')
    if pos == -1:
        return ""
    start = pos + len('结论')
    while start < len(text) and text[start] in ' :：\t\n\r':
        start += 1
    end = start + 7
    if end > len(text):
        end = len(text)
    return text[start:end]

def extract_specified_timeframes(parquet_folder, target_columns, time_windows, time_column='timestamp'):
    """
    从parquet文件中提取指定的时间窗口数据

    参数:
    - parquet_folder: parquet文件夹路径
    - target_columns: 需要提取的列列表
    - time_windows: 指定的时间窗口列表，每个元素为(start_time, end_time)的元组
                    start_time和end_time可以是字符串或datetime对象
    - time_column: 时间列名称
    """
    # 确保时间列在目标列中
    if time_column not in target_columns:
        target_columns = [time_column] + target_columns

    # 步骤1：读取并合并数据
    print("步骤1：读取并合并数据...")
    merged_df = read_and_merge_parquet(parquet_folder, target_columns, time_column)

    if merged_df.empty:
        print("合并后的DataFrame为空")
        return []

    # 按时间排序
    merged_df = merged_df.sort_values(by=time_column).reset_index(drop=True)
    print(f"合并后数据形状: {merged_df.shape}")
    print(f"时间范围: {merged_df[time_column].min()} 到 {merged_df[time_column].max()}")

    # 步骤2：提取指定的时间窗口
    print(f"\n步骤2：提取指定的时间窗口...")
    result_windows = []

    for i, (start_str, end_str) in enumerate(time_windows):
        print(f"\n处理第 {i + 1} 个时间窗口: {start_str} 到 {end_str}")

        # 转换为Timestamp对象
        start_time = pd.to_datetime(start_str)
        end_time = pd.to_datetime(end_str)

        # 提取时间窗口内的数据
        mask = (merged_df[time_column] >= start_time) & (merged_df[time_column] <= end_time)
        window_df = merged_df.loc[mask].copy()

        if window_df.empty:
            print(f"  警告: 在数据中未找到指定时间窗口的数据")
            continue

        # 检查数据完整性
        complete_rows = window_df.notnull().all(axis=1).sum()
        total_rows = len(window_df)
        completeness = complete_rows / total_rows * 100

        window_df.to_parquet(f"/home/xiatianhao/test/test_data_{i+1}.parquet", engine='pyarrow')

        print(f"  提取数据行数: {total_rows}")
        print(f"  数据完整性: {complete_rows}/{total_rows} ({completeness:.1f}%)")

        if completeness < 95:
            print(f"  警告: 数据完整性较低，可能影响分析结果")

        # 重置索引并添加到结果列表
        result_windows.append(window_df.reset_index(drop=True))

    print(f"\n成功提取了 {len(result_windows)} 个指定时间窗口")

    # 清理内存
    del merged_df

    return result_windows


def extract_multiple_timeframes(parquet_folder, target_columns, time_column='timestamp',
                                timeframe_days=14, num_windows=5, min_nonnull_ratio=0.95,
                                specified_windows=None):
    """
    从parquet文件中提取数据，支持随机选取或指定时间窗口

    参数:
    - parquet_folder: parquet文件夹路径
    - target_columns: 需要提取的列列表
    - time_column: 时间列名称
    - timeframe_days: 随机选取时的时间长度（天）
    - num_windows: 随机选取时需要选取的窗口数量
    - min_nonnull_ratio: 最小非空值比例阈值
    - specified_windows: 指定的时间窗口列表，如果提供则使用指定窗口，否则随机选取
                         格式: [(start1, end1), (start2, end2), ...]
                         start和end可以是字符串或datetime对象
    """
    # 如果提供了指定时间窗口，使用指定窗口模式
    if specified_windows is not None:
        print("使用指定时间窗口模式")
        return extract_specified_timeframes(
            parquet_folder, target_columns, specified_windows, time_column
        )

    # 否则使用随机选取模式
    print("使用随机时间窗口模式")
    # 确保时间列在目标列中
    if time_column not in target_columns:
        target_columns = [time_column] + target_columns

    # 步骤1：读取并合并数据
    print("步骤1：读取并合并数据...")
    merged_df = read_and_merge_parquet(parquet_folder, target_columns, time_column)

    if merged_df.empty:
        print("合并后的DataFrame为空")
        return []

    # 按时间排序
    merged_df = merged_df.sort_values(by=time_column).reset_index(drop=True)
    print(f"合并后数据形状: {merged_df.shape}")
    print(f"时间范围: {merged_df[time_column].min()} 到 {merged_df[time_column].max()}")

    # 步骤2：找到所有列都非空的时间段
    print("\n步骤2：寻找完全非空的时间段...")
    nonnull_periods = find_complete_nonnull_periods(merged_df, time_column)

    if not nonnull_periods:
        print("未找到所有列都完全非空的时间段")
        print("尝试寻找高数据完整性的时间段...")
        nonnull_periods = find_high_quality_periods(merged_df, time_column, min_nonnull_ratio)

    if not nonnull_periods:
        print("未找到满足条件的时间段")
        return []

    # 步骤3：筛选长度大于指定天数的时间段
    print(f"\n步骤3：筛选长度大于{timeframe_days}天的时间段...")
    valid_periods = []

    # 直接计算并筛选
    for start_idx, end_idx in nonnull_periods:
        start_time = merged_df.iloc[start_idx][time_column]
        end_time = merged_df.iloc[end_idx][time_column]
        period_duration = (end_time - start_time).days

        if period_duration >= timeframe_days:
            valid_periods.append((start_idx, end_idx))

    if not valid_periods:
        print(f"没有找到长度大于{timeframe_days}天的完全非空时间段")
        return []

    # 步骤4：从所有有效时间段中随机选取多个不重复的窗口
    print(f"\n步骤4：从{len(valid_periods)}个有效时间段中随机选取{num_windows}个不重复的窗口...")

    result_windows = []

    # 尝试多次以获取足够数量的窗口
    max_attempts = num_windows * 10
    attempts = 0

    while len(result_windows) < num_windows and attempts < max_attempts:
        attempts += 1

        # 随机选择一个时间段
        selected_period = valid_periods[np.random.choice(len(valid_periods))]
        start_idx, end_idx = selected_period

        # 从该时间段中随机选择一个窗口
        window_df = extract_random_timeframe_from_period(merged_df, start_idx, end_idx,
                                                         timeframe_days, time_column)

        if window_df is not None and not window_df.empty:
            # 检查窗口是否与已选窗口重叠
            overlap = False
            for existing_window in result_windows:
                if check_windows_overlap(existing_window, window_df, time_column):
                    overlap = True
                    break

            if not overlap:
                result_windows.append(window_df)
                print(f"成功选择第 {len(result_windows)} 个窗口")

    print(f"\n成功选择了 {len(result_windows)} 个不重复的{timeframe_days}天窗口")

    # 清理内存
    del merged_df

    return result_windows


def extract_random_timeframe_from_period(df, start_idx, end_idx, timeframe_days, time_column):
    """从给定时间段中随机选取一个指定长度的连续时间窗口"""
    # 获取时间段的开始和结束时间
    start_time = df.iloc[start_idx][time_column]
    end_time = df.iloc[end_idx][time_column]

    # 计算时间段的持续时间
    total_duration = (end_time - start_time).days

    # 如果整个时间段都不足指定天数，直接返回整个时间段
    if total_duration < timeframe_days:
        print(f"时间段不足{timeframe_days}天，跳过")
        return None

    # 计算可选的起始时间范围
    # 最晚起始时间 = 结束时间 - 指定天数
    latest_start_time = end_time - timedelta(days=timeframe_days)

    # 找到最晚起始时间对应的索引
    latest_start_idx = find_time_index(df, time_column, latest_start_time, start_idx, end_idx)

    if latest_start_idx is None or latest_start_idx < start_idx:
        # 如果没有找到合适的索引，使用起始点
        latest_start_idx = start_idx

    # 在[start_idx, latest_start_idx]范围内随机选择一个起始点
    if latest_start_idx == start_idx:
        selected_start_idx = start_idx
    else:
        selected_start_idx = np.random.randint(start_idx, latest_start_idx + 1)

    # 计算结束时间
    selected_start_time = df.iloc[selected_start_idx][time_column]
    target_end_time = selected_start_time + timedelta(days=timeframe_days)

    # 找到结束时间对应的索引
    selected_end_idx = find_time_index(df, time_column, target_end_time, selected_start_idx, end_idx)

    if selected_end_idx is None:
        # 如果没有精确匹配，找到最接近但不大于目标时间的索引
        selected_end_idx = end_idx

    # 提取结果
    result_df = df.iloc[selected_start_idx:selected_end_idx + 1].copy()

    return result_df.reset_index(drop=True)


def check_windows_overlap(window1_df, window2_df, time_column):
    """检查两个时间窗口是否有重叠"""
    if window1_df.empty or window2_df.empty:
        return False

    # 获取两个窗口的时间范围
    window1_start = window1_df.iloc[0][time_column]
    window1_end = window1_df.iloc[-1][time_column]

    window2_start = window2_df.iloc[0][time_column]
    window2_end = window2_df.iloc[-1][time_column]

    # 检查是否有重叠：一个窗口的结束时间大于另一个窗口的开始时间，且开始时间小于另一个窗口的结束时间
    overlap = (window1_start <= window2_end) and (window2_start <= window1_end)

    return overlap


def print_windows_info(windows_list, time_column='timestamp'):
    """打印所有窗口的信息"""
    print(f"\n{'=' * 60}")
    print(f"共获取 {len(windows_list)} 个时间窗口:")
    print('=' * 60)

    for i, window_df in enumerate(windows_list):
        if not window_df.empty:
            start_time = window_df.iloc[0][time_column]
            end_time = window_df.iloc[-1][time_column]
            duration = (end_time - start_time).days
            rows = len(window_df)

            print(f"窗口 {i + 1}:")
            print(f"  时间范围: {start_time} 到 {end_time}")
            print(f"  持续时间: {duration} 天")
            print(f"  数据行数: {rows} 行")

            # 检查数据完整性
            complete_rows = window_df.notnull().all(axis=1).sum()
            completeness = complete_rows / rows * 100
            print(f"  数据完整性: {complete_rows}/{rows} ({completeness:.1f}%)")



def extract_and_select_timeframe(parquet_folder, target_columns, time_column='timestamp',
                                 timeframe_days=14, min_nonnull_ratio=0.95):
    """
    从parquet文件中提取数据，找到所有列都非空的时间段，随机选取2周数据

    参数:
    - parquet_folder: parquet文件夹路径
    - target_columns: 需要提取的列列表
    - time_column: 时间列名称
    - timeframe_days: 要选取的时间长度（天）
    - min_nonnull_ratio: 最小非空值比例阈值
    """
    # 确保时间列在目标列中
    if time_column not in target_columns:
        target_columns = [time_column] + target_columns

    # 步骤1：读取并合并数据
    print("步骤1：读取并合并数据...")
    merged_df = read_and_merge_parquet(parquet_folder, target_columns, time_column)

    if merged_df.empty:
        print("合并后的DataFrame为空")
        return pd.DataFrame()

    # 按时间排序
    merged_df = merged_df.sort_values(by=time_column).reset_index(drop=True)
    print(f"合并后数据形状: {merged_df.shape}")
    print(f"时间范围: {merged_df[time_column].min()} 到 {merged_df[time_column].max()}")

    # 步骤2：找到所有列都非空的时间段
    print("\n步骤2：寻找完全非空的时间段...")
    nonnull_periods = find_complete_nonnull_periods(merged_df, time_column)

    if not nonnull_periods:
        print("未找到所有列都完全非空的时间段")
        print("尝试寻找高数据完整性的时间段...")
        nonnull_periods = find_high_quality_periods(merged_df, time_column, min_nonnull_ratio)

    if not nonnull_periods:
        print("未找到满足条件的时间段")
        # 直接返回部分干净数据，避免内存占用
        result = merged_df.dropna().head(min(1000, len(merged_df)))
        del merged_df  # 删除原始数据释放内存
        return result

    # 步骤3：筛选长度大于2周的时间段
    print(f"\n步骤3：筛选长度大于{timeframe_days}天的时间段...")
    valid_periods = []

    # 直接计算并筛选，不存储中间结果
    for start_idx, end_idx in nonnull_periods:
        start_time = merged_df.iloc[start_idx][time_column]
        end_time = merged_df.iloc[end_idx][time_column]
        period_duration = (end_time - start_time).days

        if period_duration >= timeframe_days:
            valid_periods.append((start_idx, end_idx))

    if not valid_periods:
        print(f"没有找到长度大于{timeframe_days}天的完全非空时间段")
        # 使用最长的时间段
        longest_period = max(nonnull_periods,
                             key=lambda x: (merged_df.iloc[x[1]][time_column] -
                                            merged_df.iloc[x[0]][time_column]).days)
        start_idx, end_idx = longest_period
        print(f"使用最长的时间段: {(merged_df.iloc[start_idx][time_column], merged_df.iloc[end_idx][time_column])}")

        # 直接从最长的时间段中截取2周，释放原始数据
        result = extract_timeframe_from_period(merged_df, start_idx, end_idx,
                                               timeframe_days, time_column)
        del merged_df  # 立即删除原始数据释放内存
        del nonnull_periods  # 删除中间变量
        return result

    # 步骤4：随机选择一个时间段并从中选取2周
    print(f"\n步骤4：从{len(valid_periods)}个有效时间段中随机选择...")
    selected_period = valid_periods[np.random.choice(len(valid_periods))]
    start_idx, end_idx = selected_period

    start_time = merged_df.iloc[start_idx][time_column]
    end_time = merged_df.iloc[end_idx][time_column]
    period_duration = (end_time - start_time).days

    print(f"选择的时间段:")
    print(f"  开始时间: {start_time}")
    print(f"  结束时间: {end_time}")
    print(f"  持续时间: {period_duration} 天")

    # 步骤5：从选中的时间段中随机选取2周
    result = extract_random_timeframe(merged_df, start_idx, end_idx,
                                      timeframe_days, time_column)

    # 清理内存
    del merged_df
    del nonnull_periods
    del valid_periods

    return result


def read_and_merge_parquet(parquet_folder, target_columns, time_column):
    """读取并合并parquet文件，优化内存使用"""
    # 获取所有parquet文件
    parquet_files = []
    for root, dirs, files in os.walk(parquet_folder):
        for file in files:
            if file.endswith('.parquet') and 'processed' not in file:
                parquet_files.append(os.path.join(root, file))

    if not parquet_files:
        return pd.DataFrame()

    # 使用单个DataFrame逐步合并
    result_df = None
    processed_columns = set([time_column])

    for file_path in parquet_files:
        try:
            # 只读取列信息，不加载数据
            table = pq.read_table(str(file_path))
            file_columns = table.column_names

            # 找出需要且未处理的列
            columns_to_read = []
            for col in target_columns:
                if col in file_columns and col not in processed_columns:
                    columns_to_read.append(col)
                    processed_columns.add(col)

            # 确保时间列被包含
            if time_column in file_columns and time_column not in columns_to_read:
                columns_to_read.append(time_column)

            if columns_to_read:
                # 读取数据
                df_partial = pd.read_parquet(file_path, columns=columns_to_read)

                if result_df is None:
                    result_df = df_partial
                else:
                    # 合并后立即删除中间变量
                    temp_result = pd.merge(
                        result_df,
                        df_partial,
                        on=time_column,
                        how='outer'
                    )
                    result_df = temp_result
                    del temp_result

                # 删除读取的临时数据
                del df_partial

        except Exception as e:
            print(f"读取 {Path(file_path).name} 时出错: {e}")
            continue

    return result_df if result_df is not None else pd.DataFrame()


def find_complete_nonnull_periods(df, time_column):
    """找到所有列都非空的连续时间段，优化内存使用"""
    # 只保留需要的列
    data_columns = [col for col in df.columns if col != time_column]

    # 使用向量化操作一次性计算所有行的非空状态
    nonnull_mask = df[data_columns].notnull().all(axis=1).values

    # 找到连续非空段的开始和结束索引
    periods = []
    start_idx = None

    for i in range(len(nonnull_mask)):
        if nonnull_mask[i]:
            if start_idx is None:
                start_idx = i
        else:
            if start_idx is not None:
                periods.append((start_idx, i - 1))
                start_idx = None

    # 处理最后一个段
    if start_idx is not None:
        periods.append((start_idx, len(nonnull_mask) - 1))

    print(f"找到 {len(periods)} 个完全非空的时间段")

    # 显示前几个时间段的信息
    for i, (start_idx, end_idx) in enumerate(periods[:3]):
        start_time = df.iloc[start_idx][time_column]
        end_time = df.iloc[end_idx][time_column]
        duration = (end_time - start_time).days
        print(f"  时间段 {i + 1}: {start_time} 到 {end_time} ({duration} 天)")

    if len(periods) > 3:
        print(f"  ... 还有 {len(periods) - 3} 个时间段")

    return periods


def find_high_quality_periods(df, time_column, min_ratio=0.95):
    """找到数据质量高的时间段，优化内存使用"""
    data_columns = [col for col in df.columns if col != time_column]

    # 向量化计算非空值比例
    nonnull_counts = df[data_columns].notnull().sum(axis=1).values
    total_columns = len(data_columns)
    high_quality_mask = nonnull_counts >= (total_columns * min_ratio)

    # 找到连续高质量数据段
    periods = []
    start_idx = None

    for i in range(len(high_quality_mask)):
        if high_quality_mask[i]:
            if start_idx is None:
                start_idx = i
        else:
            if start_idx is not None:
                periods.append((start_idx, i - 1))
                start_idx = None

    if start_idx is not None:
        periods.append((start_idx, len(high_quality_mask) - 1))

    print(f"找到 {len(periods)} 个数据质量高（非空值比例 > {min_ratio:.0%}）的时间段")

    return periods


def extract_random_timeframe(df, start_idx, end_idx, timeframe_days, time_column):
    """从给定时间段中随机选取指定长度的连续时间窗口（简化版）"""
    # 获取时间段的开始和结束时间
    start_time = df.iloc[start_idx][time_column]
    end_time = df.iloc[end_idx][time_column]

    # 计算时间段的持续时间
    total_duration = (end_time - start_time).days

    # 如果整个时间段都不足2周，直接返回整个时间段
    if total_duration < timeframe_days:
        print(f"时间段不足{timeframe_days}天，返回整个时间段")
        result_df = df.iloc[start_idx:end_idx + 1].copy()
        return result_df.reset_index(drop=True)

    # 计算可选的起始时间范围
    # 最晚起始时间 = 结束时间 - 2周
    latest_start_time = end_time - timedelta(days=timeframe_days)

    # 找到最晚起始时间对应的索引
    latest_start_idx = find_time_index(df, time_column, latest_start_time, start_idx, end_idx)

    if latest_start_idx is None or latest_start_idx < start_idx:
        # 如果没有找到合适的索引，使用起始点
        latest_start_idx = start_idx

    # 在[start_idx, latest_start_idx]范围内随机选择一个起始点
    if latest_start_idx == start_idx:
        selected_start_idx = start_idx
    else:
        selected_start_idx = np.random.randint(start_idx, latest_start_idx + 1)

    # 计算结束时间
    selected_start_time = df.iloc[selected_start_idx][time_column]
    target_end_time = selected_start_time + timedelta(days=timeframe_days)

    # 找到结束时间对应的索引
    selected_end_idx = find_time_index(df, time_column, target_end_time, selected_start_idx, end_idx)

    if selected_end_idx is None:
        # 如果没有精确匹配，找到最接近但不大于目标时间的索引
        selected_end_idx = end_idx

    # 提取结果
    result_df = df.iloc[selected_start_idx:selected_end_idx + 1].copy()

    print(f"\n最终选择的{timeframe_days}天窗口:")
    print(f"  开始时间: {result_df.iloc[0][time_column]}")
    print(f"  结束时间: {result_df.iloc[-1][time_column]}")
    actual_duration = (result_df.iloc[-1][time_column] - result_df.iloc[0][time_column]).days
    print(f"  实际天数: {actual_duration} 天")
    print(f"  数据行数: {len(result_df)}")

    # 检查数据完整性
    complete_rows = result_df.notnull().all(axis=1).sum()
    print(f"  数据完整性: {complete_rows}/{len(result_df)} 行完全非空")

    return result_df.reset_index(drop=True)


def find_time_index(df, time_column, target_time, start_idx, end_idx):
    """二分查找找到最接近目标时间的索引"""
    left, right = start_idx, end_idx
    result_idx = -1

    while left <= right:
        mid = (left + right) // 2
        mid_time = df.iloc[mid][time_column]

        if mid_time <= target_time:
            result_idx = mid
            left = mid + 1
        else:
            right = mid - 1

    return result_idx if result_idx >= start_idx else None


def extract_first_n_days(df, start_idx, end_idx, n_days, time_column):
    """提取前n天的数据"""
    start_time = df.iloc[start_idx][time_column]
    target_time = start_time + timedelta(days=n_days)

    # 找到目标时间对应的索引
    target_idx = find_time_index(df, time_column, target_time, start_idx, end_idx)

    if target_idx is None:
        # 如果找不到，返回尽可能多的数据
        target_idx = min(start_idx + 100, end_idx)

    result_df = df.iloc[start_idx:target_idx + 1].copy()
    return result_df.reset_index(drop=True)


def extract_timeframe_from_period(df, start_idx, end_idx, timeframe_days, time_column):
    """从时间段中截取指定长度的数据"""
    # 如果时间段太短，直接返回
    if end_idx - start_idx < 10:
        result_df = df.iloc[start_idx:end_idx + 1].copy()
        return result_df.reset_index(drop=True)

    # 随机选择起始点
    max_start_idx = min(end_idx - 1, start_idx + (end_idx - start_idx) // 2)

    if max_start_idx <= start_idx:
        return extract_first_n_days(df, start_idx, end_idx, timeframe_days, time_column)

    random_start_idx = np.random.randint(start_idx, max_start_idx)
    start_time = df.iloc[random_start_idx][time_column]
    target_time = start_time + timedelta(days=timeframe_days)

    # 找到结束索引
    end_window_idx = find_time_index(df, time_column, target_time, random_start_idx, end_idx)

    if end_window_idx is None:
        end_window_idx = min(random_start_idx + 100, end_idx)

    result_df = df.iloc[random_start_idx:end_window_idx + 1].copy()
    return result_df.reset_index(drop=True)


def is_dataframe_valid(df):
    """
    检查DataFrame是否有效（不包含inf/NaN/过大值）
    返回: True (有效) 或 False (无效)
    """
    try:

        # 2. 检查inf值
        if df.isin([np.inf, -np.inf]).any().any():
            return False

        complete_rows = df.notnull().all(axis=1).sum()
        if complete_rows == 0:
            return False
        # 3. 检查数值型列的范围
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            # 获取float64的最大/最小值
            float_max = np.finfo(np.float64).max
            float_min = np.finfo(np.float64).min

            # 检查是否有值接近或超过float64边界
            col_max = df[col].max()
            col_min = df[col].min()

            # 使用90%的安全边界检查
            if col_max > float_max * 0.9 or col_min < float_min * 0.9:
                return False

        # 所有检查都通过
        return True

    except Exception as e:
        # 如果检查过程中出错，认为数据无效
        print(f"检查过程中出错: {e}")
        return False

def extract_variable_from_string(text):
    """
    从字符串中提取变量名，格式如："原因: y 与 17PIC1013.PV 存在强线性关系 (Corr=1.000000)。"
    返回变量名
    """
    # 匹配 "与 " 和 " 存在" 之间的变量名
    pattern = r"与\s+([A-Za-z0-9_\.]+)\s+存在"
    match = re.search(pattern, text)

    if match:
        return match.group(1)
    else:
        # 备用方案：匹配括号前的最后一个单词
        pattern2 = r"([A-Za-z0-9_\.]+)\s*\(Corr="
        match2 = re.search(pattern2, text)
        return match2.group(1) if match2 else None


def remove_columns(df, columns_to_remove):
    """
    移除DataFrame中指定的列

    参数:
    df (pd.DataFrame): 原始DataFrame
    columns_to_remove (list): 需要移除的列名列表

    返回:
    pd.DataFrame: 移除指定列后的新DataFrame
    """
    # 只移除实际存在的列，避免KeyError
    existing_columns = [col for col in columns_to_remove if col in df.columns]

    # 创建新DataFrame，移除指定列
    new_df = df.drop(columns=existing_columns, errors='ignore')

    # 打印移除的信息
    removed_columns = [col for col in columns_to_remove if col in df.columns]
    not_found_columns = [col for col in columns_to_remove if col not in df.columns]

    if removed_columns:
        print(f"已移除列: {removed_columns}")
    if not_found_columns:
        print(f"未找到的列（未移除）: {not_found_columns}")

    return new_df

# 使用示例
def main():
    # 定义要提取的列
    parquet_folder = '/5T-1-FTP/Industrial_Net/Process_Data/Process_Data_base_DCS/安徽华尔泰/'
    json_path = "/home/xiatianhao/all_mv_1115.json"
    json_data = json.load(open(json_path))
    batch_info =json_data

    # ==================== 新增：指定时间窗口选项 ====================
    # 方式1: 使用随机时间窗口（默认）
    use_random_windows = False # 设置为False使用指定时间窗口

    # 方式2: 使用指定时间窗口
    # 每个时间窗口是(start_time, end_time)的元组
    # 可以是字符串格式或datetime对象
    specified_windows = [
        # 示例1: 字符串格式
        ('2024-12-12 17:46:31', '2024-12-19 17:46:31'),
        # 示例2: 精确到分钟
        ('2025-05-01 23:27:49', '2025-05-08 23:27:49'),
        # 示例3: 日期格式
        ('2024-12-29 10:18:21', '2025-01-05 10:18:21'),
        # 可以添加更多时间窗口...
        ('2025-04-01 10:56:37', '2025-04-08 10:56:37'),
        ('2025-01-18 19:21:22', '2025-01-25 19:21:22'),
    ]
    # ===========================================================
    #batch_list=['batch_0326', 'batch_0434', 'batch_0364', 'batch_0287', 'batch_0416', 'batch_0059', 'batch_0387', 'batch_0015', 'batch_0300', 'batch_0324', 'batch_0039', 'batch_0274', 'batch_0429', 'batch_0342', 'batch_0096', 'batch_0012', 'batch_0285', 'batch_0421', 'batch_0430', 'batch_0318', 'batch_0410', 'batch_0305', 'batch_0333', 'batch_0054', 'batch_0092', 'batch_0343', 'batch_0390', 'batch_0349', 'batch_0095', 'batch_0304', 'batch_0023', 'batch_0301', 'batch_0278', 'batch_0005', 'batch_0013', 'batch_0018', 'batch_0319', 'batch_0417', 'batch_0130', 'batch_0051', 'batch_0389', 'batch_0281', 'batch_0308', 'batch_0001', 'batch_0331', 'batch_0367', 'batch_0321', 'batch_0050', 'batch_0334', 'batch_0009', 'batch_0317', 'batch_0306', 'batch_0280', 'batch_0299', 'batch_0137', 'batch_0006', 'batch_0038', 'batch_0275', 'batch_0017', 'batch_0088', 'batch_0044', 'batch_0002', 'batch_0325', 'batch_0087', 'batch_0011', 'batch_0400', 'batch_0277', 'batch_0114', 'batch_0431', 'batch_0291', 'batch_0399']

    for batch_name, info in batch_info.items():
        print(f"Batch: {batch_name}")
        print(f"关键值: {info['key_value']}")
        print(f"变量值: {info['batch_content']}")
        print(f"完整内容: {info['complete_content']}")
        print("-" * 50)

        save_dir = f'/home/xiatianhao/test/{batch_name}'
        target_columns = info['complete_content']
        target_columns.append('时间')

        if batch_name:
            if not os.path.exists(save_dir):

                summary_csv = os.path.join(save_dir, 'segment_summary.csv')
                output_file_path = os.path.join(save_dir, 'output.txt')
                print(f"Batch: {batch_name}")
                print(target_columns)
                segment_results = []  # 存放每个时间段的结果
                base_folder = save_dir


                # ==================== 修改后的调用方式 ====================
                if use_random_windows:
                    # 执行随机时间窗口提取和选择
                    windows_list = extract_multiple_timeframes(
                        parquet_folder=parquet_folder,
                        target_columns=target_columns,
                        time_column='时间',
                        timeframe_days=14,
                        num_windows=4
                    )
                else:
                    # 执行指定时间窗口提取
                    windows_list = extract_multiple_timeframes(
                        parquet_folder=parquet_folder,
                        target_columns=target_columns,
                        time_column='时间',
                        specified_windows=specified_windows  # 传入指定时间窗口
                    )
                # ======================================================

                # 打印窗口信息
                if windows_list:
                    print_windows_info(windows_list, '时间')


                tags = {
                    'y': info['key_value'],  # 目标变量
                    'u': info['batch_content']  # 控制变量
                }

                remove_data=[]
                remove_info=""
                for i, window_df in enumerate(windows_list):
                    print("开始数值检测")
                    #window_df = downsample_dataframe(window_df,freq='600S',time_col='时间')
                    sate=True
                    ex_dir=os.path.join(save_dir, f'{i+1}')
                    start_time = window_df.iloc[0]['时间']
                    end_time = window_df.iloc[-1]['时间']
                    result_json = {'start_time': start_time,
                                   'end_time': end_time,
                                   'tags': tags}
                    col = info['key_value'][0]
                    metrics = calculate_quality_metrics(window_df[col])
                    is_periodic, period, score = detect_periodicity(window_df[col], nlags=50000)
                    scores_df, fig = analyze_with_usability(window_df, col, fs=1.0)
                    usability_avg = scores_df['usability'].mean()
                    while sate:
                        if 'analyzer' in locals():
                            del analyzer
                            gc.collect()
                        window_df=remove_columns(window_df, remove_data)
                        tags['u'] = [item for item in tags['u'] if item not in remove_data]

                        if is_dataframe_valid(window_df) and tags['y'] != [] :
                            print(f"检测通过开始第{i + 1}个时间段分析")

                            analyzer = PredictabilityAnalyzer_v1(lag_y=120, lag_u=120, tags=tags,
                                                              exp_dir=ex_dir)
                            analyzer.fit_predict(window_df)
                            diag_str = analyzer.diagnose(window_df, result_json,remove_info)
                            print("\n" + "=" * 50)
                            print(diag_str)
                            print("=" * 50)
                            if "线性耦合" in diag_str:
                                var_name=extract_variable_from_string(diag_str)
                                remove_data.append(var_name)
                                shutil.rmtree(ex_dir)
                                remove_info=f"\n出现信息泄露，删除高相关变量{remove_data}重新计算"
                                print("出现信息泄露，删除高相关变量重新计算")
                                continue

                        else:
                            print('目标列或者数据其中一个为空')

                        sate = False

                    text = extract_after_conclusion(diag_str)

                    result={
                        'segment_id':i+1,
                        'start': start_time,
                        'end': end_time,
                        'data_points': len(window_df),
                        'is_stationary': metrics['Is_Stationary'],
                        'adf_p_value': metrics['ADF_p_value'],
                        'adf_stats': metrics['adf_stats'],
                        'predictability_score': metrics['Predictability_Score'],
                        'is_periodic': is_periodic,
                        'period': period if is_periodic else None,
                        'period_strength': score,
                        'usability_avg': usability_avg,
                        'result':text
                    }
                    segment_results.append(result)

                if segment_results:
                    summary_df = pd.DataFrame(segment_results)
                    summary_df.to_csv(summary_csv, index=False, encoding='utf-8-sig')

                    numeric_cols = ['data_points', 'adf_p_value', 'adf_stats', 'predictability_score',
                                    'period_strength', 'usability_avg']
                    # 将可能存在的None转换为NaN以便平均
                    avg_df = summary_df[numeric_cols].apply(pd.to_numeric, errors='coerce')
                    averages = avg_df.mean(skipna=True)

                    #计算平均值
                    avg_row = {'segment_id': 'AVG'}
                    for col in numeric_cols:
                        avg_row[col] = averages[col] if not pd.isna(averages[col]) else None
                    for col in summary_df.columns:
                        if col not in avg_row:
                            avg_row[col] = ''
                    summary_df_avg = pd.concat([summary_df, pd.DataFrame([avg_row])], ignore_index=True)
                    avg_csv_path = summary_csv.replace('.csv', '_with_avg.csv')
                    summary_df_avg.to_csv(avg_csv_path, index=False, encoding='utf-8-sig')

                fig, summary_df, downsampled_df, value_column = process_data_with_time_ranges(base_folder, parquet_folder)
                if fig is not None:
                    plt.show()

                    # 保存结果
                    fig.savefig(base_folder + f'/time_series_with_marked_periods.png', dpi=300, bbox_inches='tight')

                    print(f"\n结果已保存:")
                    print(f"- 图表: time_series_with_marked_periods.png")
                    print(f"- 使用的目标列: {value_column}")


# 新增独立函数，可以直接调用指定时间窗口模式
def extract_specified_timeframes_fast(
    parquet_folder,
    target_columns,
    time_windows,
    time_column='时间'
):
    parquet_files = [
        os.path.join(root, f)
        for root, _, files in os.walk(parquet_folder)
        for f in files if f.endswith('.parquet') and 'processed' not in f
    ]

    result = []
    for i, (start, end) in enumerate(time_windows):
        df = read_parquet_by_time_range(
            parquet_files,
            target_columns,
            time_column,
            pd.to_datetime(start),
            pd.to_datetime(end)
        )
        if not df.empty:
            result.append(df.reset_index(drop=True))
    return result

def read_parquet_by_time_range(
    parquet_files,
    columns,
    time_column,
    start_time,
    end_time
):
    dfs = []

    for fp in parquet_files:
        try:
            df = pd.read_parquet(
                fp,
                columns=columns,
                filters=[
                    (time_column, '>=', start_time),
                    (time_column, '<=', end_time),
                ]
            )
            if not df.empty:
                dfs.append(df)
        except Exception as e:
            print(f"{fp} 读取失败: {e}")

    if not dfs:
        return pd.DataFrame()

    return (
        pd.concat(dfs, ignore_index=True)
          .sort_values(time_column)
          .groupby(time_column, as_index=False)
          .first()
    )



if __name__ == "__main__":
    main()
