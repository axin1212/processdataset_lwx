import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from ACF_test import detect_periodicity
from ADF_test import calculate_quality_metrics
from DLinear_test import run_pipeline
from result_visual import process_all_folders
import json
import logging

import os
from datetime import datetime
from pathlib import Path

def is_file_modified_after(file_path, ref_time):
    """
    判断文件的最后修改时间是否晚于给定的参考时间。

    参数:
        file_path: 文件路径
        ref_time: 参考时间，可以是以下几种类型：
                  - Unix 时间戳（float/int）
                  - 日期时间字符串，格式如 "%Y-%m-%d %H:%M:%S"
                  - datetime 对象
    返回:
        bool: 如果文件存在且最后修改时间晚于 ref_time 返回 True，否则 False
    """
    # 1. 检查文件是否存在
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return False

    # 2. 获取文件最后修改时间戳
    file_mtime = os.path.getmtime(file_path)  # float

    # 3. 将用户提供的 ref_time 统一转换为时间戳
    if isinstance(ref_time, (int, float)):
        ref_timestamp = float(ref_time)
    elif isinstance(ref_time, str):
        # 尝试解析字符串，你可以根据实际格式调整
        try:
            dt = datetime.strptime(ref_time, "%Y-%m-%d %H:%M:%S")
            ref_timestamp = dt.timestamp()
        except ValueError:
            print("无法解析时间字符串，请使用格式 YYYY-MM-DD HH:MM:SS")
            return False
    elif isinstance(ref_time, datetime):
        ref_timestamp = ref_time.timestamp()
    else:
        print("不支持的参考时间类型")
        return False

    # 4. 比较
    return file_mtime > ref_timestamp




def analyze_with_usability(df, column_name, fs=1.0, window_size=2048):
    """
    计算 SNR, RMSE 并生成最终的片段可用度得分 (Usability Score)
    """

    series = df[column_name].interpolate().fillna(method='bfill').values
    num_windows = len(series) // window_size
    results = []
    threshold = 5

    for i in range(num_windows):
        segment = series[i * window_size: (i + 1) * window_size]

        # --- 1. 计算 SNR Score (频域) ---
        seg_detrend = signal.detrend(segment - np.mean(segment))
        freqs, psd = signal.welch(seg_detrend, fs, nperseg=512)
        snr_s = np.max(psd) / (np.median(psd) + 1e-12)

        # --- 2. 计算 Naive RMSE (时域) ---
        rmse = np.sqrt(mean_squared_error(segment[1:], segment[:-1]))

        # --- 3. 计算综合可用度 (Usability Score) ---
        # 逻辑：SNR 越高分越高；RMSE 需要在合理区间(排除死线和极端毛刺)
        # 这里使用 Log 缩放 SNR，使其更平滑
        snr_component = np.clip(np.log1p(snr_s) / np.log1p(20), 0, 1)
        #print(np.log1p(snr_s) / np.log1p(20))

        # RMSE 权重：太小(死线)或太大(毛刺)都会扣分
        # 假设该位号标准差的 0.01倍以下定义为死线
        std_global = np.std(series)
        if rmse < 0.001 * std_global or rmse > 10 * std_global:
            rmse_weight = 0.2  # 质量极差
        else:
            rmse_weight = 1.0

        usability = snr_component * rmse_weight * 100


        results.append({
            'window': i,
            'snr': snr_s,
            'rmse': rmse,
            'usability': usability
        })

    res_df = pd.DataFrame(results)
    scores_s = np.array(res_df['snr'])
    high_quality_ratio = np.mean(scores_s > threshold) * 100
    logger.info(f"结果: {high_quality_ratio:.2f}% 的时段包含有效物理特征 (Score > {threshold})")

    # --- 可视化部分 ---
    fig, axes = plt.subplots(4, 1, figsize=(14, 14), sharex=False)

    # 子图 1: 原始波形
    axes[0].plot(series[:min(len(series), 100000)], color='gray', alpha=0.5)
    axes[0].set_title(f"Raw Data: {column_name}")

    # 子图 2: SNR Score
    axes[1].plot(res_df['window'], res_df['snr'], color='red')
    axes[1].set_title("Frequency Purity (SNR Score)")

    # 子图 3: Naive RMSE
    axes[2].plot(res_df['window'], res_df['rmse'], color='green')
    axes[2].set_title("Temporal Volatility (RMSE)")

    # 子图 4: 最终可用度 (Usability)
    colors = ['green' if x > 60 else 'orange' if x > 30 else 'red' for x in res_df['usability']]
    axes[3].bar(res_df['window'], res_df['usability'], color=colors, alpha=0.7)
    axes[3].axhline(y=60, color='blue', linestyle='--', label='High Quality Threshold')
    axes[3].set_title("Final Usability Score (0-100) - For Data Selection")
    axes[3].set_ylim(0, 105)
    axes[3].legend()

    plt.tight_layout()
    plt.show()

    return res_df,fig


# results = analyze_with_usability(df, 'Tag_001')


# 使用示例
import os
from pathlib import Path
from typing import Optional, Union, List, Dict, Tuple
import pandas as pd
import numpy as np
import math
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler()] # 默认只出控制台
)
logger = logging.getLogger(__name__)



def _detect_time_column_pyarrow(parquet_path: str) -> Optional[str]:
    """
    使用 PyArrow 检测 Parquet 文件中的时间列
    """
    try:
        schema = pq.read_schema(parquet_path)
        # 优先选择时间戳类型
        for field in schema:
            if pa.types.is_timestamp(field.type):
                return field.name
        # 其次根据列名关键词猜测
        time_keywords = ["timestamp", "时间", "datetime", "date", "ts"]
        for field in schema:
            name_lower = field.name.lower()
            for kw in time_keywords:
                if kw in name_lower:
                    return field.name
        # 最后返回第一列
        if schema.names:
            return schema.names[0]
        return None
    except Exception as e:
        logger.error(f"检测时间列失败: {e}")
        return None


def _find_parquet_file_for_column(column: str, search_path: str) -> str:
    """
    在指定路径（文件或文件夹）中查找包含目标列的第一个 Parquet 文件
    """
    path = Path(search_path)
    if not path.exists():
        raise FileNotFoundError(f"路径不存在: {search_path}")

    if path.is_file():
        if path.suffix.lower() != '.parquet':
            raise ValueError(f"文件不是 Parquet 格式: {search_path}")
        # 检查列是否存在
        schema = pq.read_schema(path)
        if column not in schema.names:
            raise ValueError(f"列 '{column}' 不在文件 {path} 的 schema 中")
        return str(path)

    # 遍历文件夹
    parquet_files = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.endswith('.parquet'):
                parquet_files.append(os.path.join(root, file))

    if not parquet_files:
        raise FileNotFoundError(f"在 {search_path} 中未找到任何 Parquet 文件")

    for fp in parquet_files:
        try:
            schema = pq.read_schema(fp)
            if column in schema.names:
                logger.info(f"为列 '{column}' 找到包含它的文件: {fp}")
                return fp
        except Exception as e:
            logger.warning(f"读取文件 {fp} 的 schema 失败: {e}")
            continue

    raise ValueError(f"在路径 {search_path} 中未找到包含列 '{column}' 的 Parquet 文件")


def _count_rows_pyarrow(parquet_path: str, time_col: str,
                        start_dt: Optional[pd.Timestamp],
                        end_dt: Optional[pd.Timestamp]) -> int:
    """
    统计满足时间条件的行数（使用 PyArrow dataset）
    """
    try:
        dataset = ds.dataset(parquet_path, format="parquet")
        filters = []
        if start_dt is not None:
            filters.append((time_col, '>=', start_dt))
        if end_dt is not None:
            filters.append((time_col, '<=', end_dt))
        # 组合过滤条件
        if filters:
            filter_expr = None
            for col, op, val in filters:
                if op == '>=':
                    cond = ds.field(col) >= val
                elif op == '<=':
                    cond = ds.field(col) <= val
                else:
                    continue
                filter_expr = cond if filter_expr is None else filter_expr & cond
        else:
            filter_expr = None

        scanner = dataset.scanner(columns=[time_col], filter=filter_expr)
        count = 0
        for batch in scanner.to_batches():
            count += batch.num_rows
        return count
    except Exception as e:
        logger.error(f"统计行数失败: {e}")
        # 保守估计，避免采样步长过小
        return 1_000_000


def _read_single_column(parquet_path: str, column: str, time_col: str,
                        start_dt: Optional[pd.Timestamp],
                        end_dt: Optional[pd.Timestamp],
                        stride: int, max_points_per_file: int) -> Tuple[List[str], List[float]]:
    """
    从单个文件中流式读取并采样一列数据，返回时间戳列表和值列表
    """
    try:
        dataset = ds.dataset(parquet_path, format="parquet")
        filters = []
        if start_dt is not None:
            filters.append((time_col, '>=', start_dt))
        if end_dt is not None:
            filters.append((time_col, '<=', end_dt))
        if filters:
            filter_expr = None
            for col, op, val in filters:
                if op == '>=':
                    cond = ds.field(col) >= val
                elif op == '<=':
                    cond = ds.field(col) <= val
                else:
                    continue
                filter_expr = cond if filter_expr is None else filter_expr & cond
        else:
            filter_expr = None

        scanner = dataset.scanner(columns=[time_col, column], filter=filter_expr)

        timestamps = []
        values = []
        count = 0

        for batch in scanner.to_batches():
            df_batch = batch.to_pandas()
            if time_col not in df_batch.columns or column not in df_batch.columns:
                continue

            time_series = pd.to_datetime(df_batch[time_col], errors='coerce')
            val_series = df_batch[column]
            mask = time_series.notna() & val_series.notna()
            time_series = time_series[mask]
            val_series = val_series[mask]

            for i in range(len(time_series)):
                if count % stride == 0:
                    timestamps.append(time_series.iloc[i].isoformat())
                    values.append(float(val_series.iloc[i]))
                    if len(timestamps) >= max_points_per_file:
                        return timestamps, values
                count += 1

        return timestamps, values
    except Exception as e:
        logger.error(f"读取列 {column} 失败: {e}")
        # 回退：尝试用 Pandas 直接读取（小文件）
        try:
            df = pd.read_parquet(parquet_path, engine='pyarrow')
            if time_col not in df.columns or column not in df.columns:
                raise ValueError(f"时间列或数值列缺失")
            df = df[[time_col, column]].copy()
            df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
            df = df.dropna(subset=[time_col, column])
            if start_dt is not None:
                df = df[df[time_col] >= start_dt]
            if end_dt is not None:
                df = df[df[time_col] <= end_dt]
            df = df.sort_values(time_col)
            # 采样
            if len(df) > max_points_per_file:
                indices = np.linspace(0, len(df)-1, max_points_per_file, dtype=int)
                df = df.iloc[indices]
            return df[time_col].dt.isoformat().tolist(), df[column].tolist()
        except Exception as e2:
            logger.error(f"Pandas 回退也失败: {e2}")
            raise


def _downsample_df(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    """
    对 DataFrame 进行等间隔下采样（按行数）
    """
    n = len(df)
    if n <= max_points:
        return df
    idx = np.linspace(0, n - 1, num=max_points, dtype=int)
    return df.iloc[idx].reset_index(drop=True)


def get_timeseries(
    folder_or_file: Union[str, Dict[str, str]],
    columns: Union[str, List[str]],
    start: Optional[str] = None,
    end: Optional[str] = None,
    max_points: Optional[int] = None,
    time_column: Optional[str] = None
) -> pd.DataFrame:
    """
    从一个或多个 Parquet 文件中读取多个时间序列列，按时间合并后返回 DataFrame。

    Parameters
    ----------
    folder_or_file : str or dict
        - 如果是字符串，表示包含 Parquet 文件的文件夹路径或单个文件路径。
          函数会在该路径下为每个列自动查找包含它的第一个 Parquet 文件。
        - 如果是字典，键为列名，值为该列对应的文件路径或文件夹路径。
    columns : str or list of str
        需要提取的数值列名（位号），可以指定单个或多个。
    start : str, optional
        起始时间，任何可被 pandas 解析的字符串格式。
    end : str, optional
        结束时间，任何可被 pandas 解析的字符串格式。
    max_points : int, optional
        最大返回点数。如果合并后的数据点数超过此值，将进行等间隔下采样。
        若为 None，则返回全部数据（可能极大，请注意内存）。
    time_column : str, optional
        时间列的名称。如果未提供，将自动检测。注意：如果不同文件的时间列名不一致，
        自动检测可能导致混乱，建议统一指定。

    Returns
    -------
    pd.DataFrame
        包含时间列和所有请求的数值列。时间列名由 time_column 决定（若未指定则为 'timestamp'），
        数值列名与输入的 columns 保持一致。时间列作为 DataFrame 的第一列。
    """
    # 1. 将 columns 统一为列表
    if isinstance(columns, str):
        single_column = True
        col_list = [columns]
    else:
        single_column = False
        col_list = columns

    # 2. 确定每个列对应的文件路径
    file_map = {}  # 列名 -> 文件路径
    if isinstance(folder_or_file, dict):
        # 用户直接提供了列到路径的映射
        for col, path in folder_or_file.items():
            if col not in col_list:
                continue  # 忽略不在请求列表中的列
            # 如果路径是文件，直接使用；如果是文件夹，查找包含该列的文件
            if Path(path).is_file():
                file_map[col] = path
            else:
                # 在文件夹中查找
                file_map[col] = _find_parquet_file_for_column(col, path)
        # 检查是否有缺失的列
        missing = [col for col in col_list if col not in file_map]
        if missing:
            raise ValueError(f"以下列未在输入字典中找到对应的文件: {missing}")
    else:
        # folder_or_file 是普通路径，为每个列在路径下查找文件
        for col in col_list:
            file_map[col] = _find_parquet_file_for_column(col, folder_or_file)

    logger.info(f"列与文件映射: {file_map}")

    # 3. 确定时间列名
    # 如果用户未指定 time_column，我们为每个文件自动检测，但合并时需要统一时间列名
    # 如果检测结果不一致，将使用第一个文件的时间列名作为基准，或抛出警告
    if time_column is None:
        # 先检测第一个文件的时间列作为基准
        first_file = next(iter(file_map.values()))
        base_time_col = _detect_time_column_pyarrow(first_file)
        if base_time_col is None:
            raise ValueError(f"无法自动检测文件 {first_file} 的时间列，请通过 time_column 参数指定")
        logger.info(f"自动检测到基准时间列: {base_time_col}")
        # 检查其他文件是否也包含该时间列，若缺少则报错
        for col, fp in file_map.items():
            schema = pq.read_schema(fp)
            if base_time_col not in schema.names:
                raise ValueError(f"文件 {fp} 中不存在时间列 '{base_time_col}'，请统一时间列名或手动指定 time_column")
        time_column = base_time_col
    else:
        # 检查所有文件是否都存在指定的时间列
        for col, fp in file_map.items():
            schema = pq.read_schema(fp)
            if time_column not in schema.names:
                raise ValueError(f"文件 {fp} 中不存在指定的时间列 '{time_column}'")

    # 4. 解析时间范围
    start_dt = pd.to_datetime(start) if start else None
    end_dt = pd.to_datetime(end) if end else None

    # 5. 为每个列读取数据
    series_list = []
    for col in col_list:
        fp = file_map[col]

        # 估算该文件的行数，计算采样步长
        if max_points is not None and max_points > 0:
            total_rows = _count_rows_pyarrow(fp, time_column, start_dt, end_dt)
            stride = max(1, math.ceil(total_rows / max_points))
            logger.info(f"列 {col}: 文件 {fp} 行数估计 {total_rows}, 采样步长 {stride}")
            per_file_max = max_points  # 每个文件大约返回 max_points 行
        else:
            stride = 1
            per_file_max = 10**9  # 很大的数，相当于不限制

        # 读取该列数据
        ts, vals = _read_single_column(fp, col, time_column, start_dt, end_dt, stride, per_file_max)
        if not ts:
            logger.warning(f"列 {col} 没有符合条件的数据")
            # 创建空 Series，便于合并
            s = pd.Series(name=col, dtype=float)
        else:
            s = pd.Series(vals, index=pd.to_datetime(ts), name=col)
        series_list.append(s)

    # 6. 合并所有 Series（外连接，时间轴自动对齐）
    if series_list:
        merged_df = pd.concat(series_list, axis=1, sort=True)
        # 索引排序
        merged_df = merged_df.sort_index()
    else:
        merged_df = pd.DataFrame()

    # 7. 如果合并后行数超过 max_points，进行下采样
    if max_points is not None and len(merged_df) > max_points:
        merged_df = _downsample_df(merged_df, max_points)

    # 8. 将时间索引转换为列
    merged_df.reset_index(inplace=True)
    merged_df.rename(columns={'index': time_column}, inplace=True)

    # 9. 如果只请求一列，保持与旧版本一致的返回格式（时间列 + 数值列）
    if single_column:
        # 列顺序：时间列在前，数值列在后
        merged_df = merged_df[[time_column, columns]]

    return merged_df


# 示例用法（当直接运行此脚本时）
if __name__ == "__main__":
    # 请替换为实际路径和参数
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    json_path = "/home/xiatianhao/test/re_merged_batch_results.json"
    json_data = json.load(open(json_path))
    batch_info = json_data
    # 用户指定一个时间，比如今天零点
    user_time = "2026-03-06 10:00:00"

    for batch_name, info in batch_info.items():
        print(f"Batch: {batch_name}")
        print(f"关键值: {info['key_value']}")
        print("-" * 50)

        if batch_name:
            if os.path.exists(f'/var/batch_results/{batch_name}') and not os.path.exists(f'/var/batch_results/{batch_name}/time_series_anlyse.png'):
                save_dir = f'/var/batch_results/{batch_name}'
                log_file_path = os.path.join(save_dir, 'output.txt')
                # 创建一个针对该文件的 handler
                file_handler = logging.FileHandler(log_file_path, encoding='utf-8')
                file_handler.setLevel(logging.INFO)
                formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
                file_handler.setFormatter(formatter)
                logger.addHandler(file_handler)
                logger.info(f"====== 开始处理 Batch: {batch_name} ======")
                logger.info(f"关键值: {info['key_value']}")

                col=info['key_value'][0]
                df = get_timeseries(
                    folder_or_file="/5T-1-FTP/Industrial_Net/Process_Data/Process_Data_base_DCS/安徽华尔泰/",
                    columns=col,
                    start='2025-04-01 10:56:37',
                    end='2025-04-08 10:56:37',
                    max_points=None
                )
                print(df.head())
                print(f"返回数据点数: {len(df)}")

                metrics = calculate_quality_metrics(df[col])
                logger.info(f"平稳性: {'是' if metrics['Is_Stationary'] else '否'} (p={metrics['ADF_p_value']:.4f})(adf_stats={metrics['adf_stats']:.4f})")
                logger.info(f"可预测性得分 (0-1): {metrics['Predictability_Score']:.4f}")
                is_periodic, period, score = detect_periodicity(df[col],nlags=50000)

                if is_periodic:
                     logger.info(f"√ 检测到周期性！主周期为 {period} 个采样点，相关强度: {score:.2f}")
                else:
                     logger.info("× 未检测到明显周期性，该数据倾向于随机噪声或纯趋势。")
                scores,fig = analyze_with_usability(df, col, fs=1.0)
                if fig is not None:
                    # 保存结果
                    fig.savefig(f'/var/batch_results/{batch_name}' + f'/time_series_anlyse.png', dpi=300, bbox_inches='tight')

                    print("保存成功")

                logger.info(f"====== Batch {batch_name} 处理结束 ======\n")
                file_handler.close()
                logger.removeHandler(file_handler)
