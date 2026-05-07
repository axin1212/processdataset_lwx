import pandas as pd
import numpy as np
from collections import Counter
import warnings
from typing import Dict, List, Tuple, Union, Any, Optional, Set
import os
import json
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum


class DetectionType(Enum):
    """检测类型枚举"""
    ALL = "all"  # 所有指标
    BASIC = "basic"  # 基础统计
    DUPLICATE = "duplicate"  # 重复值检测
    ZERO = "zero"  # 零值检测
    ONE = "one"  # 一值检测
    UNIQUE = "unique"  # 唯一值检测
    NEGATIVE = "negative"  # 负值检测
    CONSTANT = "constant"  # 恒定值检测
    WITHOUT_CONSTANT = "without_constant"  # 除恒定值外的所有指标


class GlobalEvaluationAnalyzer:
    """
    数据全局质量分析器
    用于检测数据文件的各项质量指标
    """

    def __init__(self, file_path: str, timestamp_col: str = None):
        """
        初始化分析器

        Parameters:
        -----------
        file_path : str
            数据文件路径 (CSV 或 Parquet)
        timestamp_col : str, optional
            时间戳列名，如果为None则默认第一列为时间戳
        """
        self.file_path = file_path
        self.timestamp_col = timestamp_col
        self.df = None
        self.feature_cols = []
        self.analysis_results = {}

    def _get_file_size_mb(self) -> float:
        """获取文件大小（MB）"""
        if not os.path.exists(self.file_path):
            return 0
        return os.path.getsize(self.file_path) / (1024 * 1024)

    def _read_csv_optimized(self) -> pd.DataFrame:
        """智能读取CSV文件，根据文件大小选择最优方式"""
        file_size_mb = self._get_file_size_mb()

        if file_size_mb <= 50:
            # 小文件：直接读取
            print(f"文件大小: {file_size_mb:.2f}MB，使用直接读取方式")
            return pd.read_csv(self.file_path)
        elif file_size_mb <= 100:
            # 中等文件：中等分块
            print(f"文件大小: {file_size_mb:.2f}MB，使用中等分块读取（20000行/块）")
            chunks = []
            for chunk in pd.read_csv(self.file_path, chunksize=20000):
                chunks.append(chunk)
            return pd.concat(chunks, ignore_index=True)
        elif file_size_mb <= 500:
            # 大文件：大分块
            print(f"文件大小: {file_size_mb:.2f}MB，使用大分块读取（50000行/块）")
            chunks = []
            for chunk in pd.read_csv(self.file_path, chunksize=50000):
                chunks.append(chunk)
            return pd.concat(chunks, ignore_index=True)
        else:
            # 超大文件：超大分块 + 内存优化
            print(f"文件大小: {file_size_mb:.2f}MB，使用超大分块读取（100000行/块）")
            chunks = []
            for chunk in pd.read_csv(self.file_path, chunksize=100000, low_memory=False):
                chunks.append(chunk)
            return pd.concat(chunks, ignore_index=True)

    def load_data(self) -> bool:
        """
        加载数据文件，智能判断文件大小选择最优读取方式

        Returns:
        --------
        bool : 是否成功加载
        """
        try:
            if not os.path.exists(self.file_path):
                raise FileNotFoundError(f"文件不存在: {self.file_path}")

            file_ext = os.path.splitext(self.file_path)[1].lower()

            if file_ext == '.csv':
                # 智能读取CSV文件
                self.df = self._read_csv_optimized()

            elif file_ext in ['.parquet', '.pq']:
                # Parquet文件使用pyarrow引擎
                file_size_mb = self._get_file_size_mb()
                print(f"Parquet文件大小: {file_size_mb:.2f}MB")
                self.df = pd.read_parquet(self.file_path, engine='pyarrow')

            else:
                raise ValueError(f"不支持的文件格式: {file_ext}")

            # 确定时间戳列和特征列
            if self.timestamp_col is None:
                self.timestamp_col = self.df.columns[0]

            self.feature_cols = [col for col in self.df.columns if col != self.timestamp_col]

            if len(self.feature_cols) == 0:
                raise ValueError("未找到特征列")

            print(f"成功加载数据: {self.file_path}")
            print(f"数据形状: {self.df.shape}")
            print(f"时间戳列: {self.timestamp_col}")
            print(f"特征列: {self.feature_cols}")

            return True

        except Exception as e:
            print(f"加载数据失败: {e}")
            return False

    def analyze(self,
                columns: Union[str, List[str]] = "all",
                detection_type: Union[DetectionType, str] = DetectionType.WITHOUT_CONSTANT,
                top_k: int = 10,
                max_workers: Optional[int] = None,
                **kwargs) -> Dict[str, Dict]:
        """
        灵活的数据质量分析主方法

        Parameters:
        -----------
        columns : Union[str, List[str]]
            要分析的列，可以是：
            - "all": 所有特征列
            - 单个列名: 如 "column1"
            - 列名列表: 如 ["column1", "column2"]

        detection_type : Union[DetectionType, str]
            检测类型，可以是：
            - DetectionType.ALL: 所有指标
            - DetectionType.BASIC: 基础统计
            - DetectionType.DUPLICATE: 重复值检测
            - DetectionType.ZERO: 零值检测
            - DetectionType.ONE: 一值检测
            - DetectionType.UNIQUE: 唯一值检测
            - DetectionType.NEGATIVE: 负值检测
            - DetectionType.CONSTANT: 恒定值检测
            - DetectionType.WITHOUT_CONSTANT: 除恒定值外的所有指标
            也可以是字符串，如 "all", "basic", "constant" 等

        top_k : int
            重复值检测中Top-K的K值

        max_workers : int, optional
            并行工作线程数，None表示自动设置

        Returns:
        --------
        Dict : 分析结果
        """
        # 确保数据已加载
        if self.df is None:
            if not self.load_data():
                return {}

        # 处理detection_type参数
        if isinstance(detection_type, str):
            detection_type = DetectionType(detection_type.lower())

        # 确定要分析的列
        if columns == "all":
            target_columns = self.feature_cols
        elif isinstance(columns, str):
            target_columns = [columns]
        else:
            target_columns = columns

        # 验证列是否存在
        for col in target_columns:
            if col not in self.df.columns:
                raise ValueError(f"列 '{col}' 不存在于数据中")

        # 自动设置并行工作线程数
        if max_workers is None:
            max_workers = min(len(target_columns), os.cpu_count() or 16)

        print(f"分析设置:")
        print(f"  分析列数: {len(target_columns)}")
        print(f"  检测类型: {detection_type.value}")
        print(f"  并行工作数: {max_workers}")

        # 根据检测类型选择分析方法
        if detection_type == DetectionType.ALL:
            return self._analyze_all_columns_parallel(target_columns, top_k, max_workers, include_constant=True)
        elif detection_type == DetectionType.WITHOUT_CONSTANT:
            return self._analyze_all_columns_parallel(target_columns, top_k, max_workers, include_constant=False)
        elif detection_type in [DetectionType.BASIC, DetectionType.DUPLICATE,
                                DetectionType.ZERO, DetectionType.ONE,
                                DetectionType.UNIQUE, DetectionType.NEGATIVE,
                                DetectionType.CONSTANT]:
            # 单一检测类型
            return self._analyze_specific_detection(target_columns, detection_type, top_k, max_workers, **kwargs)
        else:
            raise ValueError(f"不支持的检测类型: {detection_type}")

    def _analyze_all_columns_parallel(self,
                                      columns: List[str],
                                      top_k: int,
                                      max_workers: int,
                                      include_constant: bool = True) -> Dict[str, Dict]:
        """并行分析所有列的所有指标"""
        self.analysis_results = {}

        # 使用线程池并行处理
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_col = {
                executor.submit(self._analyze_single_column_optimized, col, top_k, include_constant): col
                for col in columns
            }

            # 收集结果
            completed = 0
            total = len(columns)

            for future in as_completed(future_to_col):
                col = future_to_col[future]
                try:
                    result = future.result()
                    self.analysis_results[col] = result
                    completed += 1
                    print(f"进度: {completed}/{total} - 已完成: {col}")
                except Exception as e:
                    print(f"分析列 {col} 时出错: {e}")
                    self.analysis_results[col] = {'error': str(e)}

        return self.analysis_results

    def _analyze_specific_detection(self,
                                    columns: List[str],
                                    detection_type: DetectionType,
                                    top_k: int,
                                    max_workers: int,
                                    **kwargs) -> Dict[str, Dict]:
        """分析特定检测类型"""
        self.analysis_results = {}

        # 使用线程池并行处理
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_col = {
                executor.submit(self._analyze_single_detection, col, detection_type, top_k, **kwargs): col
                for col in columns
            }

            # 收集结果
            completed = 0
            total = len(columns)

            for future in as_completed(future_to_col):
                col = future_to_col[future]
                try:
                    result = future.result()
                    self.analysis_results[col] = result
                    completed += 1
                    print(f"进度: {completed}/{total} - 已完成: {col}")
                except Exception as e:
                    print(f"分析列 {col} 时出错: {e}")
                    self.analysis_results[col] = {'error': str(e)}

        return self.analysis_results

    def _analyze_single_column_optimized(self, column: str, top_k: int, include_constant: bool = True) -> Dict[
        str, Any]:
        """分析单个列的所有指标"""
        col_data = self.df[column]
        total_count = len(col_data)

        # 基础结果
        result = {
            'column_name': column,
            'total_count': total_count,
            'data_type': str(col_data.dtype),
            'basic_stats': self._get_basic_stats_fast(col_data)
        }

        # 一次性计算所有统计信息
        stats = self._calculate_all_stats_optimized(col_data, top_k, include_constant)
        result.update(stats)

        return result

    def _analyze_single_detection(self,
                                  column: str,
                                  detection_type: DetectionType,
                                  top_k: int,
                                  **kwargs) -> Dict[str, Any]:
        """分析单个列的特定检测类型"""
        col_data = self.df[column]
        total_count = len(col_data)
        is_numeric = pd.api.types.is_numeric_dtype(col_data)

        result = {
            'column_name': column,
            'total_count': total_count,
            'data_type': str(col_data.dtype),
            'detection_type': detection_type.value
        }

        # 根据检测类型执行对应的检测
        if detection_type == DetectionType.BASIC:
            result['basic_stats'] = self._get_basic_stats_fast(col_data)

        elif detection_type == DetectionType.DUPLICATE:
            value_counts = col_data.value_counts()
            clean_data = col_data.dropna()
            clean_count = len(clean_data)
            result['duplicate_analysis'] = self._detect_duplicates_fast(col_data, value_counts, clean_count)

        elif detection_type == DetectionType.ZERO:
            result['zero_value_analysis'] = self._detect_zero_values_fast(col_data, is_numeric, total_count)

        elif detection_type == DetectionType.ONE:
            result['one_value_analysis'] = self._detect_one_values_fast(col_data, is_numeric, total_count)

        elif detection_type == DetectionType.UNIQUE:
            value_counts = col_data.value_counts()
            result['unique_value_analysis'] = self._detect_unique_values_fast(col_data, value_counts, total_count)

        elif detection_type == DetectionType.NEGATIVE:
            result['negative_value_analysis'] = self._detect_negative_values_fast(col_data, is_numeric, total_count)

        elif detection_type == DetectionType.CONSTANT:
            constant_segments = self._detect_constant_segments_optimized(col_data, **kwargs)
            result['constant_segments'] = constant_segments
            result['constant_segment_count'] = len(constant_segments)
            result['has_constant_segments'] = len(constant_segments) > 0

        else:
            raise ValueError(f"不支持的检测类型: {detection_type}")

        return result

    def _calculate_all_stats_optimized(self, data: pd.Series, top_k: int, include_constant: bool = True) -> Dict[
        str, Any]:
        """优化计算所有统计信息"""
        total_count = len(data)
        is_numeric = pd.api.types.is_numeric_dtype(data)

        # 使用value_counts快速获取频次信息
        value_counts = data.value_counts()
        clean_data = data.dropna()
        clean_count = len(clean_data)

        # 优化版频次统计
        top_k_values = []
        for value, count in value_counts.head(top_k).items():
            top_k_values.append({
                'value': value if not pd.isna(value) else 'NaN',
                'count': int(count),
                'percentage': float(count / total_count)
            })

        # 使用并行计算其他统计
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {
                'dup': executor.submit(self._detect_duplicates_fast, data, value_counts, clean_count),
                'zero': executor.submit(self._detect_zero_values_fast, data, is_numeric, total_count),
                'one': executor.submit(self._detect_one_values_fast, data, is_numeric, total_count),
                'unique': executor.submit(self._detect_unique_values_fast, data, value_counts, total_count),
                'neg': executor.submit(self._detect_negative_values_fast, data, is_numeric, total_count)
            }

            dup_analysis = futures['dup'].result()
            zero_analysis = futures['zero'].result()
            one_analysis = futures['one'].result()
            unique_analysis = futures['unique'].result()
            neg_analysis = futures['neg'].result()

        # 恒定值检测（可选）
        constant_segments = []
        if include_constant:
            constant_segments = self._detect_constant_segments_optimized(data)

        stats = {
            'value_frequency': {
                'top_k_values': top_k_values,
                'total_unique_values': int(len(value_counts)),
                'constant_segments': constant_segments if include_constant else []
            },
            'duplicate_analysis': dup_analysis,
            'zero_value_analysis': zero_analysis,
            'one_value_analysis': one_analysis,
            'unique_value_analysis': unique_analysis,
            'negative_value_analysis': neg_analysis
        }

        return stats

    def _get_basic_stats_fast(self, data: pd.Series) -> Dict[str, Any]:
        """快速获取基础统计信息"""
        null_count = data.isnull().sum()
        total_count = len(data)
        null_percentage = float(null_count / total_count)

        stats = {
            'null_count': int(null_count),
            'null_percentage': null_percentage
        }

        # 只有数值列才计算统计量
        if pd.api.types.is_numeric_dtype(data):
            clean_data = data.dropna()
            if len(clean_data) > 0:
                stats.update({
                    'mean': float(clean_data.mean()),
                    'std': float(clean_data.std()),
                    'min': float(clean_data.min()),
                    'max': float(clean_data.max()),
                    'median': float(clean_data.median()),
                    'q1': float(clean_data.quantile(0.25)),
                    'q3': float(clean_data.quantile(0.75))
                })
            else:
                stats.update({
                    'mean': None,
                    'std': None,
                    'min': None,
                    'max': None,
                    'median': None,
                    'q1': None,
                    'q3': None
                })

        return stats

    def _detect_constant_segments_optimized(self, data: pd.Series, threshold: int = 3600) -> List[Dict]:
        """
        恒定值检测 - 使用向量化操作和提前退出策略
        """
        if len(data) < threshold:
            return []

        constant_segments = []
        data_values = data.values
        n = len(data_values)

        # 使用向量化操作找到变化点
        if n > 1:
            # 计算相邻元素是否相等
            if pd.api.types.is_numeric_dtype(data):
                # 数值型数据：处理NaN情况
                changes = np.zeros(n, dtype=bool)
                for i in range(1, n):
                    if (np.isnan(data_values[i - 1]) and np.isnan(data_values[i])) or \
                            (not np.isnan(data_values[i - 1]) and not np.isnan(data_values[i]) and
                             data_values[i - 1] == data_values[i]):
                        changes[i] = False
                    else:
                        changes[i] = True
            else:
                # 非数值型数据
                changes = data_values[1:] != data_values[:-1]
                changes = np.concatenate([[False], changes])
        else:
            return []

        # 找到所有变化点的位置
        change_indices = np.where(changes)[0]

        # 添加起始和结束位置
        segments = []
        start_idx = 0

        for change_idx in change_indices:
            segment_length = change_idx - start_idx
            if segment_length >= threshold:
                segments.append({
                    'start_index': start_idx,
                    'end_index': change_idx - 1,
                    'length': segment_length,
                    'value': data_values[start_idx] if not pd.isna(data_values[start_idx]) else 'NaN'
                })
                # 如果已经找到很多区段，提前退出
                if len(segments) >= 15:
                    break
            start_idx = change_idx

        # 处理最后一个区段
        final_segment_length = n - start_idx
        if final_segment_length >= threshold and len(segments) < 15:
            segments.append({
                'start_index': start_idx,
                'end_index': n - 1,
                'length': final_segment_length,
                'value': data_values[start_idx] if not pd.isna(data_values[start_idx]) else 'NaN'
            })

        # 按长度排序并限制数量
        segments.sort(key=lambda x: x['length'], reverse=True)
        return segments[:10]  # 只返回前10个最长的区段

    def _detect_duplicates_fast(self, data: pd.Series, value_counts: pd.Series, clean_count: int) -> Dict[str, Any]:
        """重复值检测"""
        if clean_count == 0:
            return {'duplicate_summary': {}}

        most_frequent_value = value_counts.index[0] if len(value_counts) > 0 else None
        duplicate_summary = {
            'most_frequent_value': most_frequent_value if not pd.isna(most_frequent_value) else 'NaN',
            'most_frequent_count': int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
            'unique_values_count': int(len(value_counts)),
            'duplication_rate': float(1 - (len(value_counts) / clean_count))
        }

        return {'duplicate_summary': duplicate_summary}

    def _detect_zero_values_fast(self, data: pd.Series, is_numeric: bool, total_count: int) -> Dict[str, float]:
        """零值检测"""
        nan_count = data.isnull().sum()

        if is_numeric:
            # 使用NumPy加速零值计算
            zero_count = np.sum(data.values == 0) if len(data) > 0 else 0
            zero_nan_count = zero_count + nan_count

            return {
                'zero_count': int(zero_count),
                'zero_percentage': float(zero_count / total_count),
                'nan_count': int(nan_count),
                'nan_percentage': float(nan_count / total_count),
                'zero_nan_count': int(zero_nan_count),
                'zero_nan_percentage': float(zero_nan_count / total_count)
            }
        else:
            return {
                'zero_count': 0,
                'zero_percentage': 0.0,
                'nan_count': int(nan_count),
                'nan_percentage': float(nan_count / total_count),
                'zero_nan_count': int(nan_count),
                'zero_nan_percentage': float(nan_count / total_count)
            }

    def _detect_one_values_fast(self, data: pd.Series, is_numeric: bool, total_count: int) -> Dict[str, float]:
        """一值检测"""
        if is_numeric and len(data) > 0:
            one_count = np.sum(data.values == 1)
            return {
                'one_count': int(one_count),
                'one_percentage': float(one_count / total_count)
            }
        else:
            return {
                'one_count': 0,
                'one_percentage': 0.0
            }

    def _detect_unique_values_fast(self, data: pd.Series, value_counts: pd.Series, total_count: int) -> Dict[str, Any]:
        """唯一值检测"""
        unique_count = len(value_counts)

        return {
            'unique_count': int(unique_count),
            'unique_percentage': float(unique_count / total_count),
            'homogenization_warning': unique_count / total_count < 0.1
        }

    def _detect_negative_values_fast(self, data: pd.Series, is_numeric: bool, total_count: int) -> Dict[str, Any]:
        """负值检测"""
        if is_numeric and len(data) > 0:
            negative_count = np.sum(data.values < 0)
            return {
                'negative_count': int(negative_count),
                'negative_percentage': float(negative_count / total_count),
                'has_negative': negative_count > 0
            }
        else:
            return {
                'negative_count': 0,
                'negative_percentage': 0.0,
                'has_negative': False
            }

    def generate_summary_report(self) -> str:
        """
        生成详细汇总报告
        """
        if not self.analysis_results:
            return "请先执行 analyze() 方法"

        report = []
        report.append("=" * 80)
        report.append("数据质量分析报告")
        report.append("=" * 80)

        for col, result in self.analysis_results.items():
            if 'error' in result:
                report.append(f"\n列名: {col} - 分析错误: {result['error']}")
                continue

            report.append(f"\n列名: {col}")
            report.append(f"数据类型: {result['data_type']}")
            report.append(f"总数据量: {result['total_count']}")

            # 检测类型信息
            if 'detection_type' in result:
                report.append(f"检测类型: {result['detection_type']}")

            # 基础统计
            if 'basic_stats' in result:
                stats = result['basic_stats']
                report.append(f"空值比例: {stats['null_percentage']:.2%}")

                if stats.get('mean') is not None:
                    report.append(f"平均值: {stats['mean']:.4f}")
                    report.append(f"标准差: {stats['std']:.4f}")
                    report.append(f"最小值: {stats['min']:.4f}")
                    report.append(f"最大值: {stats['max']:.4f}")

            # 重复值检测
            if 'duplicate_analysis' in result:
                dup = result['duplicate_analysis']['duplicate_summary']
                report.append(f"唯一值数量: {dup['unique_values_count']}")
                report.append(f"重复率: {dup['duplication_rate']:.2%}")

            # 零值和NaN值
            if 'zero_value_analysis' in result:
                zero = result['zero_value_analysis']
                report.append(f"零值比例: {zero['zero_percentage']:.2%}")
                report.append(f"NaN值比例: {zero['nan_percentage']:.2%}")

            # 一值检测
            if 'one_value_analysis' in result:
                one = result['one_value_analysis']
                report.append(f"一值比例: {one['one_percentage']:.2%}")

            # 唯一值检测
            if 'unique_value_analysis' in result:
                unique = result['unique_value_analysis']
                warning = "⚠️" if unique['homogenization_warning'] else "✓"
                report.append(f"唯一值比例: {unique['unique_percentage']:.2%} {warning}")

            # 负值检测
            if 'negative_value_analysis' in result:
                neg = result['negative_value_analysis']
                if neg['has_negative']:
                    report.append(f"负值比例: {neg['negative_percentage']:.2%} ⚠️")
                else:
                    report.append("负值比例: 0.00% ✓")

            # 恒定值检测结果
            if 'value_frequency' in result:
                constant_segments = result['value_frequency'].get('constant_segments', [])
            elif 'constant_segments' in result:
                constant_segments = result.get('constant_segments', [])
            else:
                constant_segments = []

            if constant_segments:
                report.append(f"恒定值区段数量: {len(constant_segments)} ⚠️")
                for i, segment in enumerate(constant_segments[:3]):  # 只显示前3个最长的区段
                    report.append(f"  区段{i + 1}: 值={segment['value']}, 长度={segment['length']}, "
                                  f"位置[{segment['start_index']}-{segment['end_index']}]")
                if len(constant_segments) > 3:
                    report.append(f"  ... 还有{len(constant_segments) - 3}个区段")
            elif 'detection_type' not in result or result.get('detection_type') in ['all', 'without_constant']:
                report.append("恒定值区段: 无 ✓")

        return "\n".join(report)

    def get_problematic_columns(self, threshold: float = 0.8) -> Dict[str, List[str]]:
        """
        获取有问题的列
        """
        problems = {
            'high_duplication': [],
            'high_null_rate': [],
            'low_uniqueness': [],
            'has_negative': [],
            'high_zero_rate': [],
            'has_constant_segments': []
        }

        for col, result in self.analysis_results.items():
            if 'error' in result:
                continue

            # 检查重复率
            if 'duplicate_analysis' in result:
                dup_rate = result['duplicate_analysis']['duplicate_summary']['duplication_rate']
                if dup_rate > threshold:
                    problems['high_duplication'].append(col)

            # 检查空值率
            if 'basic_stats' in result:
                null_rate = result['basic_stats']['null_percentage']
                if null_rate > threshold:
                    problems['high_null_rate'].append(col)

            # 检查唯一值比例
            if 'unique_value_analysis' in result:
                unique_rate = result['unique_value_analysis']['unique_percentage']
                if unique_rate < (1 - threshold):
                    problems['low_uniqueness'].append(col)

            # 检查负值
            if 'negative_value_analysis' in result:
                has_negative = result['negative_value_analysis']['has_negative']
                if has_negative:
                    problems['has_negative'].append(col)

            # 检查零值比例
            if 'zero_value_analysis' in result:
                zero_rate = result['zero_value_analysis']['zero_percentage']
                if zero_rate > threshold:
                    problems['high_zero_rate'].append(col)

            # 检查恒定值区段
            if 'value_frequency' in result:
                constant_segments = result['value_frequency'].get('constant_segments', [])
                if len(constant_segments) > 0:
                    problems['has_constant_segments'].append(col)
            elif 'constant_segments' in result:
                if len(result['constant_segments']) > 0:
                    problems['has_constant_segments'].append(col)

        return problems

    def save_to_json(self, output_path: str = None, indent: int = 2) -> bool:
        """
        将分析结果保存到JSON文件
        """
        if not self.analysis_results:
            print("没有分析结果可保存，请先执行 analyze() 方法")
            return False

        try:
            if output_path is None:
                base_name = os.path.splitext(self.file_path)[0]
                output_path = f"{base_name}_quality_analysis.json"

            output_data = {
                "analysis_info": {
                    "source_file": self.file_path,
                    "timestamp_col": self.timestamp_col,
                    "feature_columns": self.feature_cols,
                    "analysis_date": datetime.now().isoformat(),
                    "total_rows": len(self.df) if self.df is not None else 0,
                    "analysis_mode": "flexible"
                },
                "results": self.analysis_results
            }

            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=indent, default=str)

            print(f"分析结果已保存到: {output_path}")
            return True

        except Exception as e:
            print(f"保存JSON文件失败: {e}")
            return False
        
# 旧的兼容方法
def analyze_all_columns(self, top_k: int = 10, max_workers: int = None) -> Dict[str, Dict]:
    """
    兼容旧版本的API：分析所有列的所有指标
    """
    return self.analyze(columns="all", detection_type=DetectionType.ALL, top_k=top_k, max_workers=max_workers)

# 将兼容方法添加到类中
GlobalEvaluationAnalyzer.analyze_all_columns = analyze_all_columns

# 示例用法函数
def example_usage_flexible():
    """灵活的示例用法"""
    file_path = "/var/lzzzz/2026年解析的项目/中国石油物资补充的/解析好的数据/B炉控制组1/B炉控制组1-1/B炉控制组1-1/B炉控制组1-1.parquet"

    # 创建分析器
    analyzer = GlobalEvaluationAnalyzer(file_path)

    print("=" * 60)
    print("示例1: 检测指定列的某一个指标")
    print("=" * 60)
    # 检测列"temperature"的零值
    results1 = analyzer.analyze(
        columns="temperature",  # 单个列
        detection_type=DetectionType.ZERO,  # 只检测零值
        top_k=5
    )
    print(f"零值检测结果: {results1}")

    print("\n" + "=" * 60)
    print("示例2: 检测指定列的所有指标")
    print("=" * 60)
    # 检测列"pressure"的所有指标
    results2 = analyzer.analyze(
        columns="pressure",  # 单个列
        detection_type=DetectionType.ALL,  # 所有指标
        top_k=5
    )
    print(f"所有指标检测结果已获取，共分析{len(results2)}列")

    print("\n" + "=" * 60)
    print("示例3: 检测所有列的一个指标")
    print("=" * 60)
    # 检测所有列的唯一值比例
    results3 = analyzer.analyze(
        columns="all",  # 所有列
        detection_type=DetectionType.UNIQUE,  # 只检测唯一值
        top_k=5
    )
    print(f"唯一值检测结果: 共分析{len(results3)}列")

    print("\n" + "=" * 60)
    print("示例4: 检测所有列的所有指标")
    print("=" * 60)
    # 检测所有列的所有指标（默认行为）
    results4 = analyzer.analyze(
        columns="all",  # 所有列
        detection_type=DetectionType.ALL,  # 所有指标
        top_k=5
    )
    print(f"所有指标检测结果: 共分析{len(results4)}列")

    print("\n" + "=" * 60)
    print("示例5: 检测指定列的除恒定值外的所有指标")
    print("=" * 60)
    # 检测列"flow_rate"的所有指标（除恒定值外）
    results5 = analyzer.analyze(
        columns=["flow_rate", "level"],  # 多个列
        detection_type=DetectionType.WITHOUT_CONSTANT,  # 除恒定值外所有指标
        top_k=5
    )
    print(f"除恒定值外所有指标检测结果: 共分析{len(results5)}列")

    print("\n" + "=" * 60)
    print("示例6: 检测所有列的除恒定值外的所有指标")
    print("=" * 60)
    # 检测所有列的所有指标（除恒定值外）
    results6 = analyzer.analyze(
        columns="all",  # 所有列
        detection_type=DetectionType.WITHOUT_CONSTANT,  # 除恒定值外所有指标
        top_k=5
    )
    print(f"所有列除恒定值外检测结果: 共分析{len(results6)}列")

    print("\n" + "=" * 60)
    print("示例7: 使用字符串参数")
    print("=" * 60)
    # 也可以使用字符串参数
    results7 = analyzer.analyze(
        columns=["temperature", "pressure"],
        detection_type="negative",  # 字符串参数
        top_k=3
    )
    print(f"负值检测结果: {results7}")

    # 生成报告
    report = analyzer.generate_summary_report()
    print("\n" + report)

    # 获取问题列
    problems = analyzer.get_problematic_columns(threshold=0.7)
    print("\n问题列汇总:")
    for problem_type, cols in problems.items():
        if cols:
            print(f"{problem_type}: {cols}")

    # 保存结果
    analyzer.save_to_json()

if __name__ == "__main__":
    # 使用新的灵活接口
    example_usage_flexible()