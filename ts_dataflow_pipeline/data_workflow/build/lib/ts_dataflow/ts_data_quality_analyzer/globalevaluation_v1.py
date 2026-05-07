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
import re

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


class TimeColumnDetector:
    """时间列智能检测器"""

    @staticmethod
    def is_likely_timestamp_column(series: pd.Series) -> Tuple[bool, float]:
        """
        判断一个列是否可能是时间戳列
        返回: (是否可能是时间列, 置信度)
        """
        if len(series) == 0:
            return False, 0.0

        confidence = 0.0
        reasons = []

        # 1. 检查列名特征
        col_name = series.name
        time_keywords = ['time', 'date', 'timestamp', 'datetime', 'dt', 'ts',
                         '时间', '日期', '时间戳', '采集时间', '记录时间']

        if any(keyword in str(col_name).lower() for keyword in time_keywords):
            confidence += 0.3
            reasons.append(f"列名包含时间关键词: {col_name}")

        # 2. 检查数据类型
        dtype = series.dtype
        if pd.api.types.is_datetime64_any_dtype(dtype):
            confidence += 0.4
            reasons.append(f"已经是datetime类型")
            return True, confidence

        # 3. 检查数据格式（采样检查）
        sample_size = min(100, len(series))
        sample = series.dropna().head(sample_size)

        if len(sample) == 0:
            return False, 0.0

        # 常见时间格式模式
        time_patterns = [
            # ISO 格式
            r'\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}',
            # 年月日 时分秒
            r'\d{4}[-/]\d{1,2}[-/]\d{1,2}[T\s]\d{1,2}:\d{1,2}:\d{1,2}',
            # 年月日
            r'\d{4}[-/]\d{1,2}[-/]\d{1,2}',
            # 时分秒
            r'\d{1,2}:\d{1,2}:\d{1,2}',
            # 时间戳（数字）
            r'^\d{10,13}$',  # 10位或13位数字
        ]

        pattern_matches = 0
        for value in sample:
            str_value = str(value)
            for pattern in time_patterns:
                if re.match(pattern, str_value):
                    pattern_matches += 1
                    break

        pattern_score = pattern_matches / len(sample)
        if pattern_score > 0.7:
            confidence += pattern_score * 0.3
            reasons.append(f"数据格式符合时间模式 ({pattern_score:.1%})")

        # 4. 检查值唯一性（时间列通常高度唯一或单调递增）
        unique_ratio = series.nunique() / len(series)
        if unique_ratio > 0.8:
            confidence += 0.2
            reasons.append(f"高唯一性 ({unique_ratio:.1%})")

        # 5. 检查是否可以转换为datetime
        try:
            # 尝试将前几个值转换为datetime
            test_samples = sample.head(5)
            for val in test_samples:
                pd.to_datetime(val, errors='raise')
            confidence += 0.2
            reasons.append("可以成功转换为datetime")
        except:
            pass

        # 6. 检查是否是单调递增（时间列特性）
        if len(series) > 2:
            try:
                # 尝试转换为数值或datetime进行比较
                test_series = pd.to_datetime(sample.head(20), errors='coerce').dropna()
                if len(test_series) > 3:
                    diff = test_series.diff().dropna()
                    if (diff > pd.Timedelta(0)).all():
                        confidence += 0.1
                        reasons.append("数据单调递增")
            except:
                pass

        return confidence >= 0.4, confidence

    @staticmethod
    def detect_best_timestamp_column(df: pd.DataFrame,
                                     candidate_columns: List[str] = None) -> Tuple[str, float, List[Dict]]:
        """
        从数据框中检测最佳的时间戳列
        返回: (最佳列名, 置信度, 所有候选列分析结果)
        """
        if candidate_columns is None:
            candidate_columns = df.columns.tolist()

        results = []
        for col in candidate_columns:
            is_time, confidence = TimeColumnDetector.is_likely_timestamp_column(df[col])
            results.append({
                'column': col,
                'is_timestamp': is_time,
                'confidence': confidence,
                'dtype': str(df[col].dtype),
                'unique_ratio': df[col].nunique() / len(df[col])
            })

        # 按置信度排序
        results.sort(key=lambda x: x['confidence'], reverse=True)

        # 选择最佳列（置信度超过0.4）
        best_col = None
        best_confidence = 0.0
        for result in results:
            if result['is_timestamp'] and result['confidence'] > best_confidence:
                best_col = result['column']
                best_confidence = result['confidence']

        # 如果没有检测到时间列，选择第一列作为默认
        if best_col is None and candidate_columns:
            best_col = candidate_columns[0]
            best_confidence = 0.1  # 最低置信度

        return best_col, best_confidence, results


class GlobalEvaluationAnalyzer:
    """
    数据全局质量分析器
    用于检测数据文件的各项质量指标
    """

    def __init__(self,
                 file_path: str,
                 timestamp_col: str = None,
                 auto_detect_timestamp: bool = True,
                 timestamp_patterns: List[str] = None):
        """
        初始化分析器

        Parameters:
        -----------
        file_path : str
            数据文件路径 (CSV 或 Parquet)
        timestamp_col : str, optional
            时间戳列名，如果为None则自动检测
        auto_detect_timestamp : bool
            是否自动检测时间列
        timestamp_patterns : List[str], optional
            自定义时间戳格式模式
        """
        self.file_path = file_path
        self.timestamp_col = timestamp_col
        self.auto_detect_timestamp = auto_detect_timestamp
        self.custom_patterns = timestamp_patterns
        self.df = None
        self.feature_cols = []
        self.analysis_results = {}
        self.timestamp_detection_info = {}  # 存储时间列检测信息

    def _get_file_size_mb(self) -> float:
        """获取文件大小（MB）"""
        if not os.path.exists(self.file_path):
            return 0
        return os.path.getsize(self.file_path) / (1024 * 1024)

    def _read_csv_optimized(self) -> pd.DataFrame:
        """
        智能读取CSV文件，包含编码检测和列类型推断
        """
        file_size_mb = self._get_file_size_mb()

        # 先读取前几行来推断类型
        try:
            # 尝试不同编码
            encodings = ['utf-8', 'gbk', 'utf-8-sig', 'latin1']
            df_sample = None

            for encoding in encodings:
                try:
                    df_sample = pd.read_csv(self.file_path, nrows=100, encoding=encoding)
                    print(f"使用编码 {encoding} 成功读取样本")
                    break
                except UnicodeDecodeError:
                    continue

            if df_sample is None:
                raise ValueError("无法识别文件编码")

            # 推断哪些列可能是时间列
            time_candidates = []
            for col in df_sample.columns:
                # 尝试将样本列转换为时间类型
                try:
                    pd.to_datetime(df_sample[col], errors='raise')
                    time_candidates.append(col)
                except:
                    pass

            # 根据文件大小选择读取策略
            if file_size_mb <= 100:
                print(f"文件大小: {file_size_mb:.2f}MB，完整读取")
                df = pd.read_csv(self.file_path, encoding='utf-8-sig', low_memory=False)
            else:
                print(f"文件大小: {file_size_mb:.2f}MB，使用分块读取")
                chunks = []
                for chunk in pd.read_csv(self.file_path,
                                        chunksize=50000,
                                        encoding='utf-8-sig',
                                        low_memory=False):
                    chunks.append(chunk)
                df = pd.concat(chunks, ignore_index=True)

            return df

        except Exception as e:
            print(f"智能读取CSV失败: {e}")
            # 回退到简单读取
            return pd.read_csv(self.file_path, encoding='utf-8-sig', low_memory=False)

    def _detect_and_convert_timestamp(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        检测并转换时间戳列
        """
        if self.timestamp_col and self.timestamp_col in df.columns:
            print(f"使用指定的时间列: {self.timestamp_col}")
            self.timestamp_detection_info = {
                'method': 'manual_specified',
                'column': self.timestamp_col,
                'confidence': 1.0
            }
            return df

        if not self.auto_detect_timestamp:
            # 如果不自动检测，使用第一列
            self.timestamp_col = df.columns[0]
            self.timestamp_detection_info = {
                'method': 'first_column',
                'column': self.timestamp_col,
                'confidence': 0.1
            }
            print(f"使用第一列作为时间列: {self.timestamp_col}")
            return df

        # 自动检测最佳时间列
        print("开始自动检测时间列...")

        # 方法1：使用智能检测器
        best_col, confidence, all_results = TimeColumnDetector.detect_best_timestamp_column(df)

        # 方法2：如果智能检测器置信度低，尝试推断数据集中哪列更像时间
        if confidence < 0.5:
            # 检查每列的dtype
            datetime_cols = [col for col in df.columns
                           if pd.api.types.is_datetime64_any_dtype(df[col].dtype)]

            if datetime_cols:
                best_col = datetime_cols[0]
                confidence = 0.8
                print(f"找到datetime类型列: {best_col}")

        # 方法3：根据列名模式
        if confidence < 0.4:
            time_patterns = ['time', 'date', 'timestamp', 'datetime', '时间', '日期','appTime','app_time']
            for col in df.columns:
                col_lower = str(col).lower()
                if any(pattern in col_lower for pattern in time_patterns):
                    best_col = col
                    confidence = 0.6
                    print(f"根据列名模式找到时间列: {best_col}")
                    break

        # 如果还是没找到，使用第一列
        if confidence < 0.3:
            best_col = df.columns[0]
            confidence = 0.1
            print(f"使用第一列作为默认时间列: {best_col}")

        self.timestamp_col = best_col
        self.timestamp_detection_info = {
            'method': 'auto_detected',
            'column': best_col,
            'confidence': confidence,
            'all_candidates': all_results,
            'detection_details': {
                'timestamp_candidates': [r for r in all_results if r['is_timestamp']],
                'top_candidates': all_results[:5]
            }
        }

        print(f"自动检测到时间列: {best_col} (置信度: {confidence:.2f})")

        # 尝试将时间列转换为datetime类型
        try:
            original_dtype = str(df[self.timestamp_col].dtype)
            df[self.timestamp_col] = pd.to_datetime(df[self.timestamp_col], errors='coerce')
            print(f"时间列 '{best_col}' 已从 {original_dtype} 转换为 datetime64")

            # 检查转换后的空值比例
            null_ratio = df[self.timestamp_col].isnull().sum() / len(df)
            if null_ratio > 0.1:
                print(f"警告: 时间列有 {null_ratio:.1%} 的值转换失败")
        except Exception as e:
            print(f"时间列转换失败: {e}")

        return df

    def load_data(self) -> bool:
        """
        加载数据文件，智能检测时间列
        """
        try:
            if not os.path.exists(self.file_path):
                raise FileNotFoundError(f"文件不存在: {self.file_path}")

            file_ext = os.path.splitext(self.file_path)[1].lower()

            if file_ext == '.csv':
                self.df = self._read_csv_optimized()
            elif file_ext in ['.parquet', '.pq']:
                self.df = pd.read_parquet(self.file_path, engine='pyarrow')
            else:
                raise ValueError(f"不支持的文件格式: {file_ext}")

            print(f"成功加载数据: {self.file_path}")
            print(f"原始数据形状: {self.df.shape}")
            print(f"原始列名: {list(self.df.columns)}")

            # 检测并处理时间列
            self.df = self._detect_and_convert_timestamp(self.df)

            # 确定特征列（排除时间列）
            self.feature_cols = [col for col in self.df.columns if col != self.timestamp_col]

            if len(self.feature_cols) == 0:
                raise ValueError("未找到特征列")

            print(f"时间戳列: {self.timestamp_col}")
            print(f"特征列数量: {len(self.feature_cols)}")
            # print(f"时间列检测信息: {json.dumps(self.timestamp_detection_info, default=str, indent=2)}")

            # 显示时间列的统计信息
            if self.timestamp_col in self.df.columns:
                time_col = self.df[self.timestamp_col]
                print(f"\n时间列统计信息:")
                print(f"  数据类型: {time_col.dtype}")
                print(f"  非空值数: {time_col.count()} / {len(time_col)}")
                print(f"  时间范围: {time_col.min()} 到 {time_col.max()}")
                print(f"  时间跨度: {time_col.max() - time_col.min()}")

            return True

        except Exception as e:
            print(f"加载数据失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def analyze(self,
                columns: Union[str, List[str]] = "all",
                detection_type: Union[DetectionType, str] = DetectionType.ALL,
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

    def save_to_json(self, output_path: str = None, indent: int = 2, include_timestamp: bool = False) -> bool:
        """
        将分析结果保存到JSON文件
        
        Parameters:
        -----------
        output_path : str, optional
            输出路径，可以是：
            - 完整的文件路径（如："/home/user/results.json"）
            - 文件夹路径（如："/home/user/output/"），会自动生成文件名
            - None，将在原文件同目录下生成文件
        indent : int
            JSON缩进空格数
        include_timestamp : bool
            是否在文件名中包含时间戳
            
        Returns:
        --------
        bool
            保存是否成功
        """
        if not self.analysis_results:
            print("没有分析结果可保存，请先执行 analyze() 方法")
            return False

        try:
            import os
            import json
            from datetime import datetime
            
            # 获取原文件名（不含扩展名）
            if self.file_path:
                base_name = os.path.splitext(os.path.basename(self.file_path))[0]
            else:
                base_name = "analysis"
                
            # 生成文件名
            if include_timestamp:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                default_filename = f"{base_name}_quality_analysis_{timestamp}.json"
            else:
                default_filename = f"{base_name}_quality_analysis.json"
            
            if output_path is None:
                # 如果未指定路径，使用原文件所在目录
                if self.file_path:
                    output_dir = os.path.dirname(self.file_path)
                    output_path = os.path.join(output_dir, default_filename)
                else:
                    output_path = default_filename
                    
            else:
                # 检查output_path是文件路径还是文件夹路径
                if os.path.isdir(output_path) or output_path.endswith('/') or output_path.endswith('\\'):
                    # 如果是文件夹路径，确保文件夹存在
                    os.makedirs(output_path, exist_ok=True)
                    output_path = os.path.join(output_path, default_filename)
                else:
                    # 如果是文件路径，确保父文件夹存在
                    output_dir = os.path.dirname(output_path)
                    if output_dir:
                        os.makedirs(output_dir, exist_ok=True)
                    # 如果用户提供了文件名但没有扩展名，添加.json扩展名
                    if not output_path.lower().endswith('.json'):
                        output_path = output_path + '.json'
            
            # 准备要保存的数据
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

            # 保存文件
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=indent, default=str)

            print(f"分析结果已保存到: {output_path}")
            return True

        except Exception as e:
            print(f"保存JSON文件失败: {e}")
            return False


# 示例用法函数
def example_usage_flexible():
    """灵活的示例用法"""
    file_path = "d:\lz_workfile\缺失值填补测试数据集\B1-05-1号锅炉MFT.parquet"

    # 创建分析器
    analyzer = GlobalEvaluationAnalyzer(file_path)

    # print("=" * 60)
    # print("示例1: 检测指定列的某一个指标")
    # print("=" * 60)
    # # 检测列"temperature"的零值
    # results1 = analyzer.analyze(
    #     columns="temperature",  # 单个列
    #     detection_type=DetectionType.ZERO,  # 只检测零值
    #     top_k=5
    # )
    # print(f"零值检测结果: {results1}")
    #
    # print("\n" + "=" * 60)
    # print("示例2: 检测指定列的所有指标")
    # print("=" * 60)
    # # 检测列"pressure"的所有指标
    # results2 = analyzer.analyze(
    #     columns="pressure",  # 单个列
    #     detection_type=DetectionType.ALL,  # 所有指标
    #     top_k=5
    # )
    # print(f"所有指标检测结果已获取，共分析{len(results2)}列")

    # print("\n" + "=" * 60)
    # print("示例3: 检测所有列的一个指标")
    # print("=" * 60)
    # # 检测所有列的唯一值比例
    # results3 = analyzer.analyze(
    #     columns="all",  # 所有列
    #     detection_type=DetectionType.UNIQUE,  # 只检测唯一值
    #     top_k=5
    # )
    # print(f"唯一值检测结果: 共分析{len(results3)}列")
    #
    # print("\n" + "=" * 60)
    # print("示例4: 检测所有列的所有指标")
    # print("=" * 60)
    # # 检测所有列的所有指标（默认行为）
    # results4 = analyzer.analyze(
    #     columns="all",  # 所有列
    #     detection_type=DetectionType.ALL,  # 所有指标
    #     top_k=5
    # )
    # print(f"所有指标检测结果: 共分析{len(results4)}列")

    # print("\n" + "=" * 60)
    # print("示例5: 检测指定列的除恒定值外的所有指标")
    # print("=" * 60)
    # # 检测列"flow_rate"的所有指标（除恒定值外）
    # results5 = analyzer.analyze(
    #     columns=["flow_rate", "level"],  # 多个列
    #     detection_type=DetectionType.WITHOUT_CONSTANT,  # 除恒定值外所有指标
    #     top_k=5
    # )
    # print(f"除恒定值外所有指标检测结果: 共分析{len(results5)}列")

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

    # print("\n" + "=" * 60)
    # print("示例7: 使用字符串参数")
    # print("=" * 60)
    # # 也可以使用字符串参数
    # results7 = analyzer.analyze(
    #     columns=["temperature", "pressure"],
    #     detection_type="negative",  # 字符串参数
    #     top_k=3
    # )
    # print(f"负值检测结果: {results7}")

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
    # analyzer.save_to_json()
    output_path = r'D:\lz_workfile\全局指标检测结果'
    analyzer.save_to_json(output_path)

# 旧的兼容方法
def analyze_all_columns(self, top_k: int = 10, max_workers: int = None) -> Dict[str, Dict]:
    """
    兼容旧版本的API：分析所有列的所有指标
    """
    return self.analyze(columns="all", detection_type=DetectionType.ALL, top_k=top_k, max_workers=max_workers)

# 将兼容方法添加到类中
GlobalEvaluationAnalyzer.analyze_all_columns = analyze_all_columns

if __name__ == "__main__":
    # 使用新的灵活接口
    example_usage_flexible()