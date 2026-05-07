import pandas as pd
import json
from typing import Callable, List, Tuple, Dict, Any, Optional, Union
import numpy as np
from collections import Counter
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from ts_dataflow.ts_data_process.method import linear_interpolation, mean_fill, backward_fill, knn_impute, forward_fill


class TimeSeriesGapFiller:
    def __init__(self, time_column: str):
        """
        初始化时间序列空缺填充器

        Args:
            time_column: 时间列的名称
        """
        self.time_column = time_column
        # 定义所有可用的插值方法
        self.available_methods = {
            "linear_interpolation": linear_interpolation,
            "mean_fill": mean_fill,
            "backward_fill": backward_fill,
            "forward_fill": forward_fill,
            "knn_impute": knn_impute
        }

    def load_json_data(self, json_file_path: str) -> dict:
        """
        从JSON文件路径加载数据

        Args:
            json_file_path: JSON文件路径

        Returns:
            JSON数据字典
        """
        try:
            with open(json_file_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            return json_data
        except FileNotFoundError:
            raise FileNotFoundError(f"JSON文件未找到: {json_file_path}")
        except json.JSONDecodeError:
            raise ValueError(f"JSON文件格式错误: {json_file_path}")
        except Exception as e:
            raise RuntimeError(f"加载JSON文件时出错: {str(e)}")

    def extract_gaps_from_json_data(self, json_data: dict, target_columns: Optional[List[str]] = None) -> Dict[
        str, List[Tuple[pd.Timestamp, pd.Timestamp]]]:
        """
        从已加载的JSON数据中提取空缺时间段

        Args:
            json_data: 已加载的JSON数据字典
            target_columns: 指定要处理的列，如果为None则处理所有有缺失的列

        Returns:
            字典，键为列名，值为该列的空缺时间段列表
        """
        # 检查JSON结构
        if "完整性检测结果" not in json_data:
            raise ValueError("JSON数据格式不正确，缺少'完整性检测结果'字段")

        integrity_result = json_data["完整性检测结果"]
        normalized_result = json_data["规范性检测结果"]
        if "采样时间间隔（推断）" not in normalized_result:
            raise ValueError("JSON数据格式不正确，缺少'采样时间间隔（推断）'字段")

        sampling_info = normalized_result["采样时间间隔（推断）"]

        if "采样间隔(秒)" not in sampling_info:
            raise ValueError("JSON数据格式不正确，缺少'采样间隔(秒)'字段")

        sampling_interval = sampling_info["采样间隔(秒)"]
        freq_str = f'{sampling_interval}S'

        gaps_dict = {}

        # 遍历所有列
        for column_name, column_data in integrity_result.get("columns", {}).items():
            # 跳过时间列
            if column_name == self.time_column:
                continue

            # 如果指定了目标列，只处理这些列
            if target_columns is not None and column_name not in target_columns:
                continue

            # 检查是否有缺失时间段
            missing_periods = column_data.get("missing_periods", {})

            # 如果有空缺段，添加到字典中
            if missing_periods:
                gaps = []
                for patch_id, time_range in missing_periods.items():
                    if isinstance(time_range, list) and len(time_range) == 2:
                        start_time = pd.to_datetime(time_range[0])
                        end_time = pd.to_datetime(time_range[1])
                        gaps.append((start_time, end_time))

                if gaps:
                    gaps_dict[column_name] = gaps

        return gaps_dict, freq_str

    def _calculate_gap_length(self, gap: Tuple, freq: str) -> int:
        """
        计算空缺段的长度（数据点数量）

        Args:
            gap: 空缺时间段 (start_time, end_time)
            freq: 时间频率

        Returns:
            空缺段的数据点数量
        """
        start_time, end_time = gap
        gap_times = pd.date_range(start=start_time, end=end_time, freq=freq)
        return len(gap_times)

    def _extract_gap_context(self, df: pd.DataFrame, gap: Tuple, buffer_multiplier: int = 5,
                             max_buffer_points: int = 200) -> pd.DataFrame:
        """
        提取空缺段前后的上下文数据，提取数量为空缺段长度的指定倍数和最大值的较大者

        Args:
            df: 原始数据框
            gap: 空缺时间段 (start_time, end_time)
            buffer_multiplier: 上下文数据点数量相对于空缺段长度的倍数
            max_buffer_points: 上下文数据点的最大数量

        Returns:
            包含上下文数据的DataFrame
        """
        start_time, end_time = gap

        # 计算空缺段长度
        gap_length = self._calculate_gap_length(gap, self.freq)

        # 计算需要提取的上下文数据点数量 - 取两者中的较大值
        buffer_points = max(gap_length * buffer_multiplier, max_buffer_points)

        print(f"空缺段长度: {gap_length}, 提取上下文数据点: {buffer_points}")

        # 提取空缺段前后的数据
        before_gap = df[df[self.time_column] < start_time].tail(buffer_points)
        after_gap = df[df[self.time_column] > end_time].head(buffer_points)

        return pd.concat([before_gap, after_gap])

    def _create_gap_time_index(self, gap: Tuple) -> pd.DatetimeIndex:
        """
        为空缺段创建时间索引

        Args:
            gap: 空缺时间段 (start_time, end_time)

        Returns:
            空缺段时间索引
        """
        start_time, end_time = gap
        return pd.date_range(start=start_time, end=end_time, freq=self.freq)

    def fill_gaps_single_method(self,
                                df: pd.DataFrame,
                                json_file_path: str,
                                method: str,
                                target_columns: Optional[List[str]] = None,
                                buffer_multiplier: int = 5,
                                max_buffer_points: int = 200,
                                max_gap_length: Optional[int] = None) -> pd.DataFrame:
        """
        使用单一方法填充空缺时间段

        Args:
            df: 原始数据框，必须包含时间列
            json_file_path: 包含空缺时间段的JSON文件路径
            method: 插值方法名称
            target_columns: 要处理的列列表，如果为None则处理所有有缺失的列
            buffer_multiplier: 上下文数据点数量相对于空缺段长度的倍数
            max_buffer_points: 上下文数据点的最大数量
            max_gap_length: 最大允许处理的空缺段长度（数据点数量），超过此长度的空缺段将被跳过

        Returns:
            填充后的完整数据框
        """
        # 确保时间列是datetime类型并排序
        df = df.copy()
        df[self.time_column] = pd.to_datetime(df[self.time_column])
        df = df.sort_values(self.time_column).reset_index(drop=True)

        # 加载JSON数据
        json_data = self.load_json_data(json_file_path)

        # 加载空缺段信息
        gaps_dict, freq = self.extract_gaps_from_json_data(json_data, target_columns)
        self.freq = freq
        print(f"使用频率: {freq}")

        if not gaps_dict:
            print("警告: 没有找到需要填充的空缺段")
            return df

        print(f"将处理以下列的空缺段: {list(gaps_dict.keys())}")

        # 创建完整的时间序列（包含原始数据和空缺段）
        filled_df = df.copy()

        # 为每个列处理其空缺段
        for column, gaps in gaps_dict.items():
            print(f"处理列 '{column}' 的空缺段，共 {len(gaps)} 个")

            for i, gap in enumerate(gaps):
                start_time, end_time = gap

                # 计算空缺段长度
                gap_length = self._calculate_gap_length(gap, self.freq)

                # 检查空缺段是否超过最大允许长度
                if max_gap_length is not None and gap_length > max_gap_length:
                    print(f"跳过空缺段 {start_time} 到 {end_time} (长度: {gap_length} > 阈值: {max_gap_length})")
                    continue

                # 提取空缺段附近的上下文数据
                gap_context = self._extract_gap_context(df, gap, buffer_multiplier, max_buffer_points)

                if len(gap_context) == 0:
                    print(f"警告: 空缺段 {start_time} 到 {end_time} 附近没有足够的数据进行插补")
                    continue

                # 生成需要插补的时间点
                gap_times = self._create_gap_time_index(gap)

                # 使用指定的插补方法进行插补
                if method in self.available_methods:
                    interpolated_values = self.available_methods[method](
                        gap_context=gap_context,
                        gap_range=(start_time, end_time),
                        time_index=gap_times,
                        column=column
                    )
                else:
                    raise ValueError(f"未知的插值方法: {method}")

                # 创建插补数据的数据框
                interpolated_df = pd.DataFrame({
                    self.time_column: gap_times,
                    column: interpolated_values
                })

                # 将插补数据合并到原始数据中
                filled_df = pd.concat([filled_df, interpolated_df], ignore_index=True)
                print(f"已填充空缺段 {i + 1}/{len(gaps)}: {start_time} 到 {end_time} (长度: {gap_length})")

        # 重新排序并去重（确保没有重复的时间点）
        # 添加一个辅助列来标记记录是否有空值
        filled_df['has_null'] = filled_df.isnull().any(axis=1)
        # 先按时间戳排序，然后按是否有空值排序（False在前，即有值的在前）
        filled_df = filled_df.sort_values([self.time_column, 'has_null'], ascending=[True, True]).reset_index(drop=True)
        # 去重，保留第一条（即有值的记录）
        filled_df = filled_df.drop_duplicates(subset=[self.time_column], keep='first')
        # 删除辅助列
        filled_df = filled_df.drop('has_null', axis=1)

        return filled_df

    def fill_gaps_all_methods(self,
                              df: pd.DataFrame,
                              json_file_path: str,
                              methods: Optional[List[str]] = None,
                              target_columns: Optional[List[str]] = None,
                              buffer_multiplier: int = 5,
                              max_buffer_points: int = 200,
                              max_gap_length: Optional[int] = None) -> Dict[str, pd.DataFrame]:
        """
        使用所有插值方法填充空缺时间段，返回每个方法的结果

        Args:
            df: 原始数据框，必须包含时间列
            json_file_path: 包含空缺时间段的JSON文件路径
            methods: 要使用的插值方法列表，如果为None则使用所有可用方法
            target_columns: 要处理的列列表，如果为None则处理所有有缺失的列
            buffer_multiplier: 上下文数据点数量相对于空缺段长度的倍数
            max_buffer_points: 上下文数据点的最大数量
            max_gap_length: 最大允许处理的空缺段长度（数据点数量），超过此长度的空缺段将被跳过

        Returns:
            字典，键为方法名，值为填充后的数据框
        """
        if methods is None:
            methods = list(self.available_methods.keys())

        # 验证方法名称
        for method in methods:
            if method not in self.available_methods:
                raise ValueError(f"未知的插值方法: {method}")

        results = {}

        print(f"开始使用以下方法进行空缺填充: {methods}")

        for method in methods:
            print(f"\n=== 使用 {method} 方法进行填充 ===")
            try:
                filled_df = self.fill_gaps_single_method(
                    df=df,
                    json_file_path=json_file_path,
                    method=method,
                    target_columns=target_columns,
                    buffer_multiplier=buffer_multiplier,
                    max_buffer_points=max_buffer_points,
                    max_gap_length=max_gap_length
                )
                results[method] = filled_df
                print(f"=== {method} 方法填充完成 ===\n")
            except Exception as e:
                print(f"使用 {method} 方法时出错: {str(e)}")
                results[method] = None

        return results

    def compare_methods(self, results: Dict[str, pd.DataFrame], original_df: pd.DataFrame,
                        save_path: Optional[str] = None) -> pd.DataFrame:
        """
        比较不同方法的填充结果

        Args:
            results: fill_gaps_all_methods返回的结果字典
            original_df: 原始数据框（包含缺失值）
            save_path: 比较结果保存路径，如果为None则不保存

        Returns:
            包含比较结果的DataFrame
        """
        comparison_data = []

        for method, filled_df in results.items():
            if filled_df is None:
                continue

            # 计算填充的数据点数量
            original_missing = original_df.isnull().sum().sum()
            filled_missing = filled_df.isnull().sum().sum()
            filled_count = original_missing - filled_missing

            # 计算数据完整性提升百分比
            original_completeness = (1 - original_missing / (original_df.shape[0] * original_df.shape[1])) * 100
            filled_completeness = (1 - filled_missing / (filled_df.shape[0] * filled_df.shape[1])) * 100
            improvement = filled_completeness - original_completeness

            comparison_data.append({
                'method': method,
                'original_missing': original_missing,
                'filled_count': filled_count,
                'remaining_missing': filled_missing,
                'original_completeness': round(original_completeness, 2),
                'filled_completeness': round(filled_completeness, 2),
                'improvement': round(improvement, 2)
            })

        comparison_df = pd.DataFrame(comparison_data)

        # 如果有提供保存路径，则保存比较结果
        if save_path:
            comparison_df.to_csv(save_path, index=False)
            print(f"比较结果已保存到: {save_path}")

        return comparison_df

    def save_all_results(self, results: Dict[str, pd.DataFrame], output_dir: str):
        """
        保存所有方法的填充结果

        Args:
            results: fill_gaps_all_methods返回的结果字典
            output_dir: 输出目录路径
        """
        import os

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        for method, df in results.items():
            if df is not None:
                output_file = os.path.join(output_dir, f"filled_data_{method}.csv")
                df.to_csv(output_file, index=False)
                print(f"{method} 方法的结果已保存到: {output_file}")

    def save_filled_data(self, filled_df: pd.DataFrame, output_file: str):
        """
        保存填充后的数据

        Args:
            filled_df: 填充后的数据框
            output_file: 输出文件路径
        """
        filled_df.to_csv(output_file, index=False)
        print(f"填充后的数据已保存到: {output_file}")


# 示例使用方式
if __name__ == "__main__":
    # 假设的时间列名
    time_column = '时间'

    # 创建填充器
    filler = TimeSeriesGapFiller(time_column=time_column)

    # 示例数据
    # original_df = pd.read_csv("/home/xiatianhao/fill_result/data/100w_0.1_false.csv")
    original_df = pd.read_parquet(r"d:\lz_workfile\缺失值填补测试数据集\B1-05-1号锅炉MFT.parquet")
    # 使用所有方法进行填充
    results = filler.fill_gaps_all_methods(
        df=original_df,
        json_file_path=r"d:\lz_workfile\缺失值填补测试数据集\B1-05-1号锅炉MFT_质量检测报告.json",  # 改为文件路径
        methods=None,  # 使用所有可用方法
        max_gap_length=10000,
    )

    # 比较不同方法的结果
    comparison_df = filler.compare_methods(results, original_df,save_path=r"D:\lz_workfile\缺失值填补测试数据集\comparison_results.csv")
    print("方法比较结果:")
    print(comparison_df)

    # 保存所有结果
    filler.save_all_results(results, r"D:\lz_workfile\缺失值填补测试数据集")

    # 也可以单独使用某个方法
    # linear_result = filler.fill_gaps_single_method(
    #     df=original_df,
    #     json_file_path="/home/xiatianhao/output_file/检测结果_20251020_103308.json",  # 改为文件路径
    #     method='linear_interpolation',
    #     max_gap_length=50,
    # )
    # filler.save_filled_data(linear_result, "/home/xiatianhao/linear_filled.csv")
