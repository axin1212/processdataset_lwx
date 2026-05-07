import pandas as pd
import os
from collections import defaultdict
import logging
import json
from datetime import datetime
import numpy as np
import traceback
import chardet
from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor
import pyarrow.parquet as pq
from joblib import Parallel, delayed, parallel_backend
import multiprocessing
import time
import sys
import csv


class DataIntegrityChecker:
    """数据完整性检查器（进程池+静态方法+矢量化）"""
    def __init__(self, main_checker):
        self.main = main_checker
        self.logger = main_checker.logger
        self.processed_data = main_checker.processed_data
        self.time_col = main_checker.time_column
        self.target_columns = main_checker.target_columns
        self.sampling_interval = self._get_sampling_interval()
        self.standard_format = "%Y/%m/%d %H:%M:%S"
        self._preprocess_datetime_column()
        self.chunk_size = self._get_optimal_chunk_size()

    def _get_optimal_chunk_size(self):
        """根据数据规模动态计算最佳分块大小（减少内存占用）"""
        total_rows = len(self.processed_data)
        if total_rows < 100000:  # 小数据不拆分
            return total_rows
        # 大数据按内存友好型分块（每块约50MB，假设每行1KB）
        return min(100000, max(10000, total_rows // (multiprocessing.cpu_count() * 4)))

    def _preprocess_datetime_column(self):
        """预处理时间列：转换为datetime类型（使用矢量化优化）"""
        try:
            self.datetime_array = pd.to_datetime(
                self.processed_data[self.time_col],
                format=self.standard_format,
                errors='coerce'
            ).to_numpy()
            self.valid_mask = ~pd.isna(self.datetime_array)  # 提前计算有效掩码（ndarray）
            self.logger.debug(f"时间列[{self.time_col}]预处理完成，转换为datetime数组")
        except Exception as e:
            self.logger.error(f"时间列[{self.time_col}]预处理失败：{str(e)}")
            self.datetime_array = np.array([pd.NaT] * len(self.processed_data))
            self.valid_mask = np.zeros(len(self.processed_data), dtype=bool)

    def _get_valid_timestamps(self):
        """获取排序后的有效时间戳列表（使用numpy加速）"""
        valid_timestamps = self.datetime_array[self.valid_mask]
        valid_timestamps.sort()  # 原地排序，减少内存复制
        self.logger.debug(f"获取有效时间戳 {len(valid_timestamps)} 个")
        return valid_timestamps.tolist()

    def _get_sampling_interval(self):
        """安全获取采样间隔，优先从格式检查器获取"""
        try:
            if (hasattr(self.main, 'format_checker') and 
                self.main.format_checker and 
                hasattr(self.main.format_checker, 'sampling_interval')):
                interval = self.main.format_checker.sampling_interval
                if interval is not None:
                    self.logger.info(f"从格式检查器获取采样间隔：{interval}秒")
                    return interval
            
            if (hasattr(self.main, 'uniqueness_checker') and 
                self.main.uniqueness_checker and 
                hasattr(self.main.uniqueness_checker, 'sampling_interval')):
                interval = self.main.uniqueness_checker.sampling_interval
                if interval is not None:
                    self.logger.info(f"从唯一性检查器获取采样间隔：{interval}秒")
                    return interval
            
            return self._infer_sampling_interval_from_data()
            
        except Exception as e:
            return self._infer_sampling_interval_from_data()

    def _infer_sampling_interval_from_data(self):
        """从数据中推断采样间隔"""
        try:
            datetime_series = pd.to_datetime(
                self.processed_data[self.time_col],
                format=self.standard_format,
                errors='coerce'
            )
            valid_timestamps = datetime_series.dropna().sort_values()
            
            if len(valid_timestamps) < 2:
                self.logger.warning("有效时间戳不足，无法推断采样间隔")
                return None
            
            time_diffs = valid_timestamps.diff().dt.total_seconds().dropna()
            if len(time_diffs) == 0:
                self.logger.warning("无法计算时间差，无法推断采样间隔")
                return None
            
            valid_diffs = time_diffs[(time_diffs > 0) & (time_diffs <= time_diffs.quantile(0.95))]
            if len(valid_diffs) == 0:
                self.logger.warning("无有效时间差，无法推断采样间隔")
                return None
            
            inferred_interval = valid_diffs.median()
            return inferred_interval
            
        except Exception as e:
            return None

    def _detect_missing_periods_for_series(self, series, valid_timestamps):
        """检测单个列的缺失时间段（保持原有逻辑，仅优化循环效率）"""
        if not valid_timestamps:
            self.logger.warning("有效时间戳列表为空，无法检测缺失周期")
            return []
        
        missing_periods = []
        valid_timestamps_sorted = sorted(valid_timestamps)
        
        if self.sampling_interval is None:
            self.sampling_interval = self._get_sampling_interval()
            if self.sampling_interval is None:
                self.logger.warning("无法确定采样间隔，跳过缺失周期检测")
                return []

        interval = self.sampling_interval
        is_missing_series = ~series

        is_missing_np = is_missing_series.to_numpy()
        missing_starts = []
        missing_ends = []

        prev_non_missing = True
        for i in range(len(is_missing_np)):
            current_missing = is_missing_np[i]
            if current_missing and prev_non_missing:
                missing_starts.append(i)
            prev_non_missing = not current_missing

        prev_missing = False
        for i in range(len(is_missing_np)):
            current_missing = is_missing_np[i]
            if not current_missing and prev_missing:
                missing_ends.append(i - 1)
            prev_missing = current_missing

        if is_missing_np[-1]:
            missing_ends.append(len(is_missing_np) - 1)

        for start_idx, end_idx in zip(missing_starts, missing_ends):
            if start_idx < len(valid_timestamps_sorted) and end_idx < len(valid_timestamps_sorted):
                start_time = valid_timestamps_sorted[start_idx]
                end_time = valid_timestamps_sorted[end_idx]
                if start_time <= end_time:
                    missing_periods.append({
                        "start": start_time.strftime(self.standard_format),
                        "end": end_time.strftime(self.standard_format)
                    })

        self.logger.info(f"检测到缺失时间段 {len(missing_periods)} 个")
        return missing_periods

    @staticmethod
    def calculate_single_column_stats_static(col, time_col, processed_data_chunk, standard_format, valid_mask_chunk):
        """静态方法：单列统计（使用预计算的valid_mask，减少重复计算）"""
        total_records = len(processed_data_chunk)
        valid_timestamps = processed_data_chunk[time_col].dropna().sort_values().tolist()

        if col == time_col:
            missing_count = total_records - valid_mask_chunk.sum()
            stats = {
                "column": col,
                "status": "complete" if missing_count == 0 else "incomplete",
                "total_count": total_records,
                "valid_count": total_records - missing_count,
                "missing_count": missing_count,
                "missing_ratio": missing_count / total_records if total_records > 0 else 0.0,
                "missing_periods": {},
                "missing_periods_count": 0
            }
            if stats["valid_count"] > 0 and len(valid_timestamps) >= 2:
                time_series = pd.Series(valid_mask_chunk, index=processed_data_chunk.index).reset_index(drop=True)
                missing_periods = DataIntegrityChecker._detect_missing_periods_for_series_static(
                    time_series, valid_timestamps, standard_format
                )
                stats["missing_periods_count"] = len(missing_periods)
                for idx, period in enumerate(missing_periods, 1):
                    stats["missing_periods"][str(idx)] = [period["start"], period["end"]]
            return col, stats

        if col not in processed_data_chunk.columns:
            stats = {
                "column": col,
                "status": "missing",
                "total_count": total_records,
                "valid_count": 0,
                "missing_count": total_records,
                "missing_ratio": 1.0,
                "missing_periods": {},
                "missing_periods_count": 0
            }
            return col, stats

        col_data = processed_data_chunk[col]
        valid_feature_mask = ~pd.isna(col_data) & valid_mask_chunk
        if col_data.dtype == 'object':
            str_mask = col_data.astype(str).str.strip().isin(['', 'nan', 'null', 'None'])
            valid_feature_mask = valid_feature_mask & ~str_mask

        feature_valid_count = valid_feature_mask.sum()
        feature_missing_count = valid_mask_chunk.sum() - feature_valid_count
        stats = {
            "column": col,
            "status": "complete" if feature_missing_count == 0 else "incomplete",
            "total_count": total_records,
            "valid_count": feature_valid_count,
            "missing_count": feature_missing_count,
            "missing_ratio": feature_missing_count / valid_mask_chunk.sum() if valid_mask_chunk.sum() > 0 else 0.0,
            "missing_periods": {},
            "missing_periods_count": 0
        }

        if len(valid_timestamps) >= 2:
            feature_series = valid_feature_mask[valid_mask_chunk].reset_index(drop=True)
            missing_periods = DataIntegrityChecker._detect_missing_periods_for_series_static(
                feature_series, valid_timestamps, standard_format
            )
            stats["missing_periods_count"] = len(missing_periods)
            for idx, period in enumerate(missing_periods, 1):
                stats["missing_periods"][str(idx)] = [period["start"], period["end"]]

        return col, stats

    @staticmethod
    def _detect_missing_periods_for_series_static(series, valid_timestamps, standard_format):
        """静态方法：缺失时间段检测（供静态列统计调用）"""
        if not valid_timestamps:
            logging.warning("valid_timestamps 为空，无法检测缺失时间段")
            return []
        if len(valid_timestamps) < 2:
            logging.warning("有效时间戳不足2个，无法检测缺失时间段")
            return []
        
        is_missing_series = ~series

        missing_starts = []
        prev_non_missing = True
        for i in range(len(is_missing_series)):
            current_missing = is_missing_series.iloc[i]
            if current_missing and prev_non_missing:
                missing_starts.append(i)
            prev_non_missing = not current_missing

        missing_ends = []
        prev_missing = False
        for i in range(len(is_missing_series)):
            current_missing = is_missing_series.iloc[i]
            if not current_missing and prev_missing:
                missing_ends.append(i - 1)
            prev_missing = current_missing

        if is_missing_series.iloc[-1]:
            missing_ends.append(len(is_missing_series) - 1)

        missing_periods = []
        for start_idx, end_idx in zip(missing_starts, missing_ends):
            start_time = valid_timestamps[start_idx]
            end_time = valid_timestamps[end_idx]
            if start_time < end_time:
                missing_periods.append({
                    "start": start_time.strftime(standard_format),
                    "end": end_time.strftime(standard_format)
                })
        return missing_periods

    def _calculate_column_stats_parallel(self):
        """并行计算列统计 - 混合分块策略"""
        all_columns = [self.time_col] + self.target_columns
        
        if len(all_columns) > 100:  # 列数很多时，按列分块
            return self._parallel_by_columns(all_columns)
        else:  # 列数不多时，按行分块
            return self._parallel_by_rows_optimized()
    
    def _split_columns_into_chunks(self, columns, chunk_size=50):
        """将列列表分块（辅助方法）"""
        return [columns[i:i + chunk_size] for i in range(0, len(columns), chunk_size)]

    def _split_data_into_chunks(self):
        """数据分块（使用动态计算的chunk_size，仅对大数据有效）"""
        total_rows = len(self.processed_data)
        if total_rows <= self.chunk_size:
            return [self.processed_data.copy()]
        
        chunks = []
        for i in range(0, total_rows, self.chunk_size):
            end_idx = min(i + self.chunk_size, total_rows)
            data_chunk = self.processed_data.iloc[i:end_idx].copy()
            valid_mask_chunk = self.valid_mask[i:end_idx].copy()
            data_chunk[self.time_col] = pd.to_datetime(
                data_chunk[self.time_col],
                format=self.standard_format,
                errors='coerce'
            )
            chunks.append((data_chunk, valid_mask_chunk))
        
        self.logger.info(f"数据分块完成：共{len(chunks)}块，每块{self.chunk_size}行")
        return chunks
    
    def _parallel_by_columns(self, all_columns):
        """按列分块并行（优化列数多的情况）"""
        cpu_cores = multiprocessing.cpu_count()
        columns_per_chunk = max(20, len(all_columns) // (cpu_cores * 2))
        
        column_chunks = [all_columns[i:i + columns_per_chunk] 
                        for i in range(0, len(all_columns), columns_per_chunk)]
        
        max_workers = min(cpu_cores, len(column_chunks))
        self.logger.info(f"启用按列并行计算：{max_workers}个进程，处理{len(column_chunks)}个列块（每块{columns_per_chunk}列）")

        tasks = []
        for col_chunk in column_chunks:
            tasks.append((
                col_chunk,
                self.time_col,
                self.processed_data.copy(),
                self.standard_format
            ))

        column_stats = {}
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self.process_column_chunk_static, *task): task for task in tasks}
            
            for idx, future in enumerate(as_completed(futures), 1):
                try:
                    chunk_results = future.result()
                    column_stats.update(chunk_results)
                    
                    if idx % max(1, len(tasks) // 10) == 0:
                        progress = (idx / len(tasks)) * 100
                        self.logger.info(f"按列并行进度：{progress:.1f}%（完成{idx}/{len(tasks)}个列块）")
                        
                except Exception as e:
                    self.logger.error(f"列块处理失败：{str(e)}", exc_info=True)

        return column_stats

    @staticmethod
    def process_column_chunk_static(columns_chunk, time_col, processed_data, standard_format):
        """静态方法：处理一个列块"""
        chunk_stats = {}
        
        for col in columns_chunk:
            col_stats_tuple = DataIntegrityChecker.calculate_single_column_stats_static(
                col, time_col, processed_data, standard_format, ~pd.isna(pd.to_datetime(processed_data[time_col], format=standard_format, errors='coerce'))
            )
            col, col_stats = col_stats_tuple
            chunk_stats[col] = col_stats
            
        return chunk_stats

    def _parallel_by_rows_optimized(self):
        """优化的按行分块并行（仅对大数据启用，减少进程通信开销）"""
        all_columns = [self.time_col] + self.target_columns
        chunks = self._split_data_into_chunks()
        max_workers = min(multiprocessing.cpu_count(), len(chunks))
        self.logger.info(f"启用优化并行计算：{max_workers}个进程，处理{len(chunks)}个块")

        tasks = []
        for data_chunk, valid_mask_chunk in chunks:
            tasks.append((data_chunk, valid_mask_chunk, all_columns, self.time_col, self.standard_format))

        column_stats = defaultdict(lambda: defaultdict(int))
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self.process_data_chunk_static, *task): task for task in tasks}

            total_tasks = len(futures)
            completed_tasks = 0
            for future in as_completed(futures):
                completed_tasks += 1
                try:
                    chunk_results = future.result()
                    for col, stats in chunk_results.items():
                        if col not in column_stats:
                            column_stats[col] = stats.copy()
                            column_stats[col]["total_count"] = 0
                            column_stats[col]["valid_count"] = 0
                            column_stats[col]["missing_count"] = 0
                        column_stats[col]["total_count"] += stats["total_count"]
                        column_stats[col]["valid_count"] += stats["valid_count"]
                        column_stats[col]["missing_count"] += stats["missing_count"]
                        
                        if stats["missing_periods"]:
                            existing_periods = list(column_stats[col]["missing_periods"].values())
                            new_periods = list(stats["missing_periods"].values())
                            combined_periods = existing_periods + new_periods
                            unique_periods = list({f"{p[0]}_{p[1]}": p for p in combined_periods}.values())
                            column_stats[col]["missing_periods"] = {str(i+1): p for i, p in enumerate(unique_periods)}
                            column_stats[col]["missing_periods_count"] = len(unique_periods)

                    if completed_tasks % max(1, total_tasks // 10) == 0:
                        progress = (completed_tasks / total_tasks) * 100
                        self.logger.info(f"并行进度：{progress:.1f}%（完成{completed_tasks}/{total_tasks}个块）")

                except Exception as e:
                    self.logger.error(f"块处理失败：{str(e)}", exc_info=True)

        for col in column_stats:
            if column_stats[col]["missing_count"] == 0:
                column_stats[col]["status"] = "complete"
            else:
                column_stats[col]["status"] = "incomplete"
            if column_stats[col]["total_count"] > 0:
                column_stats[col]["missing_ratio"] = column_stats[col]["missing_count"] / column_stats[col]["total_count"]
            else:
                column_stats[col]["missing_ratio"] = 0.0

        return dict(column_stats)

    @staticmethod
    def process_data_chunk_static(data_chunk, valid_mask_chunk, columns, time_col, standard_format):
        """静态方法：处理一个数据块中的所有列（减少进程间通信）"""
        chunk_results = {}
        for col in columns:
            col, stats = DataIntegrityChecker.calculate_single_column_stats_static(
                col, time_col, data_chunk, standard_format, valid_mask_chunk
            )
            chunk_results[col] = stats
        return chunk_results

    def _calculate_column_stats_optimized_single(self):
        """优化的单进程计算（避免内存问题，检测所有列）"""
        all_columns = [self.time_col] + self.target_columns
        
        self.logger.info(f"开始单进程优化计算 {len(all_columns)} 列（时间列+所有特征列）")
        self.logger.info(f"将检测的列：时间列=[{self.time_col}]，特征列数量={len(self.target_columns)}")
        
        total_records = len(self.processed_data)
        datetime_series = pd.to_datetime(
            self.processed_data[self.time_col],
            format=self.standard_format,
            errors='coerce'
        )
        valid_mask = ~pd.isna(datetime_series)
        valid_timestamps = datetime_series.dropna().sort_values().tolist()
        
        self.logger.info(f"预计算完成：总记录数={total_records}，有效时间戳={len(valid_timestamps)}")

        base_stats = self._calculate_base_stats_batch(all_columns, total_records, valid_mask)
        complete_stats = self._detect_missing_periods_batch(base_stats, all_columns, valid_mask, valid_timestamps)
        
        self.logger.info(f"单进程计算完成：成功处理{len(complete_stats)}列")
        return complete_stats

    def _calculate_base_stats_batch(self, all_columns, total_records, valid_mask):
        """批量计算基础统计信息"""
        stats_dict = {}
        
        for idx, col in enumerate(all_columns, 1):
            if col not in self.processed_data.columns:
                stats_dict[col] = {
                    "column": col,
                    "status": "missing",
                    "total_count": total_records,
                    "valid_count": 0,
                    "missing_count": total_records,
                    "missing_ratio": 1.0,
                    "missing_periods": {},
                    "missing_periods_count": 0
                }
                continue
            
            try:
                valid_feature_mask = ~self.processed_data[col].isna()
                
                if self.processed_data[col].dtype == 'object':
                    str_mask = self.processed_data[col].astype(str).str.strip().isin(['', 'nan', 'null', 'None'])
                    valid_feature_mask = valid_feature_mask & ~str_mask
                
                valid_feature_mask = valid_feature_mask & valid_mask
                feature_valid_count = valid_feature_mask.sum()
                feature_missing_count = valid_mask.sum() - feature_valid_count
                
                missing_ratio = feature_missing_count / valid_mask.sum() if valid_mask.sum() > 0 else 0.0
                
                stats_dict[col] = {
                    "column": col,
                    "status": "complete" if feature_missing_count == 0 else "incomplete",
                    "total_count": total_records,
                    "valid_count": feature_valid_count,
                    "missing_count": feature_missing_count,
                    "missing_ratio": missing_ratio,
                    "missing_periods": {},
                    "missing_periods_count": 0
                }
                
            except Exception as e:
                self.logger.warning(f"特征列 {col} 基础统计异常：{str(e)}")
                valid_feature_mask = ~self.processed_data[col].isna() & valid_mask
                feature_valid_count = valid_feature_mask.sum()
                feature_missing_count = valid_mask.sum() - feature_valid_count
                missing_ratio = feature_missing_count / valid_mask.sum() if valid_mask.sum() > 0 else 0.0
                
                stats_dict[col] = {
                    "column": col,
                    "status": "complete" if feature_missing_count == 0 else "incomplete",
                    "total_count": total_records,
                    "valid_count": feature_valid_count,
                    "missing_count": feature_missing_count,
                    "missing_ratio": missing_ratio,
                    "missing_periods": {},
                    "missing_periods_count": 0
                }
            
            if idx % max(1, len(all_columns) // 20) == 0:
                progress = (idx / len(all_columns)) * 100
                self.logger.info(f"基础统计进度：{progress:.1f}%（完成{idx}/{len(all_columns)}列）")
        
        return stats_dict

    def _detect_missing_periods_batch(self, base_stats, all_columns, valid_mask, valid_timestamps):
        """批量检测缺失时间段"""
        if len(valid_timestamps) < 2:
            self.logger.warning("有效时间戳不足，跳过缺失时间段检测")
            return base_stats
        
        complete_stats = base_stats.copy()
        
        for idx, col in enumerate(all_columns, 1):
            if col not in self.processed_data.columns:
                continue
                
            try:
                valid_feature_mask = ~self.processed_data[col].isna() & valid_mask
                feature_series = valid_feature_mask[valid_mask].reset_index(drop=True)
                missing_periods = self._detect_missing_periods_for_series(feature_series, valid_timestamps)
                
                complete_stats[col]["missing_periods_count"] = len(missing_periods)
                complete_stats[col]["missing_periods"] = {}
                
                for period_idx, period in enumerate(missing_periods, 1):
                    complete_stats[col]["missing_periods"][str(period_idx)] = [period["start"], period["end"]]
                    
            except Exception as e:
                self.logger.warning(f"特征列 {col} 缺失时间段检测失败：{str(e)}")
                complete_stats[col]["missing_periods_count"] = 0
                complete_stats[col]["missing_periods"] = {}
            
            if idx % max(1, len(all_columns) // 20) == 0:
                progress = (idx / len(all_columns)) * 100
                self.logger.info(f"缺失时间段检测进度：{progress:.1f}%（完成{idx}/{len(all_columns)}列）")
        
        return complete_stats

    def _calculate_total_missing_ratio(self, column_stats):
        """计算总体缺失率"""
        total_cells = len(self.processed_data) * (len(self.target_columns) + 1)
        if total_cells == 0:
            self.logger.warning("总单元格数为0，无法计算总体缺失率")
            return 0.0

        total_missing = sum(stats["missing_count"] for stats in column_stats.values())
        total_ratio = total_missing / total_cells
        self.logger.info(f"总体缺失率计算完成：{total_ratio:.6f}（{total_missing}/{total_cells}）")
        return total_ratio

    def _print_console_report(self, result):
        """控制台打印完整报告"""
        sys.stdout.flush()
        print("\n" + "=" * 80)
        print("数据完整性检测报告".center(80))
        print("=" * 80 + "\n")

        print(f" 总体检测状态：{result['status'].upper()}")
        print(f" 总体缺失率：{result['总体缺失率']:.6f}（{result['总体缺失率'] * 100:.2f}%）")
        print(f" 检测列数：时间列1个 + 特征列{len(self.target_columns)}个 = 共{len(self.target_columns) + 1}个列\n")

        if self.time_col in result["columns"]:
            time_stats = result["columns"][self.time_col]
            print("【时间列详情】")
            print(f"   列名：{time_stats['column']}")
            print(f"   状态：{time_stats['status'].upper()}")
            print(f"   总记录数：{time_stats['total_count']}")
            print(f"   有效记录数：{time_stats['valid_count']}")
            print(f"   缺失记录数：{time_stats['missing_count']}")
            print(f"   缺失比例：{time_stats['missing_ratio']:.6f}（{time_stats['missing_ratio'] * 100:.2f}%）")
            print(f"   缺失段数：{time_stats['missing_periods_count']}")
            if time_stats['missing_periods']:
                print("   缺失时间段：")
                for idx, (start, end) in time_stats['missing_periods'].items():
                    print(f"     时间段{idx}：{start} ~ {end}")
        else:
            print("   缺失时间段：无\n")

        if self.target_columns:
            print(" 【特征列详情】")
            for col in self.target_columns:
                if col not in result["columns"]:
                    continue
                feat_stats = result["columns"][col]
                print(f"\n    列名：{feat_stats['column']}")
                print(f"      状态：{feat_stats['status'].upper()}")
                print(f"      总记录数：{feat_stats['total_count']}")
                print(f"      有效记录数：{feat_stats['valid_count']}")
                print(f"      缺失记录数：{feat_stats['missing_count']}")
                print(f"      缺失比例：{feat_stats['missing_ratio']:.6f}（{feat_stats['missing_ratio'] * 100:.2f}%）")
                print(f"      缺失段数：{feat_stats['missing_periods_count']}")
                if feat_stats['missing_periods']:
                    print("      缺失时间段：")
                    for idx, (start, end) in feat_stats['missing_periods'].items():
                        print(f"        时间段{idx}：{start} ~ {end}")
                else:
                    print("      缺失时间段：无")

        print("\n" + "=" * 80)
        print("✅ 完整性检测报告打印完成".center(80))
        print("=" * 80 + "\n")
        sys.stdout.flush()

    def run_check(self):
        """完整性检测主入口"""
        result = {
            "status": "complete",
            "总体缺失率": 0.0,
            "columns": {},
            "message": "完整性检测执行完成"
        }

        try:
            if self.time_col not in self.processed_data.columns:
                result["status"] = "error"
                result["message"] = f"时间列[{self.time_col}]不存在，检测失败"
                self.logger.error(result["message"])
                self._print_console_report(result)
                return result

            total_rows = len(self.processed_data)
            total_columns = len(self.target_columns) + 1
            parallel_threshold = 100000
            self.logger.info(f"数据总行数: {total_rows}，并行计算阈值: {parallel_threshold}")

            self.logger.info("开始计算各列缺失统计和时间段")
            if total_rows > 500000 or (total_rows > 100000 and total_columns > 50):
                self.logger.info(f"超大数据规模({total_rows}行 × {total_columns}列)，启用高效并行模式")
                column_stats = self._parallel_by_rows_optimized()
            elif total_rows >= parallel_threshold and len(self.target_columns) > 1:
                self.logger.info("数据量较大，启用常规并行计算模式")
                column_stats = self._calculate_column_stats_parallel()
            else:
                self.logger.info("数据量较小，使用单进程计算模式")
                column_stats = self._calculate_column_stats_optimized_single()
                
            result["columns"] = column_stats

            self.logger.info("开始计算总体缺失率")
            total_ratio = self._calculate_total_missing_ratio(column_stats)
            result["总体缺失率"] = total_ratio

            if any(stats["status"] in ["incomplete", "missing"] for stats in column_stats.values()):
                result["status"] = "incomplete"
                result["message"] = "完整性检测完成，存在缺失数据"
            else:
                result["message"] = "完整性检测完成，无缺失数据"

            self.logger.info("开始打印控制台检测报告")
            self._print_console_report(result)

            if 'datetime' in self.processed_data.columns:
                self.processed_data.drop(columns='datetime', inplace=True)

            self.logger.info(f"完整性检测最终结果：状态={result['status']}，总体缺失率={result['总体缺失率']:.6f}")
            return result

        except Exception as e:
            error_msg = f"完整性检测异常：{str(e)}"
            result["status"] = "error"
            result["message"] = error_msg
            self.logger.error(error_msg, exc_info=True)
            self._print_console_report(result)
            return result
