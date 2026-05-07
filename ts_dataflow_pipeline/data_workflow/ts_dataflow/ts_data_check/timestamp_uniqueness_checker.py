import pandas as pd
import numpy as np
import chardet
from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor
import pyarrow.parquet as pq
from joblib import Parallel, delayed, parallel_backend
import multiprocessing
import traceback
from collections import defaultdict
import gc

class TimestampUniquenessChecker:
    """时间戳唯一性检查器（数据量较大时：进程池+矢量化）"""

    def __init__(self, main_checker):
        self.main = main_checker
        self.logger = main_checker.logger
        self.data = main_checker.processed_data
        self.time_column = main_checker.time_column
        self.feature_columns = main_checker.feature_columns
        # 初始化统计信息
        self.process_stats = {
            "total_duplicate_timestamps": 0,
            "total_duplicate_groups": 0,
            "case1_removed": 0,  # 完全重复
            "case2_removed": 0,  # 含空值
            "case3_count": 0,  # 特征值差异
            "case3_details": {}
        }
        self.duplicate_details = []  # 记录重复处理细节

    def _format_timestamp(self, timestamp):
        """统一格式化时间戳"""
        if pd.isna(timestamp):
            return "Invalid Timestamp (NaT)"
        if isinstance(timestamp, np.datetime64):
            timestamp = pd.Timestamp(timestamp).to_pydatetime()
        return timestamp.strftime('%Y-%m-%d %H:%M:%S')

    def _process_duplicate_group(self, timestamp, group):
        """处理单个重复时间戳组"""
        timestamp_str = self._format_timestamp(timestamp)
        group_size = len(group)
        original_indices = group.index.tolist()
        self.logger.info(f"\n处理时间戳: {timestamp_str}，共 {group_size} 条重复记录（原始索引：{original_indices}）")

        # 记录重复组基础信息
        group_detail = {
            "时间戳": timestamp_str,
            "原始记录数": group_size,
            "原始索引": original_indices,
            "处理情况": [],
            "保留索引": None,
            "删除索引": []
        }
        try:
            # 情况1：完全重复（特征列均相同）
            feature_duplicates = group.duplicated(subset=self.main.target_columns, keep='first')
            exact_duplicates = feature_duplicates.sum()
        except Exception as e:
            self.logger.warning(f"内置重复检测失败，使用安全比较：{str(e)}")
            # 降级处理：手动比较
            exact_duplicates = 0
            feature_duplicates = pd.Series([False] * len(group), index=group.index)

            first_row = group.iloc[0]
            for i in range(1, len(group)):
                if self._safe_row_compare(first_row, group.iloc[i]):
                    feature_duplicates.iloc[i] = True
                    exact_duplicates += 1

        if exact_duplicates > 0:
            self.process_stats["case1_removed"] += exact_duplicates
            removed_indices = group[feature_duplicates].index.tolist()
            group_detail["处理情况"].append(f"情况1：完全重复，删除 {exact_duplicates} 条（索引：{removed_indices}）")
            group_detail["删除索引"].extend(removed_indices)
            group = group[~feature_duplicates]
            group_size = len(group)
            if group_size == 1:
                group_detail["保留索引"] = group.index.tolist()[0]
                self.duplicate_details.append(group_detail)
                self.logger.info(
                    f"  情况1：发现 {exact_duplicates} 条完全重复记录，保留第一条（索引：{group_detail['保留索引']}）")
                return group

        # try:
        #     # 情况2：含空值的记录
        #     # has_nulls = group[self.main.target_columns].isna().any(axis=1)
        #     has_nulls = group[self.main.target_columns].isna().all(axis=1)
        #     # 额外检查字符串空值
        #     for idx, row in group.iterrows():
        #         for col in self.main.target_columns:
        #             val = row[col]
        #             if isinstance(val, str) and val.strip() in ['', 'nan', 'null', 'None']:
        #                 has_nulls.loc[idx] = True
        #                 break

        #     null_count = has_nulls.sum()
        # except Exception as e:
        #     self.logger.warning(f"空值检测异常：{str(e)}")
        #     null_count = 0
        #     has_nulls = pd.Series([False] * len(group), index=group.index)

        try:
            # 情况2：整行特征值全为空（严格定义）
            def is_all_null_row(row):
                for col in self.main.target_columns:
                    val = row[col]
                    # NaN / None
                    if pd.isna(val):
                        continue
                    # 字符串形式的空值
                    if isinstance(val, str) and val.strip().lower() in ['', 'nan', 'null', 'none']:
                        continue
                    # 只要有一个“有效值”，就不是全空行
                    return False
                return True

            has_all_nulls = group.apply(is_all_null_row, axis=1)
            null_count = has_all_nulls.sum()

        except Exception as e:
            self.logger.warning(f"全空行检测异常：{str(e)}")
            null_count = 0
            has_all_nulls = pd.Series([False] * len(group), index=group.index)

        if null_count > 0 and group_size > 1:
            non_null_group = group[~has_all_nulls]
            if len(non_null_group) > 0:
                self.process_stats["case2_removed"] += null_count
                removed_indices = group[has_all_nulls].index.tolist()
                group_detail["处理情况"].append(f"情况2：含空值，删除 {null_count} 条（索引：{removed_indices}）")
                group_detail["删除索引"].extend(removed_indices)
                keep_index = non_null_group.index.tolist()[0]
                group_detail["保留索引"] = keep_index
                self.duplicate_details.append(group_detail)
                self.logger.info(f"  情况2：发现 {null_count} 条含全空值记录，保留非空记录（索引：{keep_index}）")
                return non_null_group.iloc[[0]]
            else:
                # 所有记录均含全空值，保留第一条
                keep_index = group.index.tolist()[0]
                removed_indices = group.index.tolist()[1:]
                group_detail["处理情况"].append(f"情况2：所有记录均含全空值，保留第一条（索引：{keep_index}）")
                group_detail["保留索引"] = keep_index
                group_detail["删除索引"].extend(removed_indices)
                self.duplicate_details.append(group_detail)
                self.logger.info(f"  情况2：所有记录均含全空值，保留第一条（索引：{keep_index}）")
                return group.iloc[[0]]

        # 情况3：特征值不完全相同
        if group_size > 1:
            self.process_stats["case3_count"] += 1
            first_row = group.iloc[0]
            first_index = first_row.name
            diff_records = []

            for i, (idx, row) in enumerate(group.iterrows(), 1):
                diff_cols = []
                for col in self.main.target_columns:
                    val1 = row[col]
                    val2 = first_row[col]

                    # 安全的混合类型比较
                    if not self._safe_value_compare(val1, val2):
                        diff_cols.append(col)

                if not diff_cols:
                    diff_records.append(f"记录 {i}（索引 {idx}）：与第一条完全相同")
                else:
                    diff_records.append(f"记录 {i}（索引 {idx}）：差异列：{', '.join(diff_cols)}")

            # 保留所有数据，不删除
            keep_index = first_index
            group_detail["处理情况"].append(f"情况3：特征值差异，保留所有重复数据（共{group_size}条），需人工核查")
            group_detail["处理情况"].extend(diff_records)
            # 记录所有重复数据的索引
            group_detail["保留索引"] = group.index.tolist()  # 所有索引均保留
            group_detail["删除索引"] = []  # 不删除任何数据
            self.duplicate_details.append(group_detail)
            self.logger.info(f"  情况3：时间戳 {timestamp_str} 重复但特征值不完全相同")
            for rec in diff_records:
                self.logger.info(f"    {rec}")
            self.logger.info(f"  情况3汇总：保留所有{group_size}条数据，等待人工核查")
            return group

        # 无重复（理论上不会走到这里）
        group_detail["保留索引"] = group.index.tolist()[0]
        self.duplicate_details.append(group_detail)
        return group

    def _safe_row_compare(self, row1, row2):
        """安全比较两行数据是否相等"""
        for col in self.main.target_columns:
            val1 = row1[col]
            val2 = row2[col]

            if not self._safe_value_compare(val1, val2):
                return False
        return True

    def _safe_value_compare(self, val1, val2):
        """安全比较两个值是否相等，支持混合类型"""
        # 处理空值
        if pd.isna(val1) and pd.isna(val2):
            return True
        if pd.isna(val1) or pd.isna(val2):
            return False

        # 统一转换为字符串比较
        try:
            str_val1 = str(val1).strip().lower()
            str_val2 = str(val2).strip().lower()
            return str_val1 == str_val2
        except Exception:
            return False

    def _split_data_into_chunks(self, data, chunk_size=50000):
        """将数据拆分为多个块（用于并行处理）"""
        chunks = []
        total_rows = len(self.data)  # 这里应该使用修复后的数据
        # 手动切片，确保每个块包含完整数据和索引
        for i in range(0, total_rows, chunk_size):
            # 使用iloc确保按位置切片，避免索引混乱
            chunk = self.data.iloc[i:i + chunk_size].copy()  # 这里应该使用修复后的数据
            chunks.append(chunk)
        self.logger.info(f"数据分块完成：共{len(chunks)}块，每块最大{chunk_size}行")
        return chunks

    @staticmethod
    def process_chunk(chunk, time_column):
        """
        静态方法：单块检测重复时间戳
        返回：块内重复时间戳的索引列表
        """
        # 矢量化检测块内重复
        chunk_duplicate_mask = chunk.duplicated(subset=[time_column], keep=False)
        # 返回重复记录的原始索引（确保与全量数据索引对齐）
        return chunk[chunk_duplicate_mask].index.tolist()

    def _parallel_detect_duplicates(self, data):
        """并行检测重复时间戳（进程池+静态方法）"""
        # 1. 数据分块（与时间规范性检测统一逻辑）
        chunks = self._split_data_into_chunks(data, chunk_size=50000)
        max_workers = min(
            16,
            multiprocessing.cpu_count(),  # CPU核心数
            len(chunks),                  # 数据块数量                
            max(1, multiprocessing.cpu_count() // 2)  # 不超过CPU核心数的一半
        )  # 匹配CPU核心数，避免资源浪费
        self.logger.info(f"并行检测重复时间戳：{max_workers}个进程，处理{len(chunks)}个块")

        # 2. 进程池执行（使用静态方法避免Pickle错误）
        all_duplicate_indices = []
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # 提交任务：传递静态方法+必要参数
            futures = {
                executor.submit(
                    self.process_chunk,  # 静态方法，可序列化
                    chunk,
                    self.time_column  # 显式传递时间列名，不依赖self
                ): idx for idx, chunk in enumerate(chunks)
            }

            # 跟踪进度+收集结果
            for future in as_completed(futures):
                chunk_idx = futures[future]
                try:
                    chunk_duplicates = future.result()
                    all_duplicate_indices.extend(chunk_duplicates)
                    # 每完成10%块打印进度
                    if (chunk_idx + 1) % max(1, len(chunks) // 10) == 0:
                        progress = (chunk_idx + 1) / len(chunks) * 100
                        self.logger.info(f"重复检测进度：{progress:.1f}%（完成{chunk_idx + 1}/{len(chunks)}个块）")
                except Exception as e:
                    self.logger.error(f"第{chunk_idx}个块重复检测失败：{str(e)}", exc_info=True)

        # 3. 生成全量重复掩码
        duplicate_mask = data.index.isin(all_duplicate_indices)
        self.logger.info(f"并行检测完成：共检测到{duplicate_mask.sum()}条重复记录")
        return duplicate_mask

    def run_check(self):
        """运行时间戳唯一性检测"""
        result = {}
        try:
            # 初始内存清理
            gc.collect()

            # 1. 基础校验
            if self.time_column not in self.data.columns:
                result["检测结论"] = f"失败：时间列 {self.time_column} 不存在"
                return result

            # 2. 转换时间列为datetime
            self.main.processed_data[self.time_column] = pd.to_datetime(
                self.main.processed_data[self.time_column], errors="coerce"
            )
            data = self.main.processed_data
            result["原始数据量"] = len(data)

            # 3. 自动切换并行/常规模式
            parallel_threshold = 100000
            if len(data) >= parallel_threshold:
                self.logger.info(f"数据量较大（{len(data)}行），启用并行检测重复时间戳")
                duplicate_mask = self._parallel_detect_duplicates(data)
            else:
                self.logger.info(f"数据量较小（{len(data)}行），使用常规检测重复时间戳")
                duplicate_mask = data.duplicated(subset=[self.time_column], keep=False)

            # 4. 查找重复时间戳
            duplicate_times = data[duplicate_mask][self.time_column].unique()
            self.process_stats["total_duplicate_timestamps"] = len(duplicate_times)
            self.process_stats["total_duplicate_groups"] = len(duplicate_times)
            result["重复时间戳数量"] = len(duplicate_times)
            result["重复记录总条数"] = duplicate_mask.sum()
            self.duplicate_details = []  # 重置重复处理细节

            # 5. 无重复情况
            if len(duplicate_times) == 0:
                result["检测结论"] = "通过：无重复时间戳"
                self.logger.info("✅ 时间戳唯一性检测通过（无重复）")
                return result

            # 6. 有重复情况：处理每个重复组
            self.logger.warning(f"❌ 发现 {len(duplicate_times)} 个重复时间戳，共 {duplicate_mask.sum()} 条重复记录")
            processed_rows = []
            valid_duplicate_times = [t for t in duplicate_times if not pd.isna(t)]
            if len(valid_duplicate_times) < len(duplicate_times):
                self.logger.info(
                    f"  注意：存在 {len(duplicate_times) - len(valid_duplicate_times)} 个NaT时间戳组，跳过处理")

            for time_val in valid_duplicate_times:
                duplicate_group = data[data[self.time_column] == time_val].copy()
                processed_group = self._process_duplicate_group(time_val, duplicate_group)
                processed_rows.append(processed_group)

            # 7. 合并非重复记录+处理后的重复记录
            non_duplicate_data = data[~duplicate_mask]
            final_data = pd.concat([non_duplicate_data] + processed_rows, ignore_index=True)
            final_data = final_data.sort_values(by=self.time_column).reset_index(drop=True)

            # 8. 更新处理后的数据
            self.main.processed_data = final_data

            # self.main.processed_data = self._handle_pseudo_duplicates(self.main.processed_data)

            # 9. 整理结果
            result["处理后数据量"] = len(final_data)
            result["删除记录条数"] = len(data) - len(final_data)
            result["处理统计"] = {
                "完全重复删除条数": self.process_stats["case1_removed"],
                "含空值删除条数": self.process_stats["case2_removed"],
                "特征值差异组数量": self.process_stats["case3_count"],
                "重复处理细节": self.duplicate_details,
                "need_manual_review": self.process_stats["case3_count"] > 0  # 有差异组需人工核查
            }
            result["检测结论"] = "处理完成：重复时间戳已处理（部分需人工核查）"

            # 10. 输出处理汇总
            self.logger.info(f"\n时间戳唯一性处理汇总：")
            self.logger.info(f"  原始记录数：{len(data)} 条")
            self.logger.info(f"  处理后记录数：{len(final_data)} 条")
            self.logger.info(f"  删除记录数：{len(data) - len(final_data)} 条")
            self.logger.info(f"  处理详情：")
            self.logger.info(f"    - 完全重复删除：{self.process_stats['case1_removed']} 条")
            self.logger.info(f"    - 含空值删除：{self.process_stats['case2_removed']} 条")
            self.logger.info(f"    - 特征值差异组：{self.process_stats['case3_count']} 组（需人工核查）")
            self.logger.warning(f"  需人工核查：{result['处理统计']['need_manual_review']}")
            self.logger.info(
                f"  需人工核查的时间戳：{[d['时间戳'] for d in self.duplicate_details if '情况3' in d['处理情况'][0]]}")
            gc.collect()
            
            return result

        except Exception as e:
            # 异常处理=
            self.logger.error(f"唯一性检测失败：{str(e)}", exc_info=True)
            return {"检测结论": f"失败：{str(e)}", "错误堆栈": traceback.format_exc()}

