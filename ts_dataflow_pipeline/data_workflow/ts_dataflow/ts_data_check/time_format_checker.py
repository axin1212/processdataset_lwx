import pandas as pd
import chardet
from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor
import pyarrow.parquet as pq
from joblib import Parallel, delayed, parallel_backend
import multiprocessing
from collections import defaultdict
import gc  
import numpy as np  

class TimeFormatChecker:
    """时间格式检查器：先判断规范度，再分层转换，明确记录结果"""

    def __init__(self, main_checker):
        self.main = main_checker  # 关联主控制器
        self.logger = main_checker.logger
        self.data = main_checker.processed_data  # 处理的数据
        self.time_col = main_checker.time_column  # 时间列
        self.standard_format = "%Y-%m-%d %H:%M:%S"  # 标准格式
        self.sampling_interval = None  # 采样时间
        self.valid_datetime_series = None
        self.correction_details = []
        self.format_stats = None
        self.second_level_corrections = []

    def _check_format_normality(self):
        """判断时间格式是否规范，同时统计不符合规范的数量 - 优化版本"""
        format_stats = {
            "total_count": len(self.data),
            "nan_count": 0,
            "normal_count": 0,
            "abnormal_count": 0,
            "abnormal_indices": [],
            "is_normal": False
        }

        # 使用矢量化操作替代循环
        time_series = self.data[self.time_col]
        
        # 统计NaN值
        nan_mask = time_series.isna()
        format_stats["nan_count"] = nan_mask.sum()
        
        # 非NaN值
        non_nan_series = time_series[~nan_mask]
        
        if len(non_nan_series) > 0:
            # 批量尝试标准格式转换
            try:
                parsed_times = pd.to_datetime(non_nan_series, format=self.standard_format, errors='coerce')
                normal_mask = ~parsed_times.isna()
                
                # 统计正常格式数量
                format_stats["normal_count"] = normal_mask.sum()
                
                # 获取异常索引
                abnormal_indices = non_nan_series[~normal_mask].index
                format_stats["abnormal_indices"] = abnormal_indices.tolist()
                format_stats["abnormal_count"] = len(abnormal_indices)
                
            except Exception as e:
                # 如果批量转换失败，回退到逐条检查
                self.logger.warning(f"批量格式检测失败，使用逐条检测：{str(e)}")
                abnormal_indices = []
                for idx, val in non_nan_series.items():
                    try:
                        pd.to_datetime(str(val).strip(), format=self.standard_format)
                    except ValueError:
                        abnormal_indices.append(int(idx))
                
                format_stats["normal_count"] = len(non_nan_series) - len(abnormal_indices)
                format_stats["abnormal_indices"] = abnormal_indices
                format_stats["abnormal_count"] = len(abnormal_indices)
        else:
            # 所有值都是NaN
            format_stats["normal_count"] = 0
            format_stats["abnormal_count"] = 0

        format_stats["is_normal"] = format_stats["abnormal_count"] == 0
        return format_stats

    def _detect_and_fix_second_level_missing(self, abnormal_indices):
        """检测并修复秒级缺失的时间戳（大量重复时间戳情况）"""
        self.logger.info("开始检测秒级缺失的时间戳...")

        # 统计每个时间戳的重复次数
        time_value_counts = self.data[self.time_col].value_counts()
        # 筛选重复次数≥20的时间戳
        high_duplicate_times = time_value_counts[time_value_counts >= 20].index.tolist()

        if not high_duplicate_times:
            self.logger.info("未发现需要秒级修复的时间戳（重复次数<20）")
            return 0

        self.logger.info(f"发现 {len(high_duplicate_times)} 个需要秒级修复的时间戳（重复次数≥20）")

        total_fixed_count = 0

        processed_data = self.main.processed_data  # 减少属性访问

        for time_val in high_duplicate_times:
            # 使用布尔索引替代多次属性访问
            duplicate_mask = self.data[self.time_col] == time_val
            duplicate_indices = self.data[duplicate_mask].index.tolist()
            
            # 只处理那些在不规范列表中的记录
            target_indices = [idx for idx in duplicate_indices if idx in abnormal_indices]
            if not target_indices:
                continue

            duplicate_count = len(duplicate_indices)
            self.logger.info(f"时间戳 {time_val} 有 {duplicate_count} 条重复记录，开始秒级修复...")

            # 尝试解析基础时间（不含秒）
            try:
                # 尝试多种分钟级时间格式
                base_time = None
                parse_attempts = [
                    "%Y/%m/%d %H:%M",
                    "%Y-%m-%d %H:%M",
                    "%Y%m%d%H%M",
                    "%Y年%m月%d日 %H时%M分"
                ]

                for fmt in parse_attempts:
                    base_time = pd.to_datetime(time_val, format=fmt, errors='coerce')
                    if not pd.isna(base_time):
                        break

                # 如果特定格式都失败，尝试通用解析
                if pd.isna(base_time):
                    base_time = pd.to_datetime(time_val, errors='coerce')

                if pd.isna(base_time):
                    self.logger.warning(f"无法解析时间戳 {time_val}，跳过秒级修复")
                    continue

                # 计算秒级间隔（60秒 / 重复记录数）
                second_interval = 60.0 / duplicate_count
                self.logger.info(f"计算秒级间隔：{second_interval:.2f} 秒/条")

                # 为每条记录分配秒级时间，并直接更新DataFrame
                fixed_count = 0
                sorted_indices = sorted(target_indices)

                for i, idx in enumerate(sorted_indices):        
                    # 计算该记录对应的秒数（从0秒开始，按间隔递增）
                    seconds_to_add = i * second_interval
                    new_time = base_time + pd.Timedelta(seconds=seconds_to_add)

                    # 直接更新DataFrame中的数据
                    # self.main.processed_data.loc[idx, self.time_col] = new_time.strftime(self.standard_format)
                    self.main.processed_data.loc[idx, self.time_col] = new_time
                    fixed_count += 1

                # 批量从异常列表中移除
                for idx in sorted_indices:
                    if idx in abnormal_indices:
                        abnormal_indices.remove(idx)

                total_fixed_count += fixed_count
                self.logger.info(f"时间戳 {time_val} 秒级修复完成：{fixed_count} 条记录")

            except Exception as e:
                self.logger.error(f"时间戳 {time_val} 秒级修复失败：{str(e)}")
                continue

        self.logger.info(f"秒级修复完成：共修复 {total_fixed_count} 条记录")
        return total_fixed_count

    def _parse_normalizable_timestamps(self, abnormal_indices):
        """第一步转换：解析可直接转为标准格式的不规范时间戳（如2024-06-05 16:41:00）"""
        # 先进行秒级缺失检测和修复
        second_level_fixed = self._detect_and_fix_second_level_missing(abnormal_indices)

        # 在秒级修复后更新self.data
        if second_level_fixed > 0:
            self.data = self.main.processed_data.copy()
            self.logger.info(f"秒级修复后更新数据引用，修复了 {second_level_fixed} 条记录")

        parse_formats = [
            "%Y/%m/%d %H:%M:%S",  # 带时分秒，用空格分隔（如2024-06-05 16:41:00）
            "%Y-%m-%dT%H:%M:%S",  # 带时分秒，用T分隔（如2024-06-05T16:41:00）
            "%Y%m%d%H%M%S",  # 无分隔符，带时分秒（如20240605164100）
            "%Y%m%d%H%M",  # 无分隔符，带时分（如202406051641）
            "%Y-%m-%d",  # 仅日期，用减号分隔（如2024-06-05）
            "%Y/%m/%d",  # 仅日期，用斜杠分隔（如2024/06/05）
            "%H:%M:%S",  # 仅时分秒（如16:41:00）
            "%Y年%m月%d日 %H时%M分%S秒",  # 中文格式，带秒（如2025年4月25日15时55分59秒）
            "%Y年%m月%d日 %H时%M分",  # 中文格式，不带秒（如2025年4月25日15时55分）
            "%Y年%m月%d日 %H时 %M分 %S秒",  # 中文格式带空格，带秒
            "%Y年%m月%d日 %H时 %M分",  # 中文格式带空格，不带秒
            "%Y年%m月%d日 %H时 %M分 %S 秒"
        ]

        # # 初始化有效时间序列（如果秒级修复没有初始化）
        # if self.valid_datetime_series is None:
        #     try:
        #         self.valid_datetime_series = pd.to_datetime(
        #             self.data[self.time_col],
        #             format=self.standard_format,
        #             errors="coerce"
        #         )
        #     except Exception as e:
        #         self.logger.error(f"初始化时间序列时出错: {str(e)}")
        #         self.valid_datetime_series = pd.Series(
        #             [pd.NaT] * len(self.data),
        #             index=self.data.index,
        #             dtype='datetime64[ns]'
        #         )

        directly_converted = 0
        processed_data = self.main.processed_data  # 减少属性访问

        remaining_indices = abnormal_indices.copy()

        for fmt in parse_formats:
            if not remaining_indices:
                break
                
            # 批量尝试当前格式
            target_indices = [idx for idx in remaining_indices if idx in self.data.index]
            if not target_indices:
                continue
                
            # 提取目标值
            target_values = self.data.loc[target_indices, self.time_col]
            
            # 批量解析
            try:
                parsed_times = pd.to_datetime(target_values, format=fmt, errors='coerce')
                success_mask = ~parsed_times.isna()
                
                if success_mask.any():
                    # 批量更新成功的时间戳
                    success_indices = target_values[success_mask].index
                    success_times = parsed_times[success_mask]
                    
                    # 批量赋值
                    for idx, new_time in zip(success_indices, success_times):
                        # processed_data.loc[idx, self.time_col] = new_time.strftime(self.standard_format)
                        processed_data.loc[idx, self.time_col] = new_time
                        directly_converted += 1
                    
                    # 从剩余索引中移除成功的
                    remaining_indices = [idx for idx in remaining_indices if idx not in success_indices]
                    
            except Exception:
                continue

        self.logger.info(f"直接转换成功：{directly_converted} 条不规范记录")
        return directly_converted

    def _infer_sampling_interval(self):
        """推断采样间隔"""
        datetime_series = pd.to_datetime(
            self.main.processed_data[self.time_col],
            format=self.standard_format,
            errors="coerce"
        )

        valid_datetime = datetime_series.dropna()
        if len(valid_datetime) < 2:
            self.logger.warning("无法推断采样间隔：有效时间戳不足2个")
            return None

        # 计算时间差并过滤异常值
        time_diffs = valid_datetime.diff().dt.total_seconds().round(1)
        valid_diffs = time_diffs[(time_diffs > 0) & (time_diffs <= time_diffs.quantile(0.95))]
        if valid_diffs.empty:
            self.logger.warning("无法推断采样间隔：有效时间差过少")
            return None

        # 取众数作为采样间隔
        self.sampling_interval = valid_diffs.mode().iloc[0]
        self.logger.info(f"推断采样时间间隔：{self.sampling_interval} 秒（{self.sampling_interval / 60:.2f} 分钟）")
        return self.sampling_interval

    def _repair_unparseable_timestamps(self, abnormal_indices):
        """修复无法直接解析的时间戳"""
        if self.sampling_interval is None:
            self.logger.warning("无法修复时间戳：采样间隔未推断")
            return 0

        repair_count = 0
        self.correction_details = []

        # 使用修复后的数据创建时间序列
        datetime_series = pd.to_datetime(
            self.main.processed_data[self.time_col],
            format=self.standard_format,
            errors="coerce"
        )

        # 遍历所有需要修复的索引
        for idx in sorted(abnormal_indices):
            if idx not in self.main.processed_data.index:
                continue

            original_val = self.data[self.time_col].iloc[idx]
            prev_idx, prev_time = self._find_prev_valid_time(idx, datetime_series)
            next_idx, next_time = self._find_next_valid_time(idx, datetime_series)

            # 基于前序有效时间修复
            if prev_time is not None and prev_idx is not None:
                steps = idx - prev_idx
                expected_time = prev_time + pd.Timedelta(seconds=self.sampling_interval * steps)
                # 更新DataFrame
                # self.main.processed_data.loc[idx, self.time_col] = expected_time.strftime(self.standard_format)
                self.main.processed_data.loc[idx, self.time_col] = expected_time
                repair_count += 1
                self._record_correction(idx, original_val, "前序有效时间", prev_idx, prev_time, steps, expected_time)
            # 基于后序有效时间修复
            elif next_time is not None and next_idx is not None:
                steps = next_idx - idx
                expected_time = next_time - pd.Timedelta(seconds=self.sampling_interval * steps)
                # 直接更新DataFrame
                # self.main.processed_data.loc[idx, self.time_col] = expected_time.strftime(self.standard_format)
                self.main.processed_data.loc[idx, self.time_col] = expected_time
                repair_count += 1
                self._record_correction(idx, original_val, "后序有效时间", next_idx, next_time, steps, expected_time,
                                        is_prev=False)
            # 无法修复
            else:
                self.correction_details.append({
                    "位置": int(idx),
                    "原始值": str(original_val),
                    "修复方式": "无法修复",
                    "修复依据": "无前后有效时间",
                    "修复后值": "保留原始值"
                })
            if repair_count > 0:
                self.data = self.main.processed_data.copy()
                self.logger.info(f"采样间隔修复后更新数据引用，修复了 {repair_count} 条记录")

        self.logger.info(f"基于采样间隔修复完成：{repair_count} 条记录")
        return repair_count

    def _find_prev_valid_time(self, idx, series):
        """查找前一个有效时间"""
        for i in range(idx - 1, -1, -1):
            if i in series.index and not pd.isna(series[i]):
                return i, series[i]
        return None, None

    def _find_next_valid_time(self, idx, series):
        """查找后一个有效时间"""
        for i in range(idx + 1, len(series)):
            if i in series.index and not pd.isna(series[i]):
                return i, series[i]
        return None, None

    def _record_correction(self, idx, original_val, method, ref_idx, ref_time, steps, expected_time, is_prev=True):
        """记录修复详情"""
        ref_type = "前序" if is_prev else "后序"
        self.correction_details.append({
            "位置": int(idx),
            "原始值": str(original_val),
            "修复方式": f"连续递推（{ref_type}有效时间）",
            "修复依据": f"{ref_type}有效时间（位置{ref_idx}：{ref_time.strftime(self.standard_format)}）" +
                        f"{'+' if is_prev else '-'} {steps}×{self.sampling_interval}秒",
            "修复后值": expected_time.strftime(self.standard_format)
        })

    def _unify_to_standard_format(self):
        """将修复后的时间序列统一转为标准字符串格式"""
        # unified_series = pd.Series(index=self.data.index, dtype="object")
        # # 有效时间：转为标准格式字符串
        # valid_mask = ~self.valid_datetime_series.isna()
        # unified_series.loc[valid_mask] = self.valid_datetime_series[valid_mask].dt.strftime(self.standard_format)
        # # 无法修复的：保留原始值
        # invalid_mask = self.valid_datetime_series.isna()
        # unified_series.loc[invalid_mask] = self.data[self.time_col].loc[invalid_mask].astype(str)
        # return unified_series
        return self.main.processed_data[self.time_col]

    def _parallel_check_format_normality(self):
        """并行检测格式规范性"""
        chunks = self._split_data_for_parallel_check(chunk_size=50000)
        max_workers = min(
            16,
            multiprocessing.cpu_count(),  # CPU核心数
            len(chunks),                  # 数据块数量                
            max(1, multiprocessing.cpu_count() // 2)  # 不超过CPU核心数的一半
        )
        self.logger.info(f"并行检测：{max_workers}个进程，处理{len(chunks)}个数据块")

        # 并行执行
        all_chunk_stats = []
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # 提交任务
            futures = {
                executor.submit(
                    self.process_chunk,  # 确保这个方法存在于当前类中
                    chunk,
                    self.time_col,
                    self.standard_format
                ): idx for idx, chunk in enumerate(chunks)
            }

            for future in as_completed(futures):
                chunk_idx = futures[future]
                try:
                    chunk_result = future.result()
                    all_chunk_stats.append(chunk_result)
                    if (chunk_idx + 1) % max(1, len(chunks) // 10) == 0:
                        progress = (chunk_idx + 1) / len(chunks) * 100
                        self.logger.info(f"并行检测进度：{progress:.1f}%（完成{chunk_idx + 1}/{len(chunks)}个块）")
                except Exception as e:
                    self.logger.error(f"第{chunk_idx}个数据块处理失败：{str(e)}", exc_info=True)

        # 合并结果
        total_stats = defaultdict(int)
        total_stats["abnormal_indices"] = []
        for stats in all_chunk_stats:
            total_stats["total_count"] += stats["total_count"]
            total_stats["nan_count"] += stats["nan_count"]
            total_stats["normal_count"] += stats["normal_count"]
            total_stats["abnormal_count"] += stats["abnormal_count"]
            total_stats["abnormal_indices"].extend(stats["abnormal_indices"])
        total_stats["is_normal"] = total_stats["abnormal_count"] == 0
        self.logger.info(f"并行检测完成：共{total_stats['total_count']}行，异常{total_stats['abnormal_count']}行")
        return dict(total_stats)

    # 将process_chunk改为类的独立方法，并显式传递所需参数
    @staticmethod
    def process_chunk(chunk, time_col, standard_format):
        """单块处理（静态方法，可被进程池序列化）"""
        chunk_stats = {
            "total_count": len(chunk),
            "nan_count": 0,
            "normal_count": 0,
            "abnormal_count": 0,
            "abnormal_indices": []
        }

        # 矢量化判断时间格式
        datetime_series = pd.to_datetime(
            chunk[time_col].astype(str).str.strip(),
            format=standard_format,
            errors="coerce"
        )

        # 批量统计
        chunk_stats["nan_count"] = chunk[time_col].isna().sum()
        normal_mask = ~datetime_series.isna() & ~chunk[time_col].isna()
        chunk_stats["normal_count"] = normal_mask.sum()
        abnormal_mask = datetime_series.isna() & ~chunk[time_col].isna()
        chunk_stats["abnormal_count"] = abnormal_mask.sum()
        chunk_stats["abnormal_indices"] = chunk[abnormal_mask].index.tolist()

        return chunk_stats

    # 同时优化分块函数（可选，调大分块减少进程开销）
    def _split_data_for_parallel_check(self, chunk_size=50000):
        """将数据拆分为多个块（调大chunk_size，减少进程数）"""
        chunks = [self.data[i:i + chunk_size].copy() for i in range(0, len(self.data), chunk_size)]
        self.logger.info(f"数据分块完成：共{len(chunks)}块，每块{chunk_size}行")
        return chunks

    def _parallel_parse_normalizable_timestamps(self, abnormal_indices):
        """并行解析可转换的时间戳"""
        chunks = self._split_data_into_chunks(chunk_size=50000)
            # 限制最大进程数
        max_workers = min(
            8,                           # 硬限制：最大8个进程
            len(chunks),                 # 数据块数量
            max(1, multiprocessing.cpu_count() // 2),  # 不超过CPU核心数的一半
        )
        parse_formats = [
            "%Y/%m/%d %H:%M:%S",  # 带时分秒，用空格分隔（如2024-06-05 16:41:00）
            "%Y-%m-%dT%H:%M:%S",  # 带时分秒，用T分隔（如2024-06-05T16:41:00）
            "%Y%m%d%H%M%S",  # 无分隔符，带时分秒（如20240605164100）
            "%Y%m%d%H%M",  # 无分隔符，带时分（如202406051641）
            "%Y-%m-%d",  # 仅日期，用减号分隔（如2024-06-05）
            "%Y/%m/%d",  # 仅日期，用斜杠分隔（如2024/06/05）
            "%H:%M:%S",  # 仅时分秒（如16:41:00）
            "%Y年%m月%d日 %H时%M分%S秒",  # 中文格式，带秒（如2025年4月25日15时55分59秒）
            "%Y年%m月%d日 %H时%M分",  # 中文格式，不带秒（如2025年4月25日15时55分）
            "%Y年%m月%d日 %H时 %M分 %S秒",  # 中文格式带空格，带秒
            "%Y年%m月%d日 %H时 %M分",  # 中文格式带空格，不带秒
            "%Y年%m月%d日 %H时 %M分 %S 秒"
        ]

        # 初始化全局有效时间序列
        valid_series = pd.Series([pd.NaT] * len(self.main.processed_data), index=self.main.processed_data.index)
        normal_mask = ~self.main.processed_data.index.isin(abnormal_indices)
        valid_series[normal_mask] = pd.to_datetime(
            self.main.processed_data.loc[normal_mask, self.time_col],  # 使用修复后的数据
            format=self.standard_format,
            errors="coerce"
        )

        def process_chunk(chunk):
            chunk_indices = chunk.index
            chunk_series = valid_series.loc[chunk_indices].copy()
            chunk_abnormal = [idx for idx in chunk_indices if idx in abnormal_indices]
            if not chunk_abnormal:
                return chunk_series

            for fmt in parse_formats:
                mask = chunk_series.loc[chunk_abnormal].isna()
                if not mask.any():
                    break
                target_indices = mask[mask].index
                temp_series = pd.to_datetime(
                    self.main.processed_data.loc[target_indices, self.time_col],  # 使用修复后的数据
                    format=fmt,
                    errors="coerce"
                )
                chunk_series.loc[target_indices] = temp_series
            return chunk_series

        # 并行执行
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(process_chunk, chunk) for chunk in chunks]
            for future in as_completed(futures):
                chunk_series = future.result()
                valid_series.loc[chunk_series.index] = chunk_series

        converted_count = valid_series.notna().sum() - self.format_stats["normal_count"]
        return converted_count, valid_series

    def _split_data_into_chunks(self, chunk_size=50000):  # 统一分块大小为50000，与调用处一致
        """将数据拆分为多个块（用于并行处理）"""
        chunks = []
        total_rows = len(self.data)
        # 手动切片，确保每个块包含完整数据和索引
        for i in range(0, total_rows, chunk_size):
            # 使用iloc确保按位置切片，避免索引混乱
            chunk = self.data.iloc[i:i + chunk_size].copy()
            chunks.append(chunk)
        self.logger.info(f"数据分块完成：共{len(chunks)}块，每块最大{chunk_size}行")
        return 
    
    def _validate_datetime_format(self):
        """验证时间列是否为 datetime64[ns] 类型"""
        if self.time_col not in self.main.processed_data.columns:
            return False, f"时间列 {self.time_col} 不存在"
        
        dtype = self.main.processed_data[self.time_col].dtype
        is_datetime = pd.api.types.is_datetime64_any_dtype(dtype)
        
        if is_datetime:
            # 统计有效时间数量
            valid_count = self.main.processed_data[self.time_col].notna().sum()
            total_count = len(self.main.processed_data)
            return True, f"时间列为 {dtype} 类型，有效时间 {valid_count}/{total_count}"
        else:
            return False, f"时间列为 {dtype} 类型，不是 datetime64"

    def run_check(self):
        """主流程：判断规范度 → 转换修复 → 记录结果"""
        result = {
            "检测项目": "时间列格式规范性",
            "检测结论": "",
            "格式统计": {
                "总记录数": 0,
                "缺失值数量": 0,
                "符合规范数量": 0,
                "不符合规范数量": 0,
                "不符合规范位置": []
            },
            "转换修复结果": {
                "直接转换成功数量": 0,
                "基于采样间隔修复成功数量": 0,
                "无法修复数量": 0,
                "修复细节": []
            },
            "采样时间间隔（推断）": {
                "是否成功": False,
                "采样间隔(秒)": None,
                "采样间隔(分钟)": None,
                "备注": "未执行推断"
            }
        }

        try:
            # 基础校验
            if self.time_col not in self.data.columns:
                result["检测结论"] = f"失败：时间列「{self.time_col}」不存在"
                self.logger.error(result["检测结论"])
                return result

            # 数据量判断
            total_rows = len(self.data)
            parallel_threshold = 100000
            self.logger.info(f"开始时间格式检测，总记录数：{total_rows}")

            gc.collect()

            # 格式规范性检测
            if total_rows >= parallel_threshold:
                self.logger.info(f"数据量较大，启用并行检测（阈值：{parallel_threshold}行）")
                self.format_stats = self._parallel_check_format_normality()
            else:
                self.logger.info("数据量较小，使用常规检测")
                self.format_stats = self._check_format_normality()

            # 更新结果
            result["格式统计"].update({
                "总记录数": self.format_stats["total_count"],
                "缺失值数量": self.format_stats["nan_count"],
                "符合规范数量": self.format_stats["normal_count"],
                "不符合规范数量": self.format_stats["abnormal_count"],
                "不符合规范位置": self.format_stats["abnormal_indices"]
            })

            # 判定整体规范度
            if self.format_stats["is_normal"]:
                result["检测结论"] = f"通过：时间列规范性符合要求（所有非缺失值均为「{self.standard_format}」格式）"
                self.logger.info(result["检测结论"])

                # 初始化时间序列
                self.valid_datetime_series = pd.to_datetime(
                    self.data[self.time_col], format=self.standard_format, errors="coerce"
                )
                # 推断采样间隔
                interval_result = self._infer_sampling_interval()
                if interval_result:
                    result["采样时间间隔（推断）"].update({
                        "是否成功": True,
                        "采样间隔(秒)": float(interval_result),
                        "采样间隔(分钟)": round(interval_result / 60, 2),
                        "备注": "格式规范，基于原始时间戳推断"
                    })
                else:
                    result["采样时间间隔（推断）"]["备注"] = "格式规范，但有效时间戳不足，无法推断"

                gc.collect()
                
                return result      

            else:
                result[
                    "检测结论"] = f"不通过：时间列规范性不符合要求（共{self.format_stats['abnormal_count']}条记录格式不规范）"
                self.logger.warning(result["检测结论"])

            # 创建异常索引的可变副本
            current_abnormal_indices = self.format_stats["abnormal_indices"].copy()

            # 转换修复
            if total_rows >= parallel_threshold:
                self.logger.info("启用并行转换修复")
                directly_converted, self.valid_datetime_series = self._parallel_parse_normalizable_timestamps(
                    current_abnormal_indices  # 使用可变副本
                )
            else:
                directly_converted = self._parse_normalizable_timestamps(
                    current_abnormal_indices  # 使用可变副本
                )

            # 在转换修复后更新数据引用
            if directly_converted > 0:
                self.data = self.main.processed_data.copy()
                self.logger.info(f"转换修复后更新数据引用，转换了 {directly_converted} 条记录")

            # 更新异常索引列表
            self.format_stats["abnormal_indices"] = current_abnormal_indices
            self.format_stats["abnormal_count"] = len(current_abnormal_indices)

            result["转换修复结果"]["直接转换成功数量"] = directly_converted
            self.logger.info(f"直接转换成功：{directly_converted} 条不规范记录")
            self.logger.info(f"剩余异常记录：{len(current_abnormal_indices)} 条")

            # 推断采样间隔
            interval_result = self._infer_sampling_interval()
            if interval_result:
                result["采样时间间隔（推断）"].update({
                    "是否成功": True,
                    "采样间隔(秒)": float(interval_result),
                    "采样间隔(分钟)": round(interval_result / 60, 2),
                    "备注": "格式不规范，基于转换后有效时间戳推断"
                })

            # 修复无法直接解析的时间戳
            repair_count = self._repair_unparseable_timestamps(self.format_stats["abnormal_indices"])
            result["转换修复结果"]["基于采样间隔修复成功数量"] = repair_count
            result["转换修复结果"]["修复细节"] = self.correction_details

            # 统计无法修复的数量
            unrepairable_count = self.format_stats["abnormal_count"] - directly_converted - repair_count
            result["转换修复结果"]["无法修复数量"] = unrepairable_count
            self.logger.info(f"基于采样间隔修复成功：{repair_count} 条，无法修复：{unrepairable_count} 条")

            # 统一格式
            unified_series = self._unify_to_standard_format()
            self.main.processed_data[self.time_col] = unified_series
            self.logger.info(f"✅ 时间格式统一完成：所有可修复记录已转为「{self.standard_format}」格式")

            # 检查当前时间列的数据类型，如果不是datetime64[ns]则转换
            current_dtype = self.main.processed_data[self.time_col].dtype
            if not pd.api.types.is_datetime64_any_dtype(current_dtype):
                self.logger.info(f"当前时间列数据类型为 {current_dtype}，开始转换为 datetime64[ns] 类型")
                try:
                    self.main.processed_data[self.time_col] = pd.to_datetime(
                        self.main.processed_data[self.time_col], 
                        errors='coerce'
                    )
                    self.logger.info("✅ 时间列已转换为 datetime64[ns] 类型")
                except Exception as e:
                    error_msg = f"时间列类型转换失败: {str(e)}"
                    self.logger.error(error_msg, exc_info=True)
                    result["检测结论"] += f" | 类型转换失败: {str(e)}"
            else:
                self.logger.info(f"✅ 时间列已经是 datetime64[ns] 类型，无需转换")

            # 验证转换结果
            dtype_after = self.main.processed_data[self.time_col].dtype
            self.logger.info(f"✅ 时间列最终数据类型: {dtype_after}")

             # 最终清理内存
            gc.collect()

            return result
        
        except Exception as e:
            error_msg = f"规范性检测异常：{str(e)}"
            result["检测结论"] = f"失败：{error_msg}"
            result["采样时间间隔（推断）"]["备注"] = f"检测异常，无法推断：{str(e)}"
            self.logger.error(error_msg, exc_info=True)

             # 出错时清理内存
            gc.collect()
            return result