import pandas as pd
import numpy as np
import os
import logging
from collections import defaultdict
import gc

class DataIntegrityChecker:
    """数据完整性检查器（单进程分块）"""

    def __init__(self, main_checker):
        self.main = main_checker
        self.logger = main_checker.logger
        self.processed_data = main_checker.processed_data
        self.time_col = main_checker.time_column
        self.target_columns = main_checker.target_columns if hasattr(main_checker, 'target_columns') else []
        self.sampling_interval = self._get_sampling_interval()
        self.standard_format = "%Y-%m-%d %H:%M:%S"

        # 预计算时间列数组和有效掩码
        self._preprocess_datetime_column()

    def _preprocess_datetime_column(self):
        """预处理时间列"""
        try:
            self.datetime_array = pd.to_datetime(
                self.processed_data[self.time_col],
                format=self.standard_format,
                errors='coerce'
            ).to_numpy()
            self.valid_mask = ~pd.isna(self.datetime_array)
            valid_count = self.valid_mask.sum()
            self.logger.info(f"时间列预处理完成: {valid_count}/{len(self.processed_data)} 有效记录")
        except Exception as e:
            self.logger.error(f"时间列预处理失败: {str(e)}")
            self.datetime_array = np.array([pd.NaT] * len(self.processed_data))
            self.valid_mask = np.zeros(len(self.processed_data), dtype=bool)

    def _get_valid_timestamps(self):
        """获取有效时间戳"""
        valid_timestamps = self.datetime_array[self.valid_mask]
        valid_timestamps.sort()
        return valid_timestamps.tolist()

    def _get_sampling_interval(self):
        """获取采样间隔"""
        try:
            for checker_name in ['format_checker', 'uniqueness_checker']:
                checker = getattr(self.main, checker_name, None)
                if checker and hasattr(checker, 'sampling_interval'):
                    interval = checker.sampling_interval
                    if interval is not None:
                        self.logger.info(f"从{checker_name}获取采样间隔: {interval}秒")
                        return interval
            return None
        except Exception as e:
            self.logger.warning(f"采样间隔获取失败: {str(e)}")
            return None

    def _timestamp_to_str(self, timestamp):
        """时间戳转字符串"""
        if timestamp is None:
            return ""
        
        try:
            if hasattr(timestamp, 'strftime'):
                return timestamp.strftime(self.standard_format)
            elif pd.isna(timestamp):
                return ""
            else:
                # 处理numpy.datetime64等类型
                return pd.Timestamp(timestamp).strftime(self.standard_format)
        except Exception:
            return str(timestamp)

    def _detect_missing_periods(self, series, valid_timestamps):
        """检测缺失时间段 """
        if not isinstance(valid_timestamps, list) or len(valid_timestamps) == 0:
            # self.logger.debug("有效时间戳为空或长度不足2，跳过检测")
            return []
        
        try:
            # 步骤1：强制转换为一维布尔数组（保持原校验逻辑）
            if isinstance(series, pd.Series):
                is_missing_np = ~series.to_numpy(dtype=bool, copy=False)  # 禁用拷贝提速
            else:
                is_missing_np = ~np.asarray(series, dtype=bool)
            
            # 维度校验与展平（保持原逻辑）
            if is_missing_np.ndim != 1:
                self.logger.warning(f"缺失掩码维度非法（{is_missing_np.ndim}维），自动展平为一维")
                is_missing_np = is_missing_np.ravel()
                if len(is_missing_np) > len(valid_timestamps):
                    is_missing_np = is_missing_np[:len(valid_timestamps)]
            
            # 长度匹配（保持原逻辑）
            min_len = min(len(is_missing_np), len(valid_timestamps))
            if min_len != len(is_missing_np) or min_len != len(valid_timestamps):
                is_missing_np = is_missing_np[:min_len]
                valid_timestamps = valid_timestamps[:min_len]
                self.logger.debug(f"长度不匹配，统一调整为 {min_len} 个元素")
            
            # 无缺失数据直接返回（提前退出）
            total_missing = is_missing_np.sum()
            if total_missing == 0:
                self.logger.debug("无缺失数据，跳过时间段检测")
                return []
            
            # -------------------------- 向量化定位缺失段 --------------------------
            # 思路：找到缺失段的"起始索引"和"结束索引"，避免Python循环
            missing_periods = []
            
            # 1. 给缺失掩码前后补0（方便检测边界）
            padded = np.concatenate([[False], is_missing_np, [False]])
            
            # 2. 找缺失段的起始索引（前一个是False，当前是True）
            start_indices = np.where(np.logical_and(~padded[:-1], padded[1:]))[0]
            
            # 3. 找缺失段的结束索引（前一个是True，当前是False）
            end_indices = np.where(np.logical_and(padded[:-1], ~padded[1:]))[0] - 1
            
            # 4. 遍历所有缺失段（numpy数组索引遍历比Python列表快）
            for start_idx, end_idx in zip(start_indices, end_indices):
                start_time = valid_timestamps[start_idx]
                end_time = valid_timestamps[end_idx]
                
                # 时间有效性校验（保持原逻辑）
                if start_time <= end_time:
                    start_str = self._timestamp_to_str(start_time)
                    end_str = self._timestamp_to_str(end_time)
                    missing_periods.append({"start": start_str, "end": end_str})
            
            # -----------------------------------------------------------------------------
            
            self.logger.debug(f"检测到 {len(missing_periods)} 个缺失时间段，共 {total_missing} 个缺失点")
            return missing_periods
            
        except Exception as e:
            self.logger.error(f"缺失时间段检测异常: {str(e)}", exc_info=True)
            return []

    def _get_optimal_chunk_size(self):
        """优化分块大小"""
        total_rows = len(self.processed_data)
        
        if total_rows <= 100000:
            return total_rows  # 小数据不分块
        elif total_rows <= 1000000:
            return 100000  # 中等数据：10万行/块
        elif total_rows <= 5000000:
            return 200000  # 较大数据：20万行/块
        else:
            return 300000  # 大数据：30万行/块

    def _split_data_into_chunks(self):
        """数据分块"""
        total_rows = len(self.processed_data)
        chunk_size = self._get_optimal_chunk_size()
        
        if total_rows <= chunk_size:
            return [(0, total_rows)]

        chunks = []
        for i in range(0, total_rows, chunk_size):
            end_idx = min(i + chunk_size, total_rows)
            chunks.append((i, end_idx))

        self.logger.info(f"数据分块完成: {len(chunks)}块, 每块约{chunk_size}行")
        return chunks

    def _single_process_chunked(self):
        """单进程分块处理 - 全局检测缺失时间段"""
        all_columns = [self.time_col] + self.target_columns
        chunks = self._split_data_into_chunks()
        
        self.logger.info(f"单进程分块计算: {len(chunks)}数据块")

        # 存储所有列的统计信息和掩码
        column_stats = defaultdict(lambda: {
            "total_count": 0, 
            "valid_count": 0, 
            "missing_count": 0,
            "missing_masks": [],  # 存储每个块的缺失掩码
            "chunk_boundaries": [],  # 存储每个块的边界信息
            "missing_periods": {}, 
            "missing_periods_count": 0
        })

        completed = 0
        total_chunks = len(chunks)
        
        # 第一阶段：收集所有数据块的统计信息和掩码
        for chunk_idx, (start_idx, end_idx) in enumerate(chunks):
            try:
                # 处理单个数据块
                chunk_results, chunk_masks = self._process_single_chunk_with_masks(
                    start_idx, end_idx, all_columns, chunk_idx
                )
                
                # 合并统计结果
                for col in all_columns:
                    if col in chunk_results:
                        # 累加统计
                        column_stats[col]["total_count"] += chunk_results[col]["total_count"]
                        column_stats[col]["valid_count"] += chunk_results[col]["valid_count"]
                        column_stats[col]["missing_count"] += chunk_results[col]["missing_count"]
                        
                        # 存储缺失掩码和边界信息
                        if col in chunk_masks:
                            column_stats[col]["missing_masks"].append(chunk_masks[col])
                            column_stats[col]["chunk_boundaries"].append({
                                "start_idx": start_idx,
                                "end_idx": end_idx,
                                "chunk_idx": chunk_idx
                            })
                
                completed += 1
                
                # 进度日志
                if completed % max(1, total_chunks // 10) == 0:
                    progress = completed / total_chunks * 100
                    self.logger.info(f"数据收集进度: {progress:.1f}% ({completed}/{total_chunks})")
                    
                # 定期清理内存
                if completed % 20 == 0:
                    gc.collect()
                    
            except Exception as e:
                self.logger.warning(f"数据块[{start_idx}-{end_idx}]处理失败: {str(e)}")

        # 第二阶段：全局检测缺失时间段
        self.logger.info("开始全局缺失时间段检测...")

        total_columns = len(all_columns)
        log_interval = max(1, total_columns // 10)  # 每10%打印一次

        for idx, col in enumerate(all_columns, 1):
            if col not in column_stats:
                continue
                
            stats = column_stats[col]
            
            # 如果有缺失数据，进行全局时间段检测
            if stats["missing_count"] > 0:
                try:
                    # 全局检测缺失时间段
                    global_missing_periods = self._detect_global_missing_periods(
                        col, stats["missing_masks"], stats["chunk_boundaries"]
                    )
                    
                    # 如果全局检测失败，使用备选方法
                    if not global_missing_periods:
                        global_missing_periods = self._detect_missing_periods_direct(col)
                    
                    # 更新统计信息
                    stats["missing_periods_count"] = len(global_missing_periods)
                    for period_idx, period in enumerate(global_missing_periods, 1):
                        stats["missing_periods"][str(period_idx)] = [period["start"], period["end"]]
                        
                except Exception as e:
                    self.logger.warning(f"列 [{col}] 全局缺失时间段检测失败: {str(e)}")
            
            # 按进度打印日志
            if idx % log_interval == 0 or idx == total_columns:
                progress = int((idx / total_columns) * 100)
                self.logger.info(f"缺失时间段检测进度: {progress}% ({idx}/{total_columns})")
        
        # 计算最终统计
        return self._finalize_column_stats(column_stats, all_columns)

    def _process_single_chunk_with_masks(self, start_idx, end_idx, all_columns, chunk_idx):
        """处理单个数据块，返回统计和缺失掩码"""
        data_chunk = self.processed_data.iloc[start_idx:end_idx].copy()
        valid_mask_chunk = self.valid_mask[start_idx:end_idx]
        
        chunk_results = {}
        chunk_masks = {}
        total_records = len(data_chunk)
        
        for col in all_columns:
            if col == self.time_col:
                # 时间列统计
                missing_count = total_records - valid_mask_chunk.sum()
                stats = {
                    "column": col,
                    "status": "complete" if missing_count == 0 else "incomplete",
                    "total_count": total_records,
                    "valid_count": total_records - missing_count,
                    "missing_count": missing_count,
                    "missing_ratio": missing_count / total_records if total_records > 0 else 0.0
                }
                
                # 时间列缺失掩码（无效时间戳）
                chunk_masks[col] = ~valid_mask_chunk
                
            elif col not in data_chunk.columns:
                # 列不存在
                stats = {
                    "column": col,
                    "status": "missing",
                    "total_count": total_records,
                    "valid_count": 0,
                    "missing_count": total_records,
                    "missing_ratio": 1.0
                }
                
                # 整列都缺失
                chunk_masks[col] = np.ones(total_records, dtype=bool)
                
            else:
                # 特征列统计
                col_data = data_chunk[col]
                valid_feature_mask = ~col_data.isna() & valid_mask_chunk
                
                # 处理字符串空值
                if col_data.dtype == 'object':
                    str_values = col_data.astype(str).str.strip()
                    empty_mask = str_values.isin(['', 'nan', 'null', 'None', 'NULL'])
                    valid_feature_mask = valid_feature_mask & ~empty_mask

                feature_valid_count = valid_feature_mask.sum()
                feature_missing_count = valid_mask_chunk.sum() - feature_valid_count
                
                stats = {
                    "column": col,
                    "status": "complete" if feature_missing_count == 0 else "incomplete",
                    "total_count": total_records,
                    "valid_count": feature_valid_count,
                    "missing_count": feature_missing_count,
                    "missing_ratio": feature_missing_count / valid_mask_chunk.sum() if valid_mask_chunk.sum() > 0 else 0.0
                }
                
                # 特征列缺失掩码（有效时间内但特征值缺失）
                chunk_masks[col] = valid_mask_chunk & ~valid_feature_mask
            
            chunk_results[col] = stats
        
        return chunk_results, chunk_masks

    def _detect_global_missing_periods(self, col_name, missing_masks, chunk_boundaries):
        if not missing_masks:
            self.logger.debug(f"列 {col_name} 无缺失掩码，跳过全局检测")
            return []
        
        try:
            # 步骤1：合并掩码（禁用拷贝+提前展平，减少内存操作）
            # global_missing_mask = np.concatenate(missing_masks, axis=0, dtype=bool)  # 直接指定布尔类型
            # global_missing_mask = global_missing_mask.ravel()  # 展平（避免后续重复操作）

            # global_missing_mask = np.concatenate(missing_masks, axis=0)  # 移除dtype参数
            # global_missing_mask = global_missing_mask.astype(bool).ravel()  # 合并后转布尔+展平

            global_missing_mask = np.concatenate(missing_masks, axis=0)
            global_missing_mask = (global_missing_mask == True).ravel()

            # === 只在有效时间范围内判断 ===
            missing_in_valid_time = global_missing_mask[self.valid_mask]

            missing_count = missing_in_valid_time.sum()
            valid_time_count = self.valid_mask.sum()

            # ===== 全缺失 =====
            if missing_count == valid_time_count:

                valid_times = self.datetime_array[self.valid_mask]

                if len(valid_times) >= 0:
                    return [{
                        "start": self._timestamp_to_str(valid_times.min()),
                        "end": self._timestamp_to_str(valid_times.max())
                    }]
                else:
                    return []


            # ===== 无缺失 =====
            if missing_count == 0:
                return []
            
            # 步骤2：获取时间戳（减少中间变量，直接生成列表）
            if col_name == self.time_col:
                relevant_timestamps = self.datetime_array.ravel().tolist()
                missing_series = pd.Series(global_missing_mask, copy=False)  # 禁用拷贝
            else:
                # 优化：直接计算有效时间内的缺失掩码（避免重复索引）
                valid_mask_len = self.valid_mask.sum()
                if len(global_missing_mask) != len(self.valid_mask):
                    self.logger.warning(f"列 {col_name} 掩码长度与有效时间掩码不匹配，自动调整")
                    global_missing_mask = global_missing_mask[:len(self.valid_mask)]
                
                # 只取有效时间内的缺失数据（避免传递冗余数据给子方法）
                missing_in_valid_time = global_missing_mask[self.valid_mask]
                relevant_timestamps = self.datetime_array[self.valid_mask].ravel().tolist()
                missing_series = pd.Series(missing_in_valid_time, copy=False)
            
            # 步骤3：长度校验（简化逻辑，直接用min_len）
            min_len = min(len(missing_series), len(relevant_timestamps))
            if min_len < 2:
                return []  # 长度不足2，无需检测
            
            if min_len != len(missing_series):
                missing_series = missing_series.iloc[:min_len]
                relevant_timestamps = relevant_timestamps[:min_len]
                self.logger.warning(f"列 {col_name} 缺失掩码与时间戳长度不匹配，调整为 {min_len}")
            
            # 调用优化后的检测方法
            return self._detect_missing_periods(~missing_series, relevant_timestamps)
            
        except Exception as e:
            self.logger.error(f"列 [{col_name}] 全局缺失时间段检测异常: {str(e)}", exc_info=True)
            return []

    def _detect_missing_periods_direct(self, col_name):
        try:
            if col_name == self.time_col:
                # 直接生成一维布尔掩码（避免重复操作）
                missing_mask = ~self.valid_mask.ravel()
                timestamps = self.datetime_array.ravel().tolist()
                missing_series = pd.Series(missing_mask, copy=False)  # 禁用拷贝
            else:
                if col_name not in self.processed_data.columns:
                    self.logger.warning(f"列 {col_name} 不存在，无法直接检测")
                    return []
                
                col_data = self.processed_data[col_name]
                # 优化：合并布尔运算（减少中间数组）
                valid_feature_mask = ~col_data.isna() & self.valid_mask
                
                # 处理字符串空值（保持原逻辑）
                if col_data.dtype == 'object':
                    str_values = col_data.astype(str).str.strip()
                    empty_mask = str_values.isin(['', 'nan', 'null', 'None', 'NULL'])
                    valid_feature_mask &= ~empty_mask  # 简化赋值
                
                # 生成缺失掩码（减少中间变量）
                missing_mask = (self.valid_mask & ~valid_feature_mask).ravel()
                timestamps = self.datetime_array[self.valid_mask].ravel().tolist()
                
                # 长度校验（简化逻辑）
                min_len = min(len(missing_mask), len(timestamps))
                if min_len < 2:
                    return []
                
                if min_len != len(missing_mask):
                    missing_mask = missing_mask[:min_len]
                    timestamps = timestamps[:min_len]
                    self.logger.warning(f"列 {col_name} 直接检测：长度不匹配，调整为 {min_len}")
                
                missing_series = pd.Series(missing_mask, copy=False)
            
            # 调用优化后的检测方法
            return self._detect_missing_periods(~missing_series, timestamps)
            
        except Exception as e:
            self.logger.error(f"列 [{col_name}] 直接检测方法异常: {str(e)}", exc_info=True)
            return []

    def _finalize_column_stats(self, column_stats, all_columns):
        """计算最终列统计"""
        final_stats = {}
        for col in all_columns:
            if col in column_stats:
                stats = column_stats[col]
                # 计算缺失率
                stats["missing_ratio"] = stats["missing_count"] / stats["total_count"] if stats["total_count"] > 0 else 0.0
                # 更新状态
                stats["status"] = "complete" if stats["missing_count"] == 0 else "incomplete"
                # 确保有column字段
                stats["column"] = col
                final_stats[col] = stats
            else:
                final_stats[col] = {
                    "column": col, 
                    "status": "missing", 
                    "total_count": 0,
                    "valid_count": 0, 
                    "missing_count": 0, 
                    "missing_ratio": 1.0,
                    "missing_periods": {}, 
                    "missing_periods_count": 0
                }
        
        return final_stats

    def _calculate_column_stats_single_optimized(self):
        """单进程计算所有列（小数据集使用）"""
        all_columns = [self.time_col] + self.target_columns
        self.logger.info(f"单进程计算 {len(all_columns)} 列")
        column_stats = {}
        total_records = len(self.processed_data)

        valid_times = self.datetime_array[self.valid_mask]
        has_valid_time = len(valid_times) > 0
        
        
        
        for col in all_columns:
            if col == self.time_col:
                # 时间列统计
                missing_count = total_records - self.valid_mask.sum()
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
                
                # 时间列缺失时间段检测
                if missing_count > 0:
                    try:
                        # 获取时间戳
                        timestamps = self.datetime_array
                        # 时间列的缺失掩码
                        missing_series = pd.Series(~self.valid_mask)
                        
                        missing_periods = self._detect_missing_periods(
                            ~missing_series,  # 反转：True=有效，False=缺失
                            timestamps
                        )
                        
                        stats["missing_periods_count"] = len(missing_periods)
                        for idx, period in enumerate(missing_periods, 1):
                            stats["missing_periods"][str(idx)] = [period["start"], period["end"]]
                    except Exception as e:
                        self.logger.warning(f"时间列缺失时间段检测失败: {str(e)}")
                
                column_stats[col] = stats
                continue
                
            if col not in self.processed_data.columns:
                # 计算全缺失的时间段
                valid_times = self.datetime_array[self.valid_mask]
                m_periods = {}
                m_count = 0
                if len(valid_times) > 0:
                    m_periods = {"1": [self._timestamp_to_str(valid_times.min()), self._timestamp_to_str(valid_times.max())]}
                    m_count = 1

                column_stats[col] = {
                    "column": col,
                    "status": "missing",
                    "total_count": total_records,
                    "valid_count": 0,
                    "missing_count": total_records,
                    "missing_ratio": 1.0,
                    "missing_periods": m_periods,       
                    "missing_periods_count": m_count   
                }
                continue

            # 特征列统计
            col_data = self.processed_data[col]
            valid_feature_mask = ~col_data.isna() & self.valid_mask
            
            # 处理字符串空值
            if col_data.dtype == 'object':
                str_values = col_data.astype(str).str.strip()
                empty_mask = str_values.isin(['', 'nan', 'null', 'None', 'NULL'])
                valid_feature_mask = valid_feature_mask & ~empty_mask

            feature_valid_count = valid_feature_mask.sum()
            feature_missing_count = self.valid_mask.sum() - feature_valid_count
            
            stats = {
                "column": col,
                "status": "complete" if feature_missing_count == 0 else "incomplete",
                "total_count": total_records,
                "valid_count": feature_valid_count,
                "missing_count": feature_missing_count,
                "missing_ratio": feature_missing_count / self.valid_mask.sum() if self.valid_mask.sum() > 0 else 0.0,
                "missing_periods": {},
                "missing_periods_count": 0
            }

            # # 特征列缺失时间段检测
            # if feature_missing_count > 0:
            #     try:
            #         # 获取有效时间戳
            #         timestamps = self.datetime_array[self.valid_mask]
            #         # 特征列在有效时间内的缺失掩码
            #         missing_mask = self.valid_mask & ~valid_feature_mask
            #         missing_mask = missing_mask[self.valid_mask]
            #         missing_series = pd.Series(missing_mask)
                    
            #         missing_periods = self._detect_missing_periods(
            #             ~missing_series,  # 反转：True=有效，False=缺失
            #             timestamps
            #         )
                    
            #         stats["missing_periods_count"] = len(missing_periods)
            #         for idx, period in enumerate(missing_periods, 1):
            #             stats["missing_periods"][str(idx)] = [period["start"], period["end"]]
            #     except Exception as e:
            #         self.logger.warning(f"特征列 {col} 缺失时间段检测失败: {str(e)}")

            # column_stats[col] = stats

            if feature_missing_count > 0:
                # 修复点 3: 优化缺失段检测调用，确保全缺失时能返回单一大段
                if feature_missing_count == self.valid_mask.sum():
                    if has_valid_time:
                        stats["missing_periods"] = {"1": [self._timestamp_to_str(valid_times.min()), self._timestamp_to_str(valid_times.max())]}
                        stats["missing_periods_count"] = 1
                else:
                    periods = self._detect_missing_periods(valid_feature_mask[self.valid_mask], valid_times)
                    stats["missing_periods_count"] = len(periods)
                    for i, p in enumerate(periods, 1): stats["missing_periods"][str(i)] = [p["start"], p["end"]]

            column_stats[col] = stats
        return column_stats

    
    def _calculate_features_overall_ratio(self, column_stats):
        """计算特征列总体缺失率"""
        total_missing = 0
        total_data_points = 0
        
        for col, stats in column_stats.items():
            # 只统计特征列，排除时间列
            if col != self.time_col:
                total_missing += stats["missing_count"]
                total_data_points += stats["total_count"]
        
        if total_data_points == 0:
            return 0.0
        
        return total_missing / total_data_points
    
    def run_check(self):
        """完整性检测主入口"""
        result = {
            "status": "completed",
            "总体缺失率": 0.0,
            "columns": {},
            "message": "完整性检测执行完成"
        }

        try:
            if self.time_col not in self.processed_data.columns:
                result["status"] = "error"
                result["message"] = f"时间列[{self.time_col}]不存在"
                self.logger.error(result["message"])
                return result

            total_rows = len(self.processed_data)
            total_columns = len(self.target_columns) + 1
            
            self.logger.info(f"开始完整性检测: {total_rows}行, {total_columns}列")

            # 选择计算策略
            if total_rows > 100000:
                self.logger.info("大数据集，使用单进程分块计算")
                column_stats = self._single_process_chunked()
            else:
                self.logger.info("小数据集，使用单进程计算")
                column_stats = self._calculate_column_stats_single_optimized()
            
            # 构建结果
            for col_name, stats in column_stats.items():
                result["columns"][col_name] = {
                    "column": stats.get("column", col_name),
                    "status": stats.get("status", "unknown"),
                    "total_count": stats.get("total_count", 0),
                    "valid_count": stats.get("valid_count", 0),
                    "missing_count": stats.get("missing_count", 0),
                    "missing_ratio": stats.get("missing_ratio", 0.0),
                    "missing_periods": stats.get("missing_periods", {}),
                    "missing_periods_count": stats.get("missing_periods_count", 0)
                }

            # 计算特征列总体缺失率
            features_overall_ratio = self._calculate_features_overall_ratio(column_stats)
            result["总体缺失率"] = features_overall_ratio

            # 设置整体状态
            all_complete = all(
                col_data.get("status") == "complete" 
                for col_data in result["columns"].values()
            )
            result["status"] = "completed" if all_complete else "incomplete"
            
            self.logger.info(f"检测完成: 状态={result['status']}, 总体缺失率={features_overall_ratio:.6f}")
            return result

        except Exception as e:
            error_msg = f"完整性检测异常: {str(e)}"
            result["status"] = "error"
            result["message"] = error_msg
            self.logger.error(error_msg, exc_info=True)
            return result