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

from .Integrity_check import *
from .time_uniqueness_check import *
from .timeformat_check import *


class DataQualityChecker:
    """数据质量检测主控制器，规范性、唯一性和完整性检测"""

    def __init__(self, df=None, file_path=None, target_columns=None, time_column=None, log_path=None, output_dir=None):
        # 初始化参数
        self.df = df
        self.file_path = file_path
        self.target_columns = target_columns
        self.time_column = time_column
        self.log_path = log_path
        self.output_dir = output_dir or os.path.join(os.path.dirname(__file__), "output_file")

        # 数据存储
        self.data = None
        self.processed_data = None
        self.results = {}
        self.feature_columns = None
        self.original_file_ext = None
        self.first_header_row = None #用于存储双重表头的第一行

        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)

        # 初始化日志
        self.logger = self._setup_logger()

        # 子检查器
        self.format_checker = None
        self.uniqueness_checker = None
        self.integrity_checker = None

    def _setup_logger(self):
        """配置日志：同时在控制台和文件里记录信息"""
        logger = logging.getLogger("数据检测日志")
        logger.setLevel(logging.INFO)

        if not logger.handlers:  # 避免重复添加处理器
            log_file = os.path.join(
                self.output_dir, f"检测日志_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
            )
            # 控制台处理器
            console_handler = logging.StreamHandler()
            # 文件处理器
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            # 格式设置
            formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            console_handler.setFormatter(formatter)
            file_handler.setFormatter(formatter)
            # 添加处理器
            logger.addHandler(console_handler)
            logger.addHandler(file_handler)

        return logger

    def split_dataframe(self, df, chunk_size=100000):
        """DataFrame分块函数"""
        chunks = []
        total_rows = len(df)
        for i in range(0, total_rows, chunk_size):
            chunks.append(df.iloc[i:i + chunk_size].copy())
        return chunks

    def read_chunk(self,task):
        """读取parquet单个行组数据"""
        file_path, columns, row_group_idx, logger_name, has_double_header = task
        logger = logging.getLogger(logger_name)

        try:
            # 读取指定行组
            parquet_file = pq.ParquetFile(file_path)
            table = parquet_file.read_row_group(row_group_idx, columns=columns)
            df = table.to_pandas()

            # 如果是第一行组且有双重表头，跳过前两行
            if row_group_idx == 0 and has_double_header and len(df) >= 2:
                df = df.iloc[2:].copy()

            return df
        except Exception as e:
            logger.error(f"行组{row_group_idx}读取失败：{str(e)}")
            return None
    
    def read_csv_chunk(self,task):
        """读取csv单个行组数据"""
        file_path, encoding, columns, chunk_params, logger_name, has_double_header = task
        logger = logging.getLogger(logger_name)
        start_row, chunk_size = chunk_params

        try:
            # 计算需要跳过的行数（包含表头和之前的块）
            header_rows = 2 if has_double_header else 1
            skip_rows = start_row + header_rows if start_row == 0 else start_row

            # 矢量化读取指定块
            chunk = pd.read_csv(
                file_path,
                encoding=encoding,
                header=None,
                skiprows=skip_rows,
                nrows=chunk_size,
                usecols=columns if columns else None,
                dtype=str,  # 统一字符串类型，减少类型推断开销
                engine='c'  # 使用C引擎加速
            )

            # 处理双重表头的第一块
            if start_row == 0 and has_double_header:
                chunk = chunk.iloc[1:].copy()  # 跳过第二行表头

            return chunk
        except Exception as e:
            logger.error(f"CSV分块[{start_row}-{start_row + chunk_size}]读取失败：{str(e)}")
            return None

    def load_data(self):
        """加载数据，支持从DataFrame或文件加载，自动识别时间列和特征列"""
        self.logger.info("开始加载数据")
        try:
            # 从DataFrame加载
            if self.df is not None:
                self.data = self.df.copy()
                self.logger.info("从输入DataFrame加载数据成功")
                self.original_file_ext = os.path.splitext(self.file_path)[1].lower() if self.file_path else ".csv"
                load_success = True

            # 从文件加载
            elif self.file_path:
                self.original_file_ext = os.path.splitext(self.file_path)[1].lower()
                load_success = self._load_from_file()  # 拆分文件加载逻辑
            else:
                self.logger.error("必须提供DataFrame或文件路径！")
                return False

            if load_success and self.data is not None and not self.data.empty:
                # 自动识别时间列和特征列
                self._identify_time_and_feature_columns()
                # 初始化处理后的数据
                self.processed_data = self.data.copy()
                # 初始化子检查器
                self._init_checkers()
                self.logger.info(f"数据加载完成：共{len(self.data)}行，{len(self.data.columns)}列")
                return True
            else:
                self.logger.error("数据加载失败或数据为空")
                return False

        except Exception as e:
            self.logger.error(f"加载数据失败：{str(e)}", exc_info=True)
            return False

    def _load_from_file(self):
        """从文件加载数据的具体实现（拆分自load_data）"""
        if self.original_file_ext == ".csv":
            return self._load_csv()
        elif self.original_file_ext == ".parquet":
            return self._load_parquet()
        else:
            self.logger.error("只支持CSV和Parquet文件！")
            return False
    
    def _log_column_types(self):
        """记录各列的数据类型信息"""
        time_col_type = type(self.data[self.time_column].iloc[0]) if not self.data[self.time_column].empty else "empty"
        self.logger.info(f"时间列「{self.time_column}」类型：{time_col_type}")
    
        for col in self.data.columns:
            if col == self.time_column:
                continue
            
        sample_value = self.data[col].iloc[0] if not self.data[col].empty else "empty"
        dtype = self.data[col].dtype
        unique_count = self.data[col].nunique()
        
        self.logger.info(f"特征列「{col}」- 类型: {dtype}, 样例值: {sample_value}, 唯一值数量: {unique_count}")

    def _load_csv(self):
        """加载CSV文件"""
        try:
            # 1. 编码检测
            with open(self.file_path, 'rb') as f:
                raw_data = f.read(4096)
            detection_result = chardet.detect(raw_data)
            detected_encoding = detection_result['encoding']
            confidence = detection_result['confidence']
            self.logger.info(f"检测到文件编码：{detected_encoding}（可信度：{confidence:.2f}）")

            # 设置编码优先级：如果可信度低于0.99，优先使用UTF-8
            encodings_to_try = []
            if confidence >= 0.99:
                encodings_to_try = [detected_encoding, 'utf-8', 'gbk', 'utf-8-sig']
                self.logger.info(f"可信度高，优先使用检测到的编码：{detected_encoding}")
            else:
                encodings_to_try = ['utf-8',  'gbk', 'utf-8-sig', detected_encoding]
                self.logger.info(f"可信度低，优先使用UTF-8编码")

            encodings_to_try = list(dict.fromkeys(encodings_to_try))

            self.first_header_row = None
            successful_encoding = None
            has_double_header = False
            total_rows = 0
            columns = None

            # 2. 确定文件总行数和有效编码
            for encoding in encodings_to_try:
                try:
                    with open(self.file_path, 'r', encoding=encoding) as f:
                        total_rows = sum(1 for _ in f)  # 快速统计总行数
                    successful_encoding = encoding
                    break
                except Exception as e:
                    self.logger.debug(f"编码 {encoding} 检测失败：{str(e)}")

            if not successful_encoding:
                self.logger.error("所有编码尝试均失败，无法读取CSV文件")
                return False

            # 3. 表头检测
            with open(self.file_path, 'r', encoding=successful_encoding) as f:
                reader = csv.reader(f)
                first_row = next(reader)
                second_row = next(reader)

            def is_header_row(row):
                # 表头通常不包含纯数值（整数/小数）
                has_numeric = any(
                    str(cell).strip().replace('.', '', 1).isdigit()  # 允许小数点（判断是否为数值）
                    for cell in row
                    if not pd.isna(cell) and len(str(cell).strip()) > 0
                )
                # 如果包含数值，大概率不是表头
                if has_numeric:
                    return False
                # 保留原有判断条件
                return any(len(str(cell).strip()) > 0 and not str(cell).strip().isdigit() for cell in row)

            has_double_header = is_header_row(first_row) and is_header_row(second_row)
            columns = second_row if has_double_header else first_row
            data_start_row = 2 if has_double_header else 1
            total_data_rows = total_rows - data_start_row

            self.logger.info(f"CSV文件信息：共{total_rows}行，数据行{total_data_rows}行")
            if has_double_header:
                self.first_header_row = first_row
                self.logger.info("检测到双重表头，使用第二行作为实际表头")

            # 4. 分块并行读取
            cpu_count = multiprocessing.cpu_count()
            chunk_size = 500_000  # 每块50万行（可根据内存调整）
            num_chunks = (total_data_rows + chunk_size - 1) // chunk_size

            # 触发并行的条件
            parallel_trigger = (total_data_rows > 1_000_000) or (num_chunks > 3)

            if parallel_trigger:
                self.logger.info(f"启用并行读取：{cpu_count}核，处理{num_chunks}个分块...")
                start_time = time.time()

                # 准备分块任务
                tasks = []
                for i in range(num_chunks):
                    start_row = data_start_row + i * chunk_size
                    # 最后一块可能不足chunk_size
                    actual_chunk_size = min(chunk_size, total_data_rows - i * chunk_size)
                    tasks.append((
                        self.file_path,
                        successful_encoding,
                        None,  # 读取所有列，后续再过滤
                        (start_row, actual_chunk_size),
                        self.logger.name,
                        has_double_header
                    ))

                # 多进程读取
                dfs_chunks = []
                with ProcessPoolExecutor(max_workers=cpu_count) as executor:
                    future_to_task = {executor.submit(self.read_csv_chunk, task): task for task in tasks}
                    for idx, future in enumerate(as_completed(future_to_task), 1):
                        task = future_to_task[future]
                        start_row = task[3][0]
                        try:
                            df_chunk = future.result()
                            if df_chunk is not None and not df_chunk.empty:
                                # 矢量化设置列名
                                df_chunk.columns = columns
                                dfs_chunks.append(df_chunk)
                                # 进度日志
                                if idx % max(1, num_chunks // 10) == 0:
                                    progress = (idx / num_chunks) * 100
                                    self.logger.info(
                                        f"并行进度：{progress:.1f}%（{idx}/{num_chunks}个分块，已加载{len(dfs_chunks)}块）"
                                    )
                        except Exception as e:
                            self.logger.error(f"分块[{start_row}]处理失败：{str(e)}")

                if not dfs_chunks:
                    raise Exception("所有分块读取失败，无有效数据")

                # 合并分块（使用矢量化concat）
                self.data = pd.concat(dfs_chunks, ignore_index=True)
                self.logger.info(
                    f"并行读取完成：{len(self.data)}行，耗时{time.time() - start_time:.2f}秒"
                )

            else:
                # 小文件单进程读取（保留优化）
                self.logger.info("小文件，使用单进程读取...")
                start_time = time.time()
                if has_double_header:
                    self.data = pd.read_csv(
                        self.file_path,
                        encoding=successful_encoding,
                        header=1,
                        dtype=str,
                        engine='c'
                    )
                else:
                    self.data = pd.read_csv(
                        self.file_path,
                        encoding=successful_encoding,
                        dtype=object,
                        engine='c'
                    )
                self.logger.info(
                    f"单进程读取完成：{len(self.data)}行，耗时{time.time() - start_time:.2f}秒"
                )

            # 5. 矢量化类型转换（仅转换必要列）
            if self.time_column and self.time_column in self.data.columns:
                # 使用pandas矢量化函数转换时间列
                self.data[self.time_column] = pd.to_datetime(
                    self.data[self.time_column],
                    errors='coerce'
                )


            # 确保列名标准化
            self.data.columns = [str(col).strip() for col in self.data.columns]
            # 6. 在数据加载完成后，识别时间列和特征列
            self._identify_time_and_feature_columns()
            # 7. 现在可以安全地记录列类型信息
            self._log_column_types()

            return not self.data.empty

        except Exception as e:
            self.logger.error(f"CSV加载失败：{str(e)}", exc_info=True)
            return False

    def _load_parquet(self):
        """加载Parquet文件"""
        try:
            self.first_header_row = None  # 存储第一行表头（如果是双重表头）
            has_double_header = False
            temp_df = None
            original_columns = None  # 存储Parquet元数据中的原始列名

            # 1. 先读取前两行+获取元数据
            try:
                # 优先用pyarrow读取前两行
                parquet_file = pq.ParquetFile(self.file_path)
                # 尝试读取第一个非空行组的前2行
                first_table = None
                for i in range(min(3, parquet_file.num_row_groups)):
                    first_table = parquet_file.read_row_group(i)
                    if first_table.num_rows > 0:
                        break
                if first_table is not None and first_table.num_rows > 0:
                    temp_df = first_table.to_pandas().head(2)

                # 获取Parquet元数据中的原始列名
                dataset = pq.ParquetDataset(self.file_path, use_legacy_dataset=False)
                original_columns = dataset.schema.names  # 从元数据拿真实列名
                self.logger.debug(f"Parquet元数据原始列名：{original_columns}")

            except Exception as e:
                # 若pyarrow读取失败，降级用pandas
                self.logger.warning(f"pyarrow读取前两行失败，降级尝试pandas：{str(e)}")
                temp_df = pd.read_parquet(self.file_path, nrows=2)
                # 降级时从temp_df获取列名（作为原始列名替代）
                original_columns = temp_df.columns.tolist()

            # 2. 双重表头判断（传入原始列名，减少误判）
            if temp_df is not None and len(temp_df) >= 2:
                first_row = temp_df.iloc[0].tolist()
                second_row = temp_df.iloc[1].tolist()

                def is_header_row(row, column_names=None):
                    """优化后的表头判断：多特征+元数据匹配"""
                    # 特征1：非空单元格占比（表头通常无空值）
                    non_empty_count = sum(1 for cell in row if not pd.isna(cell) and len(str(cell).strip()) > 0)
                    if len(row) == 0 or non_empty_count / len(row) < 0.8:
                        return False

                    # 特征2：与Parquet原始列名匹配
                    if column_names:
                        # 统一转为字符串+小写，避免大小写/类型差异
                        row_str = [str(cell).strip().lower() for cell in row]
                        col_str = [str(col).strip().lower() for col in column_names]
                        # 重合度>50%，判定为表头（元数据是权威依据）
                        match_count = sum(1 for r, c in zip(row_str, col_str) if r == c)
                        if match_count / len(row) > 0.5:
                            return True

                    # 特征3：数据类型分布（表头多为字符串，无纯数字）
                    string_count = sum(1 for cell in row if isinstance(cell, str) or
                                       (isinstance(cell, (int, float)) and not str(cell).strip().isdigit()))
                    # 字符串占比>70%且无纯数字单元格，判定为表头
                    return (string_count / len(row) > 0.7) and not any(
                        str(cell).strip().isdigit() for cell in row if not pd.isna(cell)
                    )

                # 传入原始列名判断，减少误判
                has_double_header = is_header_row(first_row, original_columns) and is_header_row(second_row,
                                                                                                 original_columns)

            # 3. 解析元数据（行组、行数等）
            dataset = pq.ParquetDataset(self.file_path, use_legacy_dataset=False)
            row_groups = dataset.fragments[0].row_groups
            num_row_groups = len(row_groups)
            estimated_total_rows = sum(rg.num_rows for rg in row_groups)

            # 4. 调整预估行数（若有双重表头）
            if has_double_header:
                estimated_total_rows -= 2  # 减去表头行
                self.first_header_row = first_row
                self.logger.info("检测到双重表头，将使用第二行作为实际表头（已结合元数据校验）")

            cpu_count = multiprocessing.cpu_count()
            self.logger.info(f"Parquet文件元信息：{num_row_groups}个行组，预估{estimated_total_rows}行")

            # 5. 决定是否并行加载
            parallel_trigger = (estimated_total_rows > 1_000_000) or (num_row_groups > 3)
            all_columns = original_columns if not self.target_columns else self.target_columns

            if parallel_trigger:
                self.logger.info(f"启用并行读取：{cpu_count}核，处理{num_row_groups}个行组...")
                start_time = time.time()

                # 准备任务（传递双重表头标记）
                tasks = [
                    (self.file_path, all_columns, idx, self.logger.name, has_double_header)
                    for idx in range(num_row_groups)
                ]

                # 多进程读取
                dfs_chunks = []
                with ProcessPoolExecutor(max_workers=cpu_count) as executor:
                    future_to_task = {executor.submit(self.read_chunk, task): task for task in tasks}
                    for idx, future in enumerate(as_completed(future_to_task), 1):
                        task = future_to_task[future]
                        row_group_idx = task[2]
                        try:
                            df_chunk = future.result()
                            if df_chunk is not None and not df_chunk.empty:
                                dfs_chunks.append(df_chunk)
                                # 进度日志（每完成10%打印一次）
                                if idx % max(1, num_row_groups // 10) == 0:
                                    progress = (idx / num_row_groups) * 100
                                    self.logger.info(
                                        f"并行进度：{progress:.1f}%（{idx}/{num_row_groups}个行组，已加载{len(dfs_chunks)}块）"
                                    )
                        except Exception as e:
                            self.logger.error(f"行组{row_group_idx}任务执行失败：{str(e)}")

                if not dfs_chunks:
                    raise Exception("所有行组读取失败，无有效数据")

                # 合并数据
                self.data = pd.concat(dfs_chunks, ignore_index=True)

            else:
                # 单进程读取（小文件优化）
                self.logger.info("小文件，使用单进程读取...")
                start_time = time.time()
                self.data = pd.read_parquet(
                    self.file_path,
                    engine="pyarrow",
                    memory_map=True
                )
                self.logger.info(
                    f"单进程读取完成：{len(self.data)}行、{len(self.data.columns)}列，耗时{time.time() - start_time:.2f}秒"
                )

            # 6. 统一处理双重表头（并行/单进程通用，强制列名为字符串）
            if has_double_header and temp_df is not None and len(temp_df) >= 2:
                # 强制将新列名转为字符串
                new_columns = [str(col).strip() for col in temp_df.iloc[1].tolist()]
                # 校验列名数量匹配（避免索引越界）
                if len(new_columns) == len(self.data.columns):
                    self.data = self.data.iloc[2:].copy()  # 跳过前两行表头
                    self.data.columns = new_columns  # 应用新列名
                    self.logger.info(f"双重表头处理完成：列名已转为字符串，数据行从第3行开始")
                else:
                    self.logger.warning(
                        f"双重表头列数（{len(new_columns)}）与数据列数（{len(self.data.columns)}）不匹配，取消表头替换")
                    has_double_header = False

            # 7. 时间列排序（若指定）
            if self.time_column and self.time_column in self.data.columns:
                self.data = self.data.sort_values(by=self.time_column, ignore_index=True)
                self.logger.info(f"已按时间列「{self.time_column}」排序")

            # 最终确保所有列名为字符串
            self.data.columns = [str(col).strip() for col in self.data.columns]
            return not self.data.empty

        except ImportError:
            # PyArrow未安装，降级用fastparquet
            self.logger.warning("PyArrow未安装，降级使用fastparquet引擎读取...")
            self.data = pd.read_parquet(self.file_path, engine="fastparquet")
            # 降级时也确保列名为字符串
            self.data.columns = [str(col).strip() for col in self.data.columns]
            return not self.data.empty
        except Exception as e:
            # 并行加载失败，尝试基础加载
            self.logger.error(f"并行读取失败，尝试基础加载：{str(e)}")
            self.data = pd.read_parquet(self.file_path)
            # 基础加载也确保列名为字符串
            self.data.columns = [str(col).strip() for col in self.data.columns]
            return not self.data.empty

    def _identify_time_and_feature_columns(self):
        """自动识别时间列和特征列"""
        # 自动识别时间列
        if not self.time_column:
            time_keywords = ["time", "date", "timestamp", "日期", "时刻", "时间","时间戳"]
            for col in self.data.columns:
                if any(keyword in col.lower() for keyword in time_keywords):
                    self.time_column = col
                    break
            if not self.time_column and not self.data.empty:
                self.time_column = self.data.columns[0]
        self.logger.info(f"自动识别时间列为：{self.time_column}")

        # 识别特征列
        self.feature_columns = [col for col in self.data.columns if col != self.time_column]
        self.logger.info(f"自动识别特征列为：{', '.join(self.feature_columns)}")

        # 处理目标列
        if self.target_columns is None:
            self.target_columns = self.feature_columns

    def _init_checkers(self):
        """延迟初始化子检查器"""
        self.format_checker = TimeFormatChecker(self)
        self.uniqueness_checker = TimestampUniquenessChecker(self)
        self.integrity_checker = DataIntegrityChecker(self)
        self.logger.debug("子检查器初始化完成")

    def _convert_special_types(self, data):
        """转换特殊类型为Python原生类型"""
        if isinstance(data, dict):
            return {k: self._convert_special_types(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._convert_special_types(item) for item in data]
        elif isinstance(data, (np.integer, np.int64, np.int32)):
            return int(data)
        elif isinstance(data, (np.floating, np.float64, np.float32)):
            return float(data)
        elif pd.isna(data):
            return None
        else:
            return data

    def save_results(self):
        """保存检测结果到JSON文件"""
        try:
            result_file = os.path.join(
                self.output_dir, f"检测结果_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            )
            converted_results = self._convert_special_types(self.results)
            with open(result_file, "w", encoding="utf-8") as f:
                json.dump(converted_results, f, ensure_ascii=False, indent=2)
            self.logger.info(f"检测结果已保存到：{result_file}")
        except Exception as e:
            self.logger.error(f"保存结果失败：{str(e)}")

    def save_processed_data(self):
        """保存处理后的DataFrame，保持原始文件格式"""
        try:
            if self.processed_data is None or self.processed_data.empty:
                self.logger.warning("没有可保存的处理后数据")
                return None

            base_name = os.path.splitext(os.path.basename(self.file_path))[0] if self.file_path else "processed_data"
            output_file = os.path.join(
                self.output_dir, f"{base_name}_processed{self.original_file_ext}"
            )

            if self.original_file_ext == ".csv":
                self.processed_data.to_csv(output_file, index=False, encoding="utf-8-sig")
            elif self.original_file_ext == ".parquet":
                self.processed_data.to_parquet(output_file, engine="pyarrow")

            self.logger.info(f"处理后的数据已保存到：{output_file}")
            return output_file
        except Exception as e:
            self.logger.error(f"保存处理后数据失败：{str(e)}")
            return None
    

    def _split_data_into_chunks(self, chunk_size=100000):
        """将数据按指定大小分块"""
        chunks = self.split_dataframe(self.processed_data, chunk_size)
        self.logger.info(f"数据分块完成：共{len(chunks)}块，每块最大{chunk_size}行")
        return chunks

    def run_all_checks(self):
        """运行所有检测：规范性→唯一性→完整性，最后保存数据"""
        self.logger.info("\n" + "=" * 25 + " 开始全流程检测 " + "=" * 25)
        if not self.load_data():
            return None, None

        self.start_time = time.time()

        # 1. 时间格式规范性检测
        self.logger.info("\n" + "=" * 25 + " 1. 时间格式规范性检测 " + "=" * 25)
        format_result = self.format_checker.run_check() if self.format_checker else {
            "检测结论": "失败：子检查器未初始化"
        }
        self.results["规范性检测结果"] = format_result

        # 2. 时间戳唯一性检测
        self.logger.info("\n" + "=" * 25 + " 2. 时间戳唯一性检测 " + "=" * 25)
        uniqueness_result = self.uniqueness_checker.run_check() if self.uniqueness_checker else {
            "检测结论": "失败：子检查器未初始化"
        }
        self.results["唯一性检测结果"] = uniqueness_result

        # 3. 数据完整性检测
        self.logger.info("\n" + "=" * 25 + " 3. 数据完整性检测 " + "=" * 25)
        integrity_result = self.integrity_checker.run_check() if self.integrity_checker else {
            "检测结论": "失败：子检查器未初始化"
        }
        self.results["完整性检测结果"] = integrity_result

        # 4. 保存结果和处理后的数据
        self.save_results()
        self.save_processed_data()

        self.end_time = time.time()
        self.logger.info(f" 全流程检测总计耗时:{round((self.end_time-self.start_time),4)}秒,{round((self.end_time-self.start_time) / 60 ,2)}分钟")

        self.logger.info("\n" + "=" * 25 + " 全流程检测完成！ " + "=" * 25)
        return self.processed_data, self.results, self.time_column
    
    

if __name__ == "__main__":
    # # 示例用法1：从文件加载
    file_path = "/home/5tpub1/lwx/数据工作流/123.csv"
    output_dir = "output_file"
    checker = DataQualityChecker(file_path=file_path, output_dir=output_dir)
    processed_df, results = checker.run_all_checks()


    # # 示例用法2：45服务器的csv文件  问题：文件中有字符串数据，读取数据时需指定列名
    # file_path = "/var/projectmnt/时序数据集_工业数据管理部/化工_华尔泰合成氨制气升级改造项目/解析数据/20250915/历史趋势/服务器/CA0_CS8_2024-10-01 03.16.21_2024-10-13 04.21.48_1.csv"
    # output_dir = "/home/xiatianhao/lzzzzz/output_file/"
    # checker = DataQualityChecker(file_path=file_path, output_dir=output_dir)
    # processed_df, results = checker.run_all_checks()


    # 示例用法2：从DataFrame加载
    # df = pd.read_csv("your_data.csv")
    # checker = DataQualityChecker(df=df, file_path="your_data.csv", output_dir=output_dir)
    # processed_df, results = checker.run_all_checks()