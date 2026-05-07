import pandas as pd
import os
import logging
import json
from datetime import datetime
import numpy as np
import chardet
from concurrent.futures import ProcessPoolExecutor, as_completed
import pyarrow.parquet as pq
import multiprocessing
import time
import sys
import csv
from collections import defaultdict
import gc
import psutil

# 导入子检查器（同一目录下，直接导入）
from .time_format_checker import TimeFormatChecker
from .timestamp_uniqueness_checker import TimestampUniquenessChecker
from .data_integrity_checker import DataIntegrityChecker

class DataQualityChecker:
    """数据质量检测主控制器"""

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
        self.first_header_row = None

        # 优化内存配置
        self.available_memory = self._get_available_memory()
        self.chunk_size = self._calculate_optimal_chunk_size()  # 动态计算分块大小
        self.max_memory_usage = 0.7
        self.memory_warning_threshold = 0.85

        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)

        # 获取基础文件名（不带后缀）
        self.base_name = self._get_base_name()

        # 初始化日志
        self.logger = self._setup_logger()

        # 子检查器
        self.format_checker = None
        self.uniqueness_checker = None
        self.integrity_checker = None
    
    def _get_base_name(self):
        """获取基础文件名（不带后缀）"""
        if self.file_path:
            return os.path.splitext(os.path.basename(self.file_path))[0]
        elif self.df is not None and self.file_path:
            return os.path.splitext(os.path.basename(self.file_path))[0]
        else:
            return "processed_data"

    def _calculate_optimal_chunk_size(self):
        """动态计算最优分块大小"""
        available_memory_gb = self.available_memory
        
        if available_memory_gb < 2:
            return 50000   # 2GB以下：5万行
        elif available_memory_gb < 4:
            return 100000  # 2-4GB：10万行
        elif available_memory_gb < 8:
            return 200000  # 4-8GB：20万行
        elif available_memory_gb < 16:
            return 500000  # 8-16GB：50万行
        else:
            return 1000000 # 16GB以上：100万行

    def _get_available_memory(self):
        """获取可用内存（GB）"""
        try:
            return psutil.virtual_memory().available / (1024 ** 3)
        except:
            return 8.0

    def _check_memory_usage(self, operation_name=""):
        """检查内存使用情况并返回状态"""
        try:
            memory_percent = psutil.virtual_memory().percent
            if memory_percent > self.memory_warning_threshold * 100:
                self.logger.warning(f"内存使用率较高 ({memory_percent:.1f}%) - {operation_name}")
                # 可以触发降级策略
                if memory_percent > 90:
                    return "critical"
            return memory_percent
        except Exception:
            self.logger.warning("无法获取内存使用信息")
            return 0

    def _setup_logger(self):
        """配置日志"""
        logger = logging.getLogger("数据检测日志")
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            # 如果指定了log_path，就使用指定的路径
            if self.log_path:
                # 如果log_path是目录，则在目录下拼接日志文件名
                if os.path.isdir(self.log_path):
                    base_name = os.path.splitext(os.path.basename(self.file_path))[0] if self.file_path else "data_check"
                    log_file = os.path.join(
                        self.log_path, f"{base_name}_检测日志_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
                    )
                else:
                    # 如果log_path是文件路径，直接使用
                    log_file = self.log_path
                
                # 确保日志文件目录存在
                log_dir = os.path.dirname(log_file)
                if log_dir:
                    os.makedirs(log_dir, exist_ok=True)
            else:
                # 如果没有指定log_path，就在output_dir下生成日志文件
                base_name = os.path.splitext(os.path.basename(self.file_path))[0] if self.file_path else "data_check"
                log_file = os.path.join(
                    self.output_dir, f"{base_name}_检测日志_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
                )
            console_handler = logging.StreamHandler()
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            console_handler.setFormatter(formatter)
            file_handler.setFormatter(formatter)
            logger.addHandler(console_handler)
            logger.addHandler(file_handler)

        return logger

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
                load_success = self._load_from_file()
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
        """从文件加载数据的具体实现"""
        if self.original_file_ext == ".csv":
            return self._load_csv()
        elif self.original_file_ext == ".parquet":
            return self._load_parquet()
        else:
            self.logger.error("只支持CSV和Parquet文件！")
            return False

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

            # 设置编码优先级
            encodings_to_try = []
            if confidence >= 0.99:
                encodings_to_try = [detected_encoding, 'utf-8', 'gbk', 'utf-8-sig']
            else:
                encodings_to_try = ['utf-8', 'gbk', 'utf-8-sig', detected_encoding]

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
                        total_rows = sum(1 for _ in f)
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
                has_numeric = any(
                    str(cell).strip().replace('.', '', 1).isdigit()
                    for cell in row
                    if not pd.isna(cell) and len(str(cell).strip()) > 0
                )
                if has_numeric:
                    return False
                return any(len(str(cell).strip()) > 0 and not str(cell).strip().isdigit() for cell in row)

            has_double_header = is_header_row(first_row) and is_header_row(second_row)
            columns = second_row if has_double_header else first_row
            data_start_row = 2 if has_double_header else 1
            total_data_rows = total_rows - data_start_row

            self.logger.info(f"CSV文件信息：共{total_rows}行，数据行{total_data_rows}行")
            if has_double_header:
                self.first_header_row = first_row
                self.logger.info("检测到双重表头，使用第二行作为实际表头")

            # 4. 根据文件大小决定加载策略
            file_size_mb = os.path.getsize(self.file_path) / (1024 ** 2)
            if file_size_mb > 500:  # 大于500MB使用分块加载
                return self._load_csv_chunked(successful_encoding, columns, has_double_header, total_data_rows, data_start_row)
            else:
                return self._load_csv_direct(successful_encoding, has_double_header)

        except Exception as e:
            self.logger.error(f"CSV加载失败：{str(e)}", exc_info=True)
            return False

    def _load_csv_chunked(self, encoding, columns, has_double_header, total_data_rows, data_start_row):
        """分块加载大CSV文件"""
        self.logger.info("使用分块加载大CSV文件...")
        start_time = time.time()

        chunks = []
        chunk_size = self.chunk_size
        num_chunks = (total_data_rows + chunk_size - 1) // chunk_size

        for i in range(num_chunks):
            start_row = data_start_row + i * chunk_size
            actual_chunk_size = min(chunk_size, total_data_rows - i * chunk_size)
            
            try:
                # 计算需要跳过的行数
                header_rows = 2 if has_double_header else 1
                skip_rows = start_row + header_rows if start_row == 0 else start_row

                chunk = pd.read_csv(
                    self.file_path,
                    encoding=encoding,
                    header=None,
                    skiprows=skip_rows,
                    nrows=actual_chunk_size,
                    dtype=str,
                    engine='c'
                )

                if not chunk.empty:
                    # 设置列名
                    chunk.columns = columns
                    chunks.append(chunk)

                # 进度日志
                if (i + 1) % max(1, num_chunks // 10) == 0:
                    progress = ((i + 1) / num_chunks) * 100
                    self.logger.info(f"CSV加载进度：{progress:.1f}% ({i + 1}/{num_chunks}块)")

                # 内存检查
                if (i + 1) % 5 == 0:
                    self._check_memory_usage("CSV分块加载中")

            except Exception as e:
                self.logger.error(f"CSV分块[{start_row}]读取失败：{str(e)}")

        if chunks:
            self.data = pd.concat(chunks, ignore_index=True)
            load_time = time.time() - start_time
            self.logger.info(f"CSV分块加载完成：{len(self.data)}行，耗时{load_time:.2f}秒")
            
            # 处理时间列
            if self.time_column and self.time_column in self.data.columns:
                self.data[self.time_column] = pd.to_datetime(
                    self.data[self.time_column], errors='coerce'
                )
            
            # 确保列名标准化
            self.data.columns = [str(col).strip() for col in self.data.columns]
            return True
        else:
            self.logger.error("所有CSV分块读取失败")
            return False

    def _load_csv_direct(self, encoding, has_double_header):
        """直接加载小CSV文件"""
        self.logger.info("使用直接加载小CSV文件...")
        start_time = time.time()

        if has_double_header:
            self.data = pd.read_csv(
                self.file_path,
                encoding=encoding,
                header=1,
                dtype=str,
                engine='c'
            )
        else:
            self.data = pd.read_csv(
                self.file_path,
                encoding=encoding,
                dtype=object,
                engine='c'
            )

        load_time = time.time() - start_time
        self.logger.info(f"CSV直接加载完成：{len(self.data)}行，耗时{load_time:.2f}秒")

        # 处理时间列
        if self.time_column and self.time_column in self.data.columns:
            self.data[self.time_column] = pd.to_datetime(
                self.data[self.time_column], errors='coerce'
            )
        
        # 确保列名标准化
        self.data.columns = [str(col).strip() for col in self.data.columns]
        return True

    def _load_parquet(self):
        """Parquet加载主入口"""
        return self._load_parquet_streaming()
    
    def _load_parquet_streaming(self):
        """流式加载Parquet文件 - 完全使用单进程"""
        try:
            self.logger.info("开始单进程加载Parquet文件...")
            
            # 1. 读取文件元数据
            parquet_file = pq.ParquetFile(self.file_path)
            num_row_groups = parquet_file.num_row_groups
            total_rows = parquet_file.metadata.num_rows
            file_size_gb = os.path.getsize(self.file_path) / (1024 ** 3)
            
            self.logger.info(f"文件信息: {file_size_gb:.2f}GB, {num_row_groups}个行组, {total_rows}行")
            
            # 2. 根据文件大小决定策略
            if file_size_gb > 1 or num_row_groups > 10:  # 大于1GB或行组较多时使用流式
                return self._load_parquet_streaming_single(parquet_file, num_row_groups)
            else:  # 小文件直接加载
                return self._load_parquet_direct(parquet_file)

                
        except Exception as e:
            self.logger.error(f"Parquet加载失败: {str(e)}")
            return self._load_parquet_fallback()

    def _load_parquet_streaming_single(self, parquet_file, num_row_groups):
        """单进程流式处理 - 避免任何并行开销"""
        self.logger.info("使用单进程流式处理...")
        start_time = time.time()
        
        chunks = []
        total_loaded_rows = 0
        
        for i in range(num_row_groups):
            try:
                # 直接读取行组
                table = parquet_file.read_row_group(i, columns=self.target_columns)
                df_chunk = table.to_pandas()
                chunks.append(df_chunk)
                total_loaded_rows += len(df_chunk)
                
                # 进度日志 - 每10%或每10个行组记录一次
                if (i + 1) % max(1, min(10, num_row_groups // 10)) == 0:
                    progress = ((i + 1) / num_row_groups) * 100
                    elapsed_time = time.time() - start_time
                    speed = total_loaded_rows / elapsed_time if elapsed_time > 0 else 0
                    self.logger.info(f"处理进度: {progress:.1f}% ({i + 1}/{num_row_groups}行组), "
                                f"已加载 {total_loaded_rows}行, 速度: {speed:.0f}行/秒")
                
                # 定期合并避免内存碎片 - 每5个块合并一次
                if len(chunks) >= 5:
                    merged_chunk = pd.concat(chunks, ignore_index=True, copy=False)
                    chunks = [merged_chunk]
                    gc.collect()
                    
                # 内存检查
                if (i + 1) % 10 == 0:
                    memory_usage = self._check_memory_usage(f"处理行组 {i + 1}")
                    if memory_usage > 80:
                        self.logger.warning("内存使用较高，强制垃圾回收")
                        gc.collect()
                        
            except Exception as e:
                self.logger.error(f"行组 {i} 读取失败: {str(e)}")
                continue
        
        # 最终合并
        if chunks:
            self.logger.info("正在合并最终数据...")
            if len(chunks) > 1:
                self.data = pd.concat(chunks, ignore_index=True, copy=False)
            else:
                self.data = chunks[0]
            
            load_time = time.time() - start_time
            speed = len(self.data) / load_time if load_time > 0 else 0
            self.logger.info(f"流式加载完成: {len(self.data)}行, 耗时{load_time:.2f}秒, 速度: {speed:.0f}行/秒")
            return True
        
        self.logger.error("没有成功加载任何数据")
        return False

    def _load_parquet_direct(self, parquet_file):
        """直接加载小文件"""
        self.logger.info("直接加载Parquet文件...")
        start_time = time.time()
        
        try:
            # 一次性读取所有数据
            self.data = parquet_file.read(columns=self.target_columns).to_pandas()
            load_time = time.time() - start_time
            speed = len(self.data) / load_time if load_time > 0 else 0
            self.logger.info(f"直接加载完成: {len(self.data)}行, 耗时{load_time:.2f}秒, "
                        f"速度: {speed:.0f}行/秒")
            return True
        except Exception as e:
            self.logger.error(f"直接加载失败: {str(e)}")
            # 尝试降级方案
            return self._load_parquet_fallback()

    # def _load_parquet_fallback(self):
    #     """降级方案 - 使用pandas直接加载"""
    #     try:
    #         self.logger.info("使用pandas直接加载降级方案...")
    #         start_time = time.time()
            
    #         file_size_gb = os.path.getsize(self.file_path) / (1024 ** 3)
            
    #         if file_size_gb > 2:
    #             # 对于大文件，使用迭代器分块读取
    #             self.logger.info("使用分块迭代读取...")
    #             chunks = []
                
    #             for i, chunk in enumerate(pd.read_parquet(self.file_path, engine='pyarrow', chunksize=100000)):
    #                 chunks.append(chunk)
                    
    #                 if len(chunks) >= 5:
    #                     merged = pd.concat(chunks, ignore_index=True, copy=False)
    #                     chunks = [merged]
    #                     gc.collect()
                    
    #                 if (i + 1) % 10 == 0:
    #                     self.logger.info(f"已读取 {i + 1} 个数据块")
    #                     self._check_memory_usage("分块读取中")
                
    #             if chunks:
    #                 self.data = pd.concat(chunks, ignore_index=True, copy=False) if len(chunks) > 1 else chunks[0]
    #             else:
    #                 self.data = pd.read_parquet(self.file_path, engine='pyarrow')
    #         else:
    #             # 小文件直接读取
    #             self.data = pd.read_parquet(self.file_path, engine='pyarrow')
            
    #         load_time = time.time() - start_time
    #         self.logger.info(f"降级方案加载完成: {len(self.data)}行, 耗时{load_time:.2f}秒")
    #         return True
            
    #     except Exception as e:
    #         self.logger.error(f"降级方案失败: {str(e)}")
    #         return False

    def _process_row_group_batch(self, parquet_file, start_idx, end_idx):
        """处理行组批次 - 减少进程间通信"""
        chunks = []
        
        for i in range(start_idx, end_idx):
            try:
                # 直接读取行组，避免进程间通信
                table = parquet_file.read_row_group(i, columns=self.target_columns)
                df_chunk = table.to_pandas()
                
                # 不在这里优化数据类型，减少计算开销
                chunks.append(df_chunk)
                
                # 每处理几个行组就检查内存
                if (i - start_idx) % 5 == 0:
                    self._check_memory_usage(f"处理行组 {i}")
                    
            except Exception as e:
                self.logger.error(f"行组 {i} 读取失败: {str(e)}")
        
        return chunks

    def _load_parquet_parallel_optimized(self, parquet_file, num_row_groups, total_rows):
        """优化的小文件并行加载"""
        self.logger.info("使用优化并行加载...")
        start_time = time.time()
        
        # 动态调整并行度
        available_memory_gb = self.available_memory
        max_workers = min(multiprocessing.cpu_count(), 4)  # 限制最大并行度
        
        if available_memory_gb < 4:
            max_workers = min(max_workers, 2)
        
        self.logger.info(f"使用 {max_workers} 个进程并行加载")
        
        # 准备任务
        tasks = [
            (self.file_path, self.target_columns, i, self.logger.name, False)
            for i in range(num_row_groups)
        ]
        
        # 分批处理任务，避免内存峰值
        batch_size = max(1, len(tasks) // (max_workers * 2))
        all_chunks = []
        
        for i in range(0, len(tasks), batch_size):
            batch_tasks = tasks[i:i + batch_size]
            
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(self._read_chunk_optimized, task): task for task in batch_tasks}
                
                for future in as_completed(futures):
                    try:
                        df_chunk = future.result(timeout=300)  # 5分钟超时
                        if df_chunk is not None and not df_chunk.empty:
                            all_chunks.append(df_chunk)
                    except Exception as e:
                        self.logger.error(f"任务执行失败: {str(e)}")
            
            # 批次完成后立即清理
            if len(all_chunks) >= max_workers * 2:
                all_chunks = self._merge_chunks_optimized(all_chunks)
                gc.collect()
        
        # 最终合并
        if all_chunks:
            self.data = pd.concat(all_chunks, ignore_index=True, copy=False)
            self.data = self._optimize_dataframe_dtypes_final(self.data)
            load_time = time.time() - start_time
            self.logger.info(f"并行加载完成: {len(self.data)}行, 耗时{load_time:.2f}秒")
            return True
        
        return False

    def _read_chunk_optimized(self, task):
        """行组读取 - 减少内存操作"""
        file_path, columns, row_group_idx, logger_name, has_double_header = task
        logger = logging.getLogger(logger_name)

        try:
            parquet_file = pq.ParquetFile(file_path)
            table = parquet_file.read_row_group(row_group_idx, columns=columns)
            df = table.to_pandas()

            # 跳过双重表头处理（如果不需要）
            if row_group_idx == 0 and has_double_header and len(df) >= 2:
                df = df.iloc[2:].reset_index(drop=True)

            # 不在这里优化数据类型，减少计算开销
            return df
            
        except Exception as e:
            logger.error(f"行组{row_group_idx}读取失败：{str(e)}")
            return None

    def _merge_chunks_optimized(self, chunks):
        """优化数据块合并 - 减少内存复制"""
        if len(chunks) <= 1:
            return chunks
        
        try:
            # 使用更高效的方式合并
            merged = pd.concat(chunks, ignore_index=True, copy=False)
            
            # 清理原块释放内存
            for chunk in chunks:
                del chunk
            chunks.clear()
            
            gc.collect()
            return [merged]
            
        except Exception as e:
            self.logger.warning(f"块合并失败: {str(e)}")
            return chunks

    def _optimize_dataframe_dtypes_final(self, df):
        """最终优化数据类型 - 只在最终合并后执行一次"""
        try:
            memory_before = df.memory_usage(deep=True).sum() / 1024 ** 2
            
            for col in df.columns:
                col_type = df[col].dtype
                
                # 只对数值类型进行优化，字符串类型保持原样避免性能问题
                if np.issubdtype(col_type, np.number):
                    c_min = df[col].min()
                    c_max = df[col].max()
                    
                    if np.issubdtype(col_type, np.integer):
                        # 整数类型优化逻辑保持不变
                        if c_min > 0:
                            if c_max < 255:
                                df[col] = df[col].astype(np.uint8)
                            elif c_max < 65535:
                                df[col] = df[col].astype(np.uint16)
                            elif c_max < 4294967295:
                                df[col] = df[col].astype(np.uint32)
                        else:
                            if c_min > -128 and c_max < 127:
                                df[col] = df[col].astype(np.int8)
                            elif c_min > -32768 and c_max < 32767:
                                df[col] = df[col].astype(np.int16)
                    
                    elif np.issubdtype(col_type, np.floating):
                        df[col] = df[col].astype(np.float32)
            
            memory_after = df.memory_usage(deep=True).sum() / 1024 ** 2
            reduction = ((memory_before - memory_after) / memory_before) * 100
            
            if reduction > 5:
                self.logger.info(f"最终数据类型优化: {memory_before:.1f}MB -> {memory_after:.1f}MB (节省 {reduction:.1f}%)")
            
            return df
            
        except Exception as e:
            self.logger.warning(f"最终数据类型优化失败: {str(e)}")
            return df

    def _load_parquet_fallback(self):
        """降级方案 - 使用pandas直接加载"""
        try:
            self.logger.info("使用降级方案加载...")
            start_time = time.time()
            
            # 对于超大文件，使用迭代器
            file_size_gb = os.path.getsize(self.file_path) / (1024 ** 3)
            if file_size_gb > 2:
                self.logger.info("使用分块迭代读取...")
                chunks = []
                
                for chunk in pd.read_parquet(self.file_path, engine='pyarrow', chunksize=100000):
                    chunks.append(chunk)
                    
                    if len(chunks) >= 10:
                        chunks = self._merge_chunks_optimized(chunks)
                    
                    self._check_memory_usage("分块读取中")
                
                if chunks:
                    self.data = pd.concat(chunks, ignore_index=True, copy=False)
                else:
                    self.data = pd.read_parquet(self.file_path, engine='pyarrow')
            else:
                self.data = pd.read_parquet(self.file_path, engine='pyarrow')
            
            self.data = self._optimize_dataframe_dtypes_final(self.data)
            load_time = time.time() - start_time
            self.logger.info(f"降级方案加载完成: {len(self.data)}行, 耗时{load_time:.2f}秒")
            return True
            
        except Exception as e:
            self.logger.error(f"降级方案失败: {str(e)}")
            return False

    def _identify_time_and_feature_columns(self):
        """自动识别时间列和特征列"""
        # 自动识别时间列
        if not self.time_column:
            time_keywords = ["time", "date", "timestamp", "日期", "时刻", "时间", "时间戳"]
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

    def _log_column_types(self):
        """记录各列的数据类型信息"""
        if self.time_column and self.time_column in self.data.columns and not self.data[self.time_column].empty:
            time_col_type = type(self.data[self.time_column].iloc[0])
            self.logger.info(f"时间列「{self.time_column}」类型：{time_col_type}")

        for col in self.data.columns:
            if col == self.time_column:
                continue
            if not self.data[col].empty:
                sample_value = self.data[col].iloc[0]
                dtype = self.data[col].dtype
                unique_count = self.data[col].nunique()
                self.logger.info(f"特征列「{col}」- 类型: {dtype}, 样例值: {sample_value}, 唯一值数量: {unique_count}")

    def _init_checkers(self):
        """延迟初始化子检查器"""
        self.format_checker = TimeFormatChecker(self)
        self.uniqueness_checker = TimestampUniquenessChecker(self)
        self.integrity_checker = DataIntegrityChecker(self)
        self.logger.debug("子检查器初始化完成")

    def _convert_special_types(self, data):
        """转换特殊类型为Python原生类型"""
        if isinstance(data, dict):
            return {str(k): self._convert_special_types(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._convert_special_types(item) for item in data]
        elif isinstance(data, (np.integer, np.int64, np.int32, np.int16, np.int8)):
            return int(data)
        elif isinstance(data, (np.floating, np.float64, np.float32, np.float16)):
            return float(data)
        elif isinstance(data, (np.bool_)):
            return bool(data)
        elif pd.isna(data):
            return None
        elif hasattr(data, 'item'):
            try:
                return data.item()
            except:
                return str(data)
        else:
            return data

    def save_results(self):
        """保存检测结果到JSON文件"""
        try:
            result_file = os.path.join(
                self.output_dir, f"{self.base_name}_质量检测报告.json"
            )
            
            # 分批处理大结果集
            if sys.getsizeof(self.results) > 100 * 1024 * 1024:
                self._save_large_results(result_file)
            else:
                converted_results = self._convert_special_types(self.results)
                with open(result_file, "w", encoding="utf-8") as f:
                    json.dump(converted_results, f, ensure_ascii=False, indent=2)
                    
            self.logger.info(f"检测结果已保存到：{result_file}")
        except Exception as e:
            self.logger.error(f"保存结果失败：{str(e)}")

    def _save_large_results(self, result_file):
        """分批保存大结果集"""
        try:
            with open(result_file, "w", encoding="utf-8") as f:
                f.write('{\n')
                first_key = True
                
                for key, value in self.results.items():
                    if not first_key:
                        f.write(',\n')
                    first_key = False
                    
                    converted_value = self._convert_special_types(value)
                    key_str = json.dumps(str(key), ensure_ascii=False)
                    value_str = json.dumps(converted_value, ensure_ascii=False, indent=2)
                    
                    f.write(f'  {key_str}: {value_str}')
                    
                    if sys.getsizeof(converted_value) > 10 * 1024 * 1024:
                        f.flush()
                        gc.collect()
                        
                f.write('\n}')
        except Exception as e:
            raise e

    def save_processed_data(self):
        """保存处理后的DataFrame，保持原始文件格式"""
        try:
            if self.processed_data is None or self.processed_data.empty:
                self.logger.warning("没有可保存的处理后数据")
                return None

            # base_name = os.path.splitext(os.path.basename(self.file_path))[0] if self.file_path else "processed_data"
            output_file = os.path.join(
                self.output_dir, f"{self.base_name}_processed{self.original_file_ext}"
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

    def run_all_checks(self):
        """运行所有检测"""
        self.logger.info("\n" + "=" * 25 + " 开始全流程检测 " + "=" * 25)

        # 在检测前强制垃圾回收
        gc.collect()
        
        # 记录初始内存状态
        initial_memory = self._check_memory_usage("检测开始前")
        self.logger.info(f"初始内存使用率: {initial_memory:.1f}%")

        if not self.load_data():
            return None, None, None

        self.start_time = time.time()

        try:
            # 1. 时间格式规范性检测
            self.logger.info("\n" + "=" * 25 + " 1. 时间格式规范性检测 " + "=" * 25)
            format_result = self.format_checker.run_check() if self.format_checker else {
                "检测结论": "失败：子检查器未初始化"
            }
            self.results["规范性检测结果"] = format_result
            
            # 检测后立即清理
            gc.collect()

            # 检查规范性检测是否通过 - 检查"通过："前缀
            format_passed = format_result.get("检测结论", "").startswith("通过：")

            # 2. 时间戳唯一性检测
            self.logger.info("\n" + "=" * 25 + " 2. 时间戳唯一性检测 " + "=" * 25)
            uniqueness_result = self.uniqueness_checker.run_check() if self.uniqueness_checker else {
                "检测结论": "失败：子检查器未初始化"
            }
            self.results["唯一性检测结果"] = uniqueness_result

            # 检查唯一性检测是否通过 - 检查"通过："前缀
            uniqueness_passed = uniqueness_result.get("检测结论", "").startswith("通过：")
            
            # 检测后立即清理
            gc.collect()

            # 3. 数据完整性检测
            self.logger.info("\n" + "=" * 25 + " 3. 数据完整性检测 " + "=" * 25)
            integrity_result = self.integrity_checker.run_check() if self.integrity_checker else {
                "检测结论": "失败：子检查器未初始化"
            }
            self.results["完整性检测结果"] = integrity_result

            # 4. 保存结果和处理后的数据
            self.save_results()

            # 5. 只有在前两个检测中有不通过的情况时，才保存处理后的数据
            if not (format_passed and uniqueness_passed):
                self.logger.info("前两个检测中有未通过项，保存处理后的数据文件")
                self.save_processed_data()
            else:
                self.logger.info("✅ 时间格式规范性检测和时间戳唯一性检测均通过，不生成处理后的数据文件")
                # 使用原始数据作为处理后的数据返回
                self.processed_data = self.processed_data.copy()

            self.end_time = time.time()
            
            # 记录最终内存状态
            final_memory = self._check_memory_usage("检测完成后")
            self.logger.info(f"最终内存使用率: {final_memory:.1f}%")
            
            total_time = self.end_time - self.start_time
            self.logger.info(
                f"全流程检测总计耗时: {total_time:.2f}秒, {total_time/60:.2f}分钟")

            self.logger.info("\n" + "=" * 25 + " 全流程检测完成！ " + "=" * 25)

            # 最终清理
            gc.collect()
            
            return self.processed_data, self.results, self.time_column
        
        except Exception as e:
            self.logger.error(f"检测过程中出错：{str(e)}")
            # 出错时强制清理内存
            if hasattr(self, 'data'):
                del self.data
            if hasattr(self, 'processed_data'):
                del self.processed_data
            gc.collect()
            return None, None, None