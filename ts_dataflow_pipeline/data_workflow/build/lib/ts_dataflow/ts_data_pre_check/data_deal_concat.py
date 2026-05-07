#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CSVAggregator v3 (支持 CSV, Parquet, Excel 文件)

改动要点:
- 支持同时处理 CSV、Parquet 和 Excel 文件
- 改进时间列检测逻辑，支持更智能的识别
- 扫描输入目录时收集 *.csv, *.parquet, *.parq, *.xlsx, *.xls 文件
- 对于 Excel 文件，使用 pandas.read_excel 读取
"""

from pathlib import Path
import os
import json
import time
import gc
import pandas as pd
import numpy as np
from datetime import datetime, date

try:
    import chardet
except Exception:
    chardet = None

# optional pyarrow for parquet schema / faster read
try:
    import pyarrow.parquet as pq

    _HAS_PQ = True
except Exception:
    pq = None
    _HAS_PQ = False


class CSVAggregator:
    def __init__(self, csv_folder, output_dir, temp_dir=None, verbose=True, time_column='时间'):
        """
        Args:
            csv_folder: 源文件目录（支持 .csv, .parquet, .xlsx, .xls）
            output_dir: 输出 Parquet 与列名 txt 的目录
            temp_dir: 临时目录（目前用于缓存），默认使用系统临时目录子目录
            verbose: 是否输出日志
            time_column: 规范化时间列名（输出中所有时间列都会被重命名为这个值，默认 '时间'）
        """
        self.csv_folder = os.fspath(csv_folder)
        self.output_dir = os.fspath(output_dir)
        self.verbose = verbose
        self.time_column = time_column

        # 常见时间列别名（检测优先级从前往后）
        self.time_aliases = [
            self.time_column, 'time', 'timestamp', 'ts', 'date', 'datetime', '日期', '时间戳'
        ]

        if temp_dir is None:
            import tempfile
            self.temp_dir = os.path.join(tempfile.gettempdir(), "csv_aggregator_v3_temp")
        else:
            self.temp_dir = os.fspath(temp_dir)

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.temp_dir, exist_ok=True)

        # gather inputs (csv + parquet + excel)
        self.input_files = self._gather_input_files()
        # Will hold per-file detected encodings and header columns
        self.file_encoding = {}  # file_path -> encoding (for csv), None for parquet/excel
        self.file_type = {}  # file_path -> 'csv' or 'parquet' or 'excel'
        self.file_headers = {}  # file_path -> list of columns (normalized header names)
        self.file_headers_original = {}  # file_path -> list of original header names as in file
        self.file_original_to_normal = {}  # file_path -> { original_col_name: normalized_col_name }
        self.file_time_column = {}  # file_path -> original time column name (or None)
        if self.verbose:
            print(f"CSVAggregator v3 初始化:")
            print(f"  input_folder: {self.csv_folder}")
            print(f"  output_dir: {self.output_dir}")
            print(f"  temp_dir: {self.temp_dir}")
            print(f"  发现 输入 文件数 (csv+parquet+excel): {len(self.input_files)}")

    def _gather_input_files(self):
        p = Path(self.csv_folder)
        if not p.exists():
            if self.verbose:
                print(f"警告: 文件夹不存在: {self.csv_folder}")
            return []
        files = []
        # collect csv, parquet, and excel files
        for ext in ("*.csv", "*.parquet", "*.parq", "*.xlsx", "*.xls"):
            files.extend([str(x) for x in p.glob(ext) if x.is_file()])
        files = sorted(files)
        return files

    def _detect_encoding(self, file_path, sample_size=16384):
        """
        自动检测单个 CSV 文件的编码。
        返回 (encoding, confidence)；若检测失败返回 (None, 0.0)
        """
        if self.verbose:
            print(f"检测编码: {file_path}")
        try:
            with open(file_path, 'rb') as f:
                raw = f.read(sample_size)
        except Exception as e:
            if self.verbose:
                print(f"  无法读取文件字节用于检测: {e}")
            return None, 0.0

        if chardet:
            try:
                res = chardet.detect(raw)
                enc = res.get('encoding')
                conf = float(res.get('confidence') or 0.0)
                if self.verbose:
                    print(f"  chardet -> {enc} (conf={conf:.3f})")
                if enc and conf >= 0.6:
                    return enc, conf
            except Exception as e:
                if self.verbose:
                    print(f"  chardet 检测异常: {e}")

        for enc in ('utf-8', 'GB18030', 'gbk', 'latin1'):
            try:
                raw.decode(enc)
                if self.verbose:
                    print(f"  回退检测成功编码: {enc}")
                return enc, 0.0
            except Exception:
                continue

        if self.verbose:
            print("  未检测到合适编码")
        return None, 0.0

    def _read_header_for_file(self, file_path, ftype='csv', encoding=None):
        """
        读取文件的列头（原始列名），不加载数据行。
        对 CSV 使用 encoding 或尝试常见编码；对 Parquet 使用 pyarrow schema 或 pandas.read_parquet；
        对 Excel 使用 pandas.read_excel。
        返回原始列名列表。
        """
        if ftype == 'parquet':
            # try pyarrow first
            if _HAS_PQ:
                try:
                    pf = pq.ParquetFile(file_path)
                    return pf.schema.names
                except Exception:
                    # fallback to pandas
                    pass
            try:
                df0 = pd.read_parquet(file_path)
                return df0.columns.tolist()
            except Exception:
                if self.verbose:
                    print(f"  无法读取 Parquet 文件 {file_path} 的 header，返回空列表")
                return []
        elif ftype == 'excel':
            try:
                # 只读取第一行获取列名
                df0 = pd.read_excel(file_path, nrows=0)
                return df0.columns.tolist()
            except Exception as e:
                if self.verbose:
                    print(f"  无法读取 Excel 文件 {file_path} 的 header: {e}，返回空列表")
                return []
        else:
            # csv
            tried_enc = []
            if encoding:
                tried_enc.append(encoding)
                try:
                    df0 = pd.read_csv(file_path, encoding=encoding, nrows=0)
                    return df0.columns.tolist()
                except Exception:
                    pass
            for enc in ('utf-8', 'GB18030', 'gbk', 'latin1'):
                if enc in tried_enc:
                    continue
                try:
                    df0 = pd.read_csv(file_path, encoding=enc, nrows=0)
                    return df0.columns.tolist()
                except Exception:
                    continue
            try:
                df0 = pd.read_csv(file_path, nrows=0)
                return df0.columns.tolist()
            except Exception:
                if self.verbose:
                    print(f"  无法读取 CSV 文件 {file_path} 的 header，返回空列表")
                return []

    def _detect_time_column_in_headers(self, headers, file_path=None, ftype='csv'):
        """
        改进的时间列检测方法：
        1. 首先基于列名关键字匹配
        2. 对于部分文件，读取少量数据样本进行数据类型判断
        """
        if not headers:
            return None

        # 第一步：基于列名关键字的精确匹配和部分匹配
        lower_headers = {h: h.lower() for h in headers}

        # 精确匹配
        for alias in self.time_aliases:
            if not alias:
                continue
            alias_l = alias.lower()
            for orig, low in lower_headers.items():
                if low == alias_l:
                    return orig

        # 部分匹配（包含关键词）
        time_keywords = ['time', 'timestamp', 'date', 'datetime', '日期', '时间', '时刻', '时点',
                         'ctime', 'mtime', 'atime', '更新于', '创建于', '记录时间', '采集时间']
        for keyword in time_keywords:
            for orig, low in lower_headers.items():
                if keyword in low:
                    return orig

        # 第二步：如果文件较小且我们有文件路径，读取样本数据进行数据类型检测
        if file_path and ftype in ['csv', 'parquet', 'excel']:
            try:
                # 读取少量数据（最多10行）进行数据类型分析
                sample_size = 10
                if ftype == 'csv':
                    enc = self.file_encoding.get(file_path, 'utf-8')
                    try:
                        df_sample = pd.read_csv(file_path, encoding=enc, nrows=sample_size)
                    except:
                        df_sample = pd.read_csv(file_path, nrows=sample_size)
                elif ftype == 'parquet':
                    df_sample = pd.read_parquet(file_path)
                    if len(df_sample) > sample_size:
                        df_sample = df_sample.head(sample_size)
                elif ftype == 'excel':
                    df_sample = pd.read_excel(file_path, nrows=sample_size)

                # 分析每一列的数据类型，判断是否为时间类型
                for col in headers:
                    if col in df_sample.columns:
                        # 检查数据类型
                        dtype = df_sample[col].dtype

                        # 如果已经是 datetime 或 timestamp 类型
                        if pd.api.types.is_datetime64_any_dtype(dtype):
                            return col

                        # 检查数据样本中的值
                        sample_values = df_sample[col].dropna()
                        if len(sample_values) > 0:
                            # 尝试转换为日期时间
                            try:
                                # 如果是字符串，尝试解析
                                if isinstance(sample_values.iloc[0], str):
                                    # 检查常见的日期时间格式
                                    date_patterns = [
                                        r'\d{4}-\d{2}-\d{2}',
                                        r'\d{4}/\d{2}/\d{2}',
                                        r'\d{2}-\d{2}-\d{4}',
                                        r'\d{8}',
                                        r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}',
                                        r'\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}',
                                    ]
                                    import re
                                    for val in sample_values.head(5):
                                        if isinstance(val, str):
                                            for pattern in date_patterns:
                                                if re.match(pattern, val.strip()):
                                                    return col
                            except:
                                pass

                            # 如果是数字，检查是否可能是时间戳（10位秒级或13位毫秒级）
                            if pd.api.types.is_numeric_dtype(dtype):
                                sample_value = sample_values.iloc[0]
                                if isinstance(sample_value, (int, float)):
                                    # 10位秒级时间戳范围（2000-01-01 到 2100-01-01）
                                    if 946684800 < sample_value < 4102444800:
                                        return col
                                    # 13位毫秒级时间戳
                                    elif 946684800000 < sample_value < 4102444800000:
                                        return col

            except Exception as e:
                if self.verbose:
                    print(f"  时间列数据类型检测失败: {e}")

        # 第三步：模糊匹配（去除空格、特殊字符后匹配）
        for col in headers:
            col_clean = ''.join(c.lower() for c in col if c.isalnum() or c in ['_', '-'])
            for keyword in time_keywords:
                if keyword in col_clean:
                    return col

        return None

    def _analyze_column_for_time(self, series):
        """分析单个列是否为时间列"""
        if len(series) == 0:
            return False

        # 检查数据类型
        if pd.api.types.is_datetime64_any_dtype(series.dtype):
            return True

        # 检查样本数据
        sample = series.dropna().head(10)
        if len(sample) == 0:
            return False

        # 检查是否为时间戳数字
        if pd.api.types.is_numeric_dtype(series.dtype):
            first_val = sample.iloc[0]
            if isinstance(first_val, (int, float)):
                # 10位秒级时间戳（2000-2100年）
                if 946684800 <= first_val <= 4102444800:
                    return True
                # 13位毫秒级时间戳
                elif 946684800000 <= first_val <= 4102444800000:
                    return True

        # 检查字符串格式的日期
        first_val = sample.iloc[0]
        if isinstance(first_val, str):
            # 常见日期格式
            date_formats = [
                '%Y-%m-%d', '%Y/%m/%d', '%d-%m-%Y', '%d/%m/%Y',
                '%Y-%m-%d %H:%M:%S', '%Y/%m/%d %H:%M:%S',
                '%Y%m%d', '%Y%m%d %H%M%S',
                '%Y年%m月%d日', '%Y年%m月%d日 %H时%M分%S秒'
            ]

            for fmt in date_formats:
                try:
                    datetime.strptime(first_val.strip(), fmt)
                    return True
                except:
                    continue

        return False

    def scan_all_columns(self):
        """
        扫描所有文件（CSV, Parquet, Excel），收集 header、检测时间列并进行规范化。
        填充 internal maps 并返回规范化后全局唯一列名列表（首次出现顺序）。
        """
        if self.verbose:
            print("开始扫描所有输入文件的列名和编码...")

        unique_cols = []
        seen = set()

        for idx, file_path in enumerate(self.input_files, start=1):
            if self.verbose:
                print(f"[{idx}/{len(self.input_files)}] 处理: {file_path}")

            # 确定文件类型
            suffix = Path(file_path).suffix.lower()
            if suffix in ('.parquet', '.parq'):
                ftype = 'parquet'
            elif suffix in ('.xlsx', '.xls'):
                ftype = 'excel'
            else:
                ftype = 'csv'

            self.file_type[file_path] = ftype

            enc = None
            if ftype == 'csv':
                detected_enc, conf = self._detect_encoding(file_path)
                if detected_enc:
                    enc = detected_enc

            # read header
            headers_orig = self._read_header_for_file(file_path, ftype=ftype, encoding=enc)

            # determine chosen encoding for csv files (fallback)
            chosen_enc = enc
            if ftype == 'csv' and not chosen_enc:
                for try_enc in ('utf-8', 'GB18030', 'gbk', 'latin1'):
                    try:
                        pd.read_csv(file_path, encoding=try_enc, nrows=1)
                        chosen_enc = try_enc
                        break
                    except Exception:
                        continue
                if not chosen_enc:
                    chosen_enc = 'utf-8'

            self.file_encoding[file_path] = chosen_enc if ftype == 'csv' else None
            self.file_headers_original[file_path] = headers_orig

            # detect time column in this file
            time_orig = self._detect_time_column_in_headers(headers_orig, file_path, ftype)
            self.file_time_column[file_path] = time_orig

            # build original->normalized mapping
            orig_to_norm = {}
            normalized_headers = []
            for h in headers_orig:
                if h == time_orig:
                    norm = self.time_column
                else:
                    norm = h
                orig_to_norm[h] = norm
                normalized_headers.append(norm)

            self.file_original_to_normal[file_path] = orig_to_norm
            self.file_headers[file_path] = normalized_headers

            # merge normalized headers into unique_cols preserving order
            for col in normalized_headers:
                if col not in seen:
                    seen.add(col)
                    unique_cols.append(col)

        if self.verbose:
            print(f"扫描完成，发现总共 {len(unique_cols)} 个不重复列名（规范化后）")
            time_found_files = [f for f, t in self.file_time_column.items() if t]
            if time_found_files:
                print(f"  识别出时间列的文件数: {len(time_found_files)}，将以 '{self.time_column}' 作为规范化时间列名")
                for f in time_found_files[:5]:  # 只显示前5个
                    print(f"    - {os.path.basename(f)}: {self.file_time_column[f]}")
                if len(time_found_files) > 5:
                    print(f"    ... 还有 {len(time_found_files) - 5} 个文件")
            else:
                print(f"  未在任何文件中识别到时间列")

        return unique_cols

    def _partition_columns(self, columns, columns_per_parquet):
        if columns_per_parquet is None or columns_per_parquet >= len(columns):
            return [columns]
        groups = []
        for i in range(0, len(columns), columns_per_parquet):
            groups.append(columns[i:i + columns_per_parquet])
        return groups

    def _check_and_handle_duplicate_columns(self, df):
        if df is None:
            return df
        if df.columns.duplicated().any():
            dup = df.columns[df.columns.duplicated()].tolist()
            if self.verbose:
                print(f"  检测到重复列: {dup}，将保留第一个")
            df = df.loc[:, ~df.columns.duplicated()]
        return df

    def _read_file_data(self, file_path, usecols_original, ftype, enc, orig_to_norm, chunksize=None):
        """读取文件数据，支持分块读取"""
        if ftype == 'csv':
            if chunksize and chunksize > 0:
                return pd.read_csv(file_path, encoding=enc or 'utf-8', usecols=usecols_original, chunksize=chunksize)
            else:
                df = pd.read_csv(file_path, encoding=enc or 'utf-8', usecols=usecols_original)
                return [df]  # 返回列表以保持一致的接口
        elif ftype == 'parquet':
            engine = 'pyarrow' if _HAS_PQ else None
            df = pd.read_parquet(file_path, columns=usecols_original, engine=engine)
            return [df]
        elif ftype == 'excel':
            # Excel 文件通常不会太大，直接读取
            try:
                df = pd.read_excel(file_path, usecols=usecols_original)
                return [df]
            except Exception as e:
                # 如果列选择失败，尝试读取全部然后选择
                print(f"  读取 Excel 文件列失败，尝试完整读取: {e}")
                df = pd.read_excel(file_path)
                # 只保留需要的列
                available_cols = [col for col in usecols_original if col in df.columns]
                if available_cols:
                    df = df[available_cols]
                else:
                    df = pd.DataFrame()
                return [df]
            
    def _standardize_time_column(self, df, time_col_name):
        """
        标准化时间列：将字符串、数字时间戳统一转为 datetime64 类型
        """
        if time_col_name not in df.columns or df.empty:
            return df
        
        col = df[time_col_name]
        # 跳过已是 datetime 类型的列
        if pd.api.types.is_datetime64_any_dtype(col.dtype):
            return df
        
        # 处理数字类型（时间戳）
        if pd.api.types.is_numeric_dtype(col.dtype):
            try:
                # 尝试 13 位毫秒级时间戳
                df[time_col_name] = pd.to_datetime(col, unit='ms', errors='coerce')
                # 若转换后全是 NaT，尝试 10 位秒级时间戳
                if df[time_col_name].isna().all():
                    df[time_col_name] = pd.to_datetime(col, unit='s', errors='coerce')
            except:
                # 转换失败则转为字符串后再解析
                df[time_col_name] = pd.to_datetime(col.astype(str), errors='coerce')
        else:
            # 处理字符串类型
            df[time_col_name] = pd.to_datetime(col, errors='coerce')
        
        # 确保列类型为 datetime64[ns]
        df[time_col_name] = df[time_col_name].dt.tz_localize(None)  # 移除时区信息（避免冲突）
        return df

    def aggregate_by_column_groups(self,
                                   columns_per_parquet=500,
                                   rows_per_parquet=None,
                                   chunksize=None,
                                   compression='snappy',
                                   output_prefix='by_columns'):
        """
        主方法：按列名分组并从所有输入文件提取每组列写 Parquet。
        支持 CSV chunk 读取；Parquet 和 Excel 假定为较小文件，直接按需读取列。
        """
        start_time = time.time()
        unique_columns = self.scan_all_columns()
        if not unique_columns:
            if self.verbose:
                print("没有发现任何列，退出聚合。")
            return []

        groups = self._partition_columns(unique_columns, columns_per_parquet)
        if self.verbose:
            print(f"将 {len(unique_columns)} 列分成 {len(groups)} 组（每组最多 {columns_per_parquet} 列）")

        outputs = []
        total_groups = len(groups)
        any_time_detected = any(v is not None for v in self.file_time_column.values())

        for gidx, cols_group in enumerate(groups, start=1):
            if self.verbose:
                print(f"\n处理列组 {gidx}/{total_groups}，列数={len(cols_group)}")

            if any_time_detected:
                if self.time_column not in cols_group:
                    cols_group_with_time = [self.time_column] + cols_group
                else:
                    cols_group_with_time = cols_group
            else:
                cols_group_with_time = cols_group

            buffer_dfs = []
            buffer_rows = 0
            part_idx = 1

            for fidx, file_path in enumerate(self.input_files, start=1):
                ftype = self.file_type.get(file_path, 'csv')
                file_cols_normalized = self.file_headers.get(file_path, [])
                intersect_norm = [c for c in cols_group_with_time if c in file_cols_normalized]
                if not intersect_norm:
                    if self.verbose:
                        print(f"  [{fidx}/{len(self.input_files)}] {os.path.basename(file_path)}: 无需该组列，跳过")
                    continue

                enc = self.file_encoding.get(file_path, None)
                orig_to_norm = self.file_original_to_normal.get(file_path, {})
                # build normalized->original map (pick first original when collisions)
                norm_to_orig = {}
                for orig, norm in orig_to_norm.items():
                    if norm not in norm_to_orig:
                        norm_to_orig[norm] = orig
                usecols_original = [norm_to_orig.get(n, n) for n in intersect_norm]

                if self.verbose:
                    print(
                        f"  [{fidx}/{len(self.input_files)}] 从 {os.path.basename(file_path)} 读取 (type={ftype}) 原始列: {usecols_original} -> 规范化为 {intersect_norm}")

                try:
                    # 读取数据（可能分块）
                    data_chunks = self._read_file_data(
                        file_path, usecols_original, ftype, enc, orig_to_norm, chunksize
                    )

                    for chunk in data_chunks:
                        # rename to normalized
                        rename_map = {orig: orig_to_norm.get(orig, orig) for orig in chunk.columns.tolist()}
                        chunk.rename(columns=rename_map, inplace=True)
                        chunk = self._check_and_handle_duplicate_columns(chunk)
                        # 标准化时间列
                        if any_time_detected and self.time_column in chunk.columns:
                            chunk = self._standardize_time_column(chunk, self.time_column)
                        buffer_dfs.append(chunk)
                        buffer_rows += len(chunk)

                        # 检查是否需要写出
                        if rows_per_parquet and buffer_rows >= rows_per_parquet:
                            self._flush_buffer(buffer_dfs, buffer_rows, gidx, part_idx,
                                               output_prefix, compression, outputs)
                            buffer_dfs = []
                            buffer_rows = 0
                            part_idx += 1
                            gc.collect()

                except Exception as e:
                    print(f"    读取 {file_path} 时出错: {e}, 跳过此文件块")
                    continue

            # flush remaining buffers for this group
            if buffer_dfs:
                self._flush_buffer(buffer_dfs, buffer_rows, gidx, part_idx,
                                   output_prefix, compression, outputs, final=True)
                buffer_dfs = []
                buffer_rows = 0
                gc.collect()
            else:
                if self.verbose:
                    print(f"  组 {gidx} 无剩余数据，跳过写入")

        elapsed = time.time() - start_time
        if self.verbose:
            print(f"\n全部列组处理完成，共生成 {len(outputs)} 个 Parquet 文件，耗时 {elapsed:.2f}s")
        return outputs

    def _flush_buffer(self, buffer_dfs, buffer_rows, gidx, part_idx, output_prefix, compression, outputs, final=False):
        out_base = os.path.join(self.output_dir, f"{output_prefix}_group{gidx}_part{part_idx}")
        try:
            concat_df = pd.concat(buffer_dfs, ignore_index=True, sort=False)
            concat_df = concat_df.loc[:, ~concat_df.columns.duplicated()]
            
            # 新增：最终校验时间列类型
            any_time_detected = any(v is not None for v in self.file_time_column.values())
            if any_time_detected and self.time_column in concat_df.columns:
                concat_df[self.time_column] = pd.to_datetime(concat_df[self.time_column], errors='coerce').dt.tz_localize(None)
            
            # 写入 Parquet（指定时间列类型）
            parquet_path = out_base + ".parquet"
            cols_txt = out_base + ".columns.txt"
            
            dtype_map = {}
            if any_time_detected and self.time_column in concat_df.columns:
                dtype_map[self.time_column] = 'datetime64[ns]'
            
            concat_df.to_parquet(
                parquet_path,
                index=False,
                compression=compression,
                engine='pyarrow'
            )
            
            with open(cols_txt, 'w', encoding='utf-8') as f:
                json.dump([str(c) for c in concat_df.columns.tolist()], f, ensure_ascii=False, indent=2)
            outputs.append((parquet_path, cols_txt))
            if self.verbose:
                if final:
                    print(f"  最终写出 {parquet_path} ({len(concat_df)} 行, {len(concat_df.columns)} 列)")
                else:
                    print(f"    写出 {parquet_path} ({len(concat_df)} 行, {len(concat_df.columns)} 列)")
        except Exception as e:
            print(f"    写出 Parquet 失败: {e}")


# Example usage in main
def main():
    data_folder = r"D:\lz_workfile\数据聚合测试文件3"
    output_dir = r"D:\lz_workfile\数据聚合输出文件3"
    agg = CSVAggregator(data_folder, output_dir, verbose=True, time_column='时间')

    # 将列分组（示例使用较小值），支持 csv, parquet, excel 输入
    outputs = agg.aggregate_by_column_groups(columns_per_parquet=20,
                                             rows_per_parquet=200000,
                                             chunksize=50000,
                                             compression='snappy',
                                             output_prefix='columns_split')
    print("\n生成的文件列表：")
    for p, t in outputs:
        print(" ", p, "<--->", t)

if __name__ == "__main__":
    main()