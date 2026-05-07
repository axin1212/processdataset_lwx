#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CSVAggregator v2 (modified to support small Parquet files as inputs)

改动要点:
- 支持同时处理 CSV 与小的 Parquet 文件（把 Parquet 文件当作 CSV 一样按列提取并参与聚合）。
- 扫描输入目录时同时收集 *.csv 和 *.parquet 文件，并记录每个文件的类型（'csv' 或 'parquet'）。
- 对于 Parquet 文件，优先使用 pyarrow.parquet (pq.ParquetFile) 获取 schema（列名），回退到 pandas.read_parquet。
- 对于 CSV 文件，继续使用已有的编码检测与 header 读取逻辑。
- 时间列检测与“规范化”逻辑沿用原实现：把每个文件检测到的时间列（若有）重命名为统一的 self.time_column。
- 读取阶段：
    - CSV: 使用 pd.read_csv(..., usecols=..., chunksize=...)（仍支持 chunk）
    - Parquet: 使用 pd.read_parquet(..., columns=...)（pandas 不支持 chunksize；因题意为“小的 Parquet”，直接全量读入）
- 其它行为与之前一致：按列分组输出 Parquet，按 rows_per_parquet 刷出，生成 .columns.txt 文件，处理重复列等。
"""
from pathlib import Path
import os
import json
import time
import gc
import pandas as pd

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
            csv_folder: 源文件目录（支持 .csv 与 .parquet）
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
            self.temp_dir = os.path.join(tempfile.gettempdir(), "csv_aggregator_v2_temp")
        else:
            self.temp_dir = os.fspath(temp_dir)

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.temp_dir, exist_ok=True)

        # gather inputs (csv + parquet)
        self.input_files = self._gather_input_files()
        # Will hold per-file detected encodings and header columns
        self.file_encoding = {}               # file_path -> encoding (for csv), None for parquet
        self.file_type = {}                   # file_path -> 'csv' or 'parquet'
        self.file_headers = {}                # file_path -> list of columns (normalized header names)
        self.file_headers_original = {}       # file_path -> list of original header names as in file
        self.file_original_to_normal = {}     # file_path -> { original_col_name: normalized_col_name }
        self.file_time_column = {}            # file_path -> original time column name (or None)
        if self.verbose:
            print(f"CSVAggregator v2 初始化:")
            print(f"  input_folder: {self.csv_folder}")
            print(f"  output_dir: {self.output_dir}")
            print(f"  temp_dir: {self.temp_dir}")
            print(f"  发现 输入 文件数 (csv+parquet): {len(self.input_files)}")

    def _gather_input_files(self):
        p = Path(self.csv_folder)
        if not p.exists():
            if self.verbose:
                print(f"警告: 文件夹不存在: {self.csv_folder}")
            return []
        files = []
        # collect csv and parquet
        for ext in ("*.csv", "*.parquet", "*.parq"):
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
        对 CSV 使用 encoding 或尝试常见编码；对 Parquet 使用 pyarrow schema 或 pandas.read_parquet。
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

    def _detect_time_column_in_headers(self, headers):
        """
        给定原始 headers 列表，尝试找出哪一列是时间列（返回原始 header 名称或 None）。
        """
        if not headers:
            return None
        lower_map = {h: h.lower() for h in headers}
        for alias in self.time_aliases:
            if alias is None:
                continue
            alias_l = alias.lower()
            for orig, low in lower_map.items():
                if low == alias_l:
                    return orig
        keywords = ['time', 'timestamp', 'date', 'datetime', '日期', '时间']
        for kw in keywords:
            for orig, low in lower_map.items():
                if kw in low:
                    return orig
        return None

    def scan_all_columns(self):
        """
        扫描所有文件（CSV 与 Parquet），收集 header、检测时间列并进行规范化。
        填充 internal maps 并返回规范化后全局唯一列名列表（首次出现顺序）。
        """
        if self.verbose:
            print("开始扫描所有输入文件的列名和编码...")

        unique_cols = []
        seen = set()

        for idx, file_path in enumerate(self.input_files, start=1):
            if self.verbose:
                print(f"[{idx}/{len(self.input_files)}] 处理: {file_path}")
            suffix = Path(file_path).suffix.lower()
            if suffix in ('.parquet', '.parq'):
                ftype = 'parquet'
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
            time_orig = self._detect_time_column_in_headers(headers_orig)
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
            else:
                print(f"  未在任何文件中识别到时间列（基于别名 {self.time_aliases}）")
        return unique_cols

    def _partition_columns(self, columns, columns_per_parquet):
        if columns_per_parquet is None or columns_per_parquet >= len(columns):
            return [columns]
        groups = []
        for i in range(0, len(columns), columns_per_parquet):
            groups.append(columns[i:i+columns_per_parquet])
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

    def aggregate_by_column_groups(self,
                                   columns_per_parquet=500,
                                   rows_per_parquet=None,
                                   chunksize=None,
                                   compression='snappy',
                                   output_prefix='by_columns'):
        """
        主方法：按列名分组并从所有输入文件提取每组列写 Parquet。
        支持 CSV chunk 读取；Parquet 假定为较小文件，直接按需读取列。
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
                    print(f"  [{fidx}/{len(self.input_files)}] 从 {os.path.basename(file_path)} 读取 (type={ftype}) 原始列: {usecols_original} -> 规范化为 {intersect_norm}")

                try:
                    if ftype == 'csv':
                        # CSV: support chunks
                        if chunksize and chunksize > 0:
                            for chunk in pd.read_csv(file_path, encoding=enc or 'utf-8', usecols=usecols_original, chunksize=chunksize):
                                # rename to normalized
                                rename_map = {orig: orig_to_norm.get(orig, orig) for orig in chunk.columns.tolist()}
                                chunk.rename(columns=rename_map, inplace=True)
                                chunk = self._check_and_handle_duplicate_columns(chunk)
                                buffer_dfs.append(chunk)
                                buffer_rows += len(chunk)
                                if rows_per_parquet and buffer_rows >= rows_per_parquet:
                                    out_base = os.path.join(self.output_dir, f"{output_prefix}_group{gidx}_part{part_idx}")
                                    try:
                                        concat_df = pd.concat(buffer_dfs, ignore_index=True, sort=False)
                                        concat_df = concat_df.loc[:, ~concat_df.columns.duplicated()]
                                        parquet_path = out_base + ".parquet"
                                        cols_txt = out_base + ".columns.txt"
                                        concat_df.to_parquet(parquet_path, index=False, compression=compression, engine='pyarrow')
                                        with open(cols_txt, 'w', encoding='utf-8') as f:
                                            json.dump([str(c) for c in concat_df.columns.tolist()], f, ensure_ascii=False, indent=2)
                                        outputs.append((parquet_path, cols_txt))
                                        if self.verbose:
                                            print(f"    写出 {parquet_path} ({len(concat_df)} 行, {len(concat_df.columns)} 列)")
                                    except Exception as e:
                                        print(f"    写出 Parquet 失败: {e}")
                                    finally:
                                        buffer_dfs = []
                                        buffer_rows = 0
                                        part_idx += 1
                                        gc.collect()
                        else:
                            df = pd.read_csv(file_path, encoding=enc or 'utf-8', usecols=usecols_original)
                            rename_map = {orig: orig_to_norm.get(orig, orig) for orig in df.columns.tolist()}
                            df.rename(columns=rename_map, inplace=True)
                            df = self._check_and_handle_duplicate_columns(df)
                            buffer_dfs.append(df)
                            buffer_rows += len(df)
                            if self.verbose:
                                print(f"    已读取 {len(df)} 行，缓冲行数 {buffer_rows}")
                            if rows_per_parquet and buffer_rows >= rows_per_parquet:
                                out_base = os.path.join(self.output_dir, f"{output_prefix}_group{gidx}_part{part_idx}")
                                try:
                                    concat_df = pd.concat(buffer_dfs, ignore_index=True, sort=False)
                                    concat_df = concat_df.loc[:, ~concat_df.columns.duplicated()]
                                    parquet_path = out_base + ".parquet"
                                    cols_txt = out_base + ".columns.txt"
                                    concat_df.to_parquet(parquet_path, index=False, compression=compression, engine='pyarrow')
                                    with open(cols_txt, 'w', encoding='utf-8') as f:
                                        json.dump([str(c) for c in concat_df.columns.tolist()], f, ensure_ascii=False, indent=2)
                                    outputs.append((parquet_path, cols_txt))
                                    if self.verbose:
                                        print(f"    写出 {parquet_path} ({len(concat_df)} 行, {len(concat_df.columns)} 列)")
                                except Exception as e:
                                    print(f"    写出 Parquet 失败: {e}")
                                finally:
                                    buffer_dfs = []
                                    buffer_rows = 0
                                    part_idx += 1
                                    gc.collect()
                    else:
                        # parquet: pandas.read_parquet supports 'columns' selection
                        # Note: pandas.read_parquet doesn't support chunksize; Parquet files are expected to be small per user's note.
                        engine = 'pyarrow' if _HAS_PQ else None
                        df = pd.read_parquet(file_path, columns=usecols_original, engine=engine)
                        # rename to normalized
                        rename_map = {orig: orig_to_norm.get(orig, orig) for orig in df.columns.tolist()}
                        df.rename(columns=rename_map, inplace=True)
                        df = self._check_and_handle_duplicate_columns(df)
                        buffer_dfs.append(df)
                        buffer_rows += len(df)
                        if self.verbose:
                            print(f"    已读取 {len(df)} 行 (parquet)，缓冲行数 {buffer_rows}")
                        if rows_per_parquet and buffer_rows >= rows_per_parquet:
                            out_base = os.path.join(self.output_dir, f"{output_prefix}_group{gidx}_part{part_idx}")
                            try:
                                concat_df = pd.concat(buffer_dfs, ignore_index=True, sort=False)
                                concat_df = concat_df.loc[:, ~concat_df.columns.duplicated()]
                                parquet_path = out_base + ".parquet"
                                cols_txt = out_base + ".columns.txt"
                                concat_df.to_parquet(parquet_path, index=False, compression=compression, engine='pyarrow')
                                with open(cols_txt, 'w', encoding='utf-8') as f:
                                    json.dump([str(c) for c in concat_df.columns.tolist()], f, ensure_ascii=False, indent=2)
                                outputs.append((parquet_path, cols_txt))
                                if self.verbose:
                                    print(f"    写出 {parquet_path} ({len(concat_df)} 行, {len(concat_df.columns)} 列)")
                            except Exception as e:
                                print(f"    写出 Parquet 失败: {e}")
                            finally:
                                buffer_dfs = []
                                buffer_rows = 0
                                part_idx += 1
                                gc.collect()

                except Exception as e:
                    print(f"    读取 {file_path} 时出错: {e}, 跳过此文件块")
                    continue

            # flush remaining buffers for this group
            if buffer_dfs:
                out_base = os.path.join(self.output_dir, f"{output_prefix}_group{gidx}_part{part_idx}")
                try:
                    concat_df = pd.concat(buffer_dfs, ignore_index=True, sort=False)
                    concat_df = concat_df.loc[:, ~concat_df.columns.duplicated()]
                    parquet_path = out_base + ".parquet"
                    cols_txt = out_base + ".columns.txt"
                    concat_df.to_parquet(parquet_path, index=False, compression=compression, engine='pyarrow')
                    with open(cols_txt, 'w', encoding='utf-8') as f:
                        json.dump([str(c) for c in concat_df.columns.tolist()], f, ensure_ascii=False, indent=2)
                    outputs.append((parquet_path, cols_txt))
                    if self.verbose:
                        print(f"  最终写出 {parquet_path} ({len(concat_df)} 行, {len(concat_df.columns)} 列)")
                except Exception as e:
                    print(f"  最终写出 Parquet 失败: {e}")
                finally:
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

# Example usage in main
def main():
    data_folder = "/home/xiatianhao/data/test_data/"
    output_dir = "/home/xiatianhao/data/"
    agg = CSVAggregator(data_folder, output_dir, verbose=True, time_column='时间')

    # 将列分组（示例使用较小值），支持 csv 与小 parquet 输入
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
