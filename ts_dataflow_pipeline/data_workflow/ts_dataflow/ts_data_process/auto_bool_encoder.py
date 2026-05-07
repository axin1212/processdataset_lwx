import pandas as pd
import psutil
import os
import time
import json

class BooleanFeatureConverterEnhanced:
    """
    超大数据集布尔/状态型特征自动转换器。
    支持：
    - 分块读取 CSV / Parquet
    - 矢量化映射布尔列
    - 可扩展布尔映射
    - 原地修改，内存高效
    """

    DEFAULT_BOOL_MAP = {
        'on': 1, 'off': 0,
        'true': 1, 'false': 0,
        'yes': 1, 'no': 0,
        '1': 1, '0': 0
    }

    def __init__(self, threshold=0.9, chunksize=1_000_000, monitor=True, extra_bool_map=None):
        """
        参数：
        ----------
        threshold : float
            布尔列匹配比例阈值
        chunksize : int
            分块处理行数
        monitor : bool
            是否打印 CPU/内存信息
        extra_bool_map : dict
            用户自定义布尔映射
        """
        self.threshold = threshold
        self.chunksize = chunksize
        self.monitor = monitor
        self.bool_map = self.DEFAULT_BOOL_MAP.copy()
        if extra_bool_map:
            self.bool_map.update({k.lower(): v for k, v in extra_bool_map.items()})
        self.report = {"converted_columns": {}}

    def _print_usage(self, stage):
        if self.monitor:
            process = psutil.Process(os.getpid())
            mem = process.memory_info().rss / 1024 / 1024
            print(f"[{stage}] 内存占用: {mem:.2f} MB")

    def _convert_chunk(self, df_chunk):
        """
        矢量化处理单个数据块
        """
        for col in df_chunk.columns[1:]:  # 跳过时间列
            if pd.api.types.is_string_dtype(df_chunk[col]):
                s = df_chunk[col].astype(str).str.strip().str.lower()
                valid_mask = s.notna()
                if not valid_mask.any():
                    continue
                match_ratio = s[valid_mask].isin(self.bool_map.keys()).mean()

                if match_ratio >= self.threshold:
                    df_chunk[col] = s.map(self.bool_map).astype("Int64")
                    unique_vals = sorted(s[valid_mask].unique().tolist())
                    mapping = {v: self.bool_map.get(v, None) for v in unique_vals if v in self.bool_map}
                    self.report["converted_columns"][col] = mapping

                    if self.monitor:
                        print(f"✅ 转换列: {col:<20s} 映射: {mapping}")
                else:
                    df_chunk[col] = pd.to_numeric(df_chunk[col], errors='ignore')
        return df_chunk

    def fit_transform_dataframe(self, df):
        """
        对已有 DataFrame 分块处理并转换布尔列
        返回转换后的 DataFrame 和报告
        """
        start_time = time.time()
        n_rows = len(df)
        df_result = []

        self._print_usage("初始化")

        for start in range(0, n_rows, self.chunksize):
            end = min(start + self.chunksize, n_rows)
            chunk = df.iloc[start:end].copy()
            if self.monitor:
                print(f"\n处理行 {start} ~ {end} ...")
            chunk_converted = self._convert_chunk(chunk)
            df_result.append(chunk_converted)
            self._print_usage(f"块 {start} ~ {end} 完成")

        df_final = pd.concat(df_result, ignore_index=True)

        if self.monitor:
            print("\n✅ 全部块处理完成")
            print(f"⏱️ 总耗时: {time.time() - start_time:.2f} 秒")
            print("📋 转换字段 JSON:")
            print(json.dumps(self.report, indent=4, ensure_ascii=False))

        return df_final, self.report

    def fit_transform_file(self, file_path, file_type='csv'):
        """
        分块读取大 CSV / Parquet 文件并转换布尔列
        """
        start_time = time.time()
        df_result = []
        self.report = {"converted_columns": {}}

        if file_type == 'csv':
            reader = pd.read_csv(file_path, chunksize=self.chunksize)
        elif file_type == 'parquet':
            reader = pd.read_parquet(file_path, chunksize=self.chunksize)
        else:
            raise ValueError("file_type 只能为 'csv' 或 'parquet'")

        self._print_usage("初始化")

        for i, chunk in enumerate(reader, 1):
            if self.monitor:
                print(f"\n处理第 {i} 块，行数 {len(chunk)} ...")
            chunk_converted = self._convert_chunk(chunk)
            df_result.append(chunk_converted)
            self._print_usage(f"块 {i} 完成")

        df_final = pd.concat(df_result, ignore_index=True)

        if self.monitor:
            print("\n✅ 文件全部块处理完成")
            print(f"⏱️ 总耗时: {time.time() - start_time:.2f} 秒")
            print("📋 转换字段 JSON:")
            print(json.dumps(self.report, indent=4, ensure_ascii=False))

        return df_final, self.report


# if __name__ == "__main__":
    
#     def generate_large_dataset(n_rows=20_000_000):
#     np.random.seed(42)
#     time_col = pd.date_range(start="2025-01-01", periods=n_rows, freq='S')
#     status_choices = ['ON', 'OFF', 'on', 'off', 'TRUE', 'FALSE', 'true', 'false']
#     signal_choices = [1, 0]
#     flag_choices = ['yes', 'no']

#     df = pd.DataFrame({
#         'time': time_col,
#         'status': np.random.choice(status_choices, size=n_rows),
#         'status2': np.random.choice(status_choices, size=n_rows),
#         'status3': np.random.choice(status_choices, size=n_rows),
#         'status4': np.random.choice(status_choices, size=n_rows),
#         'signal': np.random.choice(signal_choices, size=n_rows),
#         'flag': np.random.choice(flag_choices, size=n_rows),
#         'temp': np.random.uniform(20, 30, size=n_rows)
#     })
#     return df

#     new_df = generate_large_dataset()
    
#     converter = BooleanFeatureConverterEnhanced(
#     threshold=0.9,
#     chunksize=2_000_000,
#     monitor=True
#     )

#     # 处理已有 DataFrame
#     df_converted, report = converter.fit_transform_dataframe(new_df)
