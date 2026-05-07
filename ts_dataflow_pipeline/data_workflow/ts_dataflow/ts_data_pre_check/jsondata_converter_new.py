from datetime import datetime
import json
import pandas as pd
import os
from collections import defaultdict


class JsonToCsvConverter:
    """JSON数据转CSV转换器"""

    def __init__(self, input_json_path, output_csv_path=None, interval_json_path=None):
        """
        初始化函数，接收输入JSON文件路径和可选输出路径
        :param input_json_path: 输入JSON文件路径
        :param output_csv_path: 输出CSV路径（未指定则自动生成）
        :param interval_json_path: 时间间隔JSON输出路径（未指定则自动生成）
        """
        self.input_json_path = input_json_path
        self.output_csv_path = output_csv_path
        self.interval_json_path = interval_json_path  # 时间间隔JSON路径
        self.raw_data = None  # 原始JSON数据
        self.combined_df = None  # 合并后的总数据DataFrame
        self.variable_intervals = {}  # 存储各变量的时间间隔信息

    def read_json(self):
        """读取JSON文件数据"""
        try:
            with open(self.input_json_path, 'r', encoding='utf-8') as f:
                self.raw_data = json.load(f)
            print(f"成功读取JSON文件：{self.input_json_path}")
            print(f"包含变量数量：{len(self.raw_data.get('datas', []))}")
        except FileNotFoundError:
            print(f"错误：文件 {self.input_json_path} 未找到，请检查路径是否正确。")
        except json.JSONDecodeError:
            print("错误：JSON文件格式无效，请检查文件内容。")
        except Exception as e:
            print(f"读取JSON失败：{str(e)}")

    def process_data(self):
        """处理数据：提取所有变量、补全秒级时间戳、合并为单表，并推断时间间隔"""
        if self.raw_data is None:
            print("错误：未成功读取JSON数据，请先执行read_json方法。")
            return

        datas = self.raw_data.get('datas', [])
        total_vars = len(datas)
        processed_vars = 0
        all_var_dfs = []  # 存储每个变量的DataFrame

        # 时间戳转换函数：微秒/毫秒级 → 秒级标准格式
        def convert_timestamp(ts):
            try:
                if len(str(ts)) >= 16:
                    ts_second = ts // 1000000  # 微秒转秒
                else:
                    ts_second = ts // 1000  # 毫秒转秒
                dt = datetime.fromtimestamp(ts_second)
                return dt.strftime('%y/%m/%d %H:%M:%S'), dt  # 返回datetime对象用于计算间隔
            except Exception as e:
                print(f"时间戳转换失败（{ts}）：{str(e)}")
                return 'invalid_time', None

        for item in datas:
            object_name = item.get('object', f'unknown_variable_{processed_vars}')
            values = item.get('values', [])
            var_data_list = []
            timestamps_dt = []  # 存储该变量的datetime对象用于计算间隔

            # 提取单个变量的有效数据
            for value_info in values:
                timestamp_raw = value_info.get('timestamp', 0)
                value = value_info.get('value', None)
                if timestamp_raw != 0 and value is not None:
                    timestamp_str, timestamp_dt = convert_timestamp(timestamp_raw)
                    if timestamp_str != 'invalid_time' and timestamp_dt is not None:
                        var_data_list.append({'timestamp': timestamp_str, object_name: value})
                        timestamps_dt.append(timestamp_dt)  # 收集有效的datetime对象

            if var_data_list:
                # 处理单个变量的数据（去重+排序）
                df = pd.DataFrame(var_data_list)
                df['timestamp_sort'] = pd.to_datetime(df['timestamp'], format='%y/%m/%d %H:%M:%S')
                df = df.sort_values('timestamp_sort').drop('timestamp_sort', axis=1)
                df = df.drop_duplicates(subset=['timestamp'], keep='first')
                all_var_dfs.append(df)
                print(f"已处理变量：{object_name}（{len(df)}条记录）")

                # 计算该变量的时间间隔
                self._calculate_intervals(object_name, timestamps_dt)

                processed_vars += 1
            else:
                print(f"警告：变量 {object_name} 没有有效数据，已跳过")

        if not all_var_dfs:
            print("错误：没有有效数据可处理")
            return

        # 合并所有变量的DataFrame（按时间戳）
        # 先取第一个变量的DataFrame作为基础
        self.combined_df = all_var_dfs[0]
        # 依次合并其他变量
        for df in all_var_dfs[1:]:
            self.combined_df = pd.merge(
                self.combined_df,
                df,
                on='timestamp',
                how='outer'  # 保留所有时间戳
            )

        # 补全所有变量的完整时间范围（取全局最早和最晚时间）
        self.combined_df['timestamp_dt'] = pd.to_datetime(self.combined_df['timestamp'], format='%y/%m/%d %H:%M:%S')
        start_dt = self.combined_df['timestamp_dt'].min()
        end_dt = self.combined_df['timestamp_dt'].max()

        # 生成全局完整秒级时间序列
        full_time_range = pd.date_range(start=start_dt, end=end_dt, freq='s')
        full_time_df = pd.DataFrame({
            'timestamp': full_time_range.strftime('%y/%m/%d %H:%M:%S'),
            'timestamp_dt': full_time_range
        })

        # 合并全局时间序列与现有数据（补全所有缺失时间戳）
        self.combined_df = pd.merge(
            full_time_df[['timestamp']],
            self.combined_df.drop('timestamp_dt', axis=1),
            on='timestamp',
            how='left'  # 左连接保留所有完整时间
        )

        # 按时间排序
        self.combined_df['timestamp_sort'] = pd.to_datetime(self.combined_df['timestamp'], format='%y/%m/%d %H:%M:%S')
        self.combined_df = self.combined_df.sort_values('timestamp_sort').drop('timestamp_sort', axis=1).reset_index(drop=True)

        print(f"\n=== 数据处理完成 ===")
        print(f"总变量数：{total_vars}，有效变量数：{processed_vars}")
        print(f"时间范围：{self.combined_df['timestamp'].iloc[0]} ~ {self.combined_df['timestamp'].iloc[-1]}")
        print(f"总时间点数（秒级）：{len(self.combined_df)}")
        print(f"数据特点：包含所有变量，缺失值保留为NaN")

    def _calculate_intervals(self, variable_name, timestamps):
        """
        计算单个变量的时间间隔分布
        :param variable_name: 变量名称
        :param timestamps: 该变量的datetime时间戳列表
        """
        if len(timestamps) < 2:
            self.variable_intervals[variable_name] = {
                "valid_records": len(timestamps),
                "interval_analysis": "数据点不足2个，无法计算时间间隔",
                "most_frequent_interval_seconds": None,
                "interval_distribution": {}
            }
            return

        # 计算相邻时间戳的间隔（秒）
        intervals = []
        for i in range(1, len(timestamps)):
            delta = timestamps[i] - timestamps[i-1]
            intervals.append(int(delta.total_seconds()))

        # 统计间隔分布
        interval_counts = defaultdict(int)
        for interval in intervals:
            interval_counts[interval] += 1

        # 排序间隔分布（按出现次数）
        sorted_intervals = sorted(interval_counts.items(), key=lambda x: x[1], reverse=True)

        # 最频繁出现的间隔
        most_frequent = sorted_intervals[0] if sorted_intervals else (None, 0)

        # 保存结果
        self.variable_intervals[variable_name] = {
            "valid_records": len(timestamps),
            "total_intervals": len(intervals),
            "interval_analysis": f"最频繁的时间间隔为{most_frequent[0]}秒（出现{most_frequent[1]}次）",
            "most_frequent_interval_seconds": most_frequent[0],
            "most_frequent_interval_count": most_frequent[1],
            "interval_distribution": dict(sorted_intervals)  # 所有间隔及其出现次数
        }

    def save_interval_info(self):
        """
        保存变量时间间隔信息到JSON文件
        """
        if not self.variable_intervals:
            print("警告：没有时间间隔信息可保存，请先执行process_data方法")
            return False

        # 自动生成输出路径（未指定时）
        if self.interval_json_path is None:
            file_dir = os.path.dirname(self.input_json_path)
            file_name = os.path.splitext(os.path.basename(self.input_json_path))[0] + '_intervals.json'
            self.interval_json_path = os.path.join(file_dir, file_name)

        try:
            with open(self.interval_json_path, 'w', encoding='utf-8') as f:
                json.dump(self.variable_intervals, f, ensure_ascii=False, indent=2)
            print(f"时间间隔信息已保存到：{self.interval_json_path}")
            return True
        except PermissionError:
            print(f"警告：目标路径权限不足/文件被占用 → {self.interval_json_path}")
            desktop_path = os.path.join(os.path.expanduser("~"), "Desktop")
            backup_file_name = os.path.splitext(os.path.basename(self.input_json_path))[0] + '_intervals_backup.json'
            backup_path = os.path.join(desktop_path, backup_file_name)
            try:
                with open(backup_path, 'w', encoding='utf-8') as f:
                    json.dump(self.variable_intervals, f, ensure_ascii=False, indent=2)
                print(f"已自动保存时间间隔信息到桌面：{backup_path}")
                return True
            except Exception as e2:
                print(f"桌面路径保存失败：{str(e2)}")
                return False
        except Exception as e:
            print(f"保存时间间隔信息失败：{str(e)}")
            return False

    def save_to_csv(self):
        """保存合并后的CSV文件"""
        if self.combined_df is None:
            print("错误：未成功处理数据，请先执行process_data方法。")
            return

        # 自动生成输出路径（未指定时）
        if self.output_csv_path is None:
            file_dir = os.path.dirname(self.input_json_path)
            file_name = os.path.splitext(os.path.basename(self.input_json_path))[0] + '_wide.csv'
            self.output_csv_path = os.path.join(file_dir, file_name)

        try:
            self.combined_df.to_csv(
                self.output_csv_path,
                index=False,
                encoding='utf-8-sig',
                errors='ignore'
            )
            print(f"\nCSV文件已成功保存到：{self.output_csv_path}")
            return True
        except PermissionError:
            print(f"\n警告：目标路径权限不足/文件被占用 → {self.output_csv_path}")
            desktop_path = os.path.join(os.path.expanduser("~"), "Desktop")
            backup_file_name = os.path.splitext(os.path.basename(self.input_json_path))[0] + '_backup.csv'
            backup_path = os.path.join(desktop_path, backup_file_name)
            try:
                self.combined_df.to_csv(backup_path, index=False, encoding='utf-8-sig')
                print(f"已自动保存到桌面：{backup_path}")
                return True
            except Exception as e2:
                print(f"桌面路径保存失败：{str(e2)}")
                return False
        except Exception as e:
            print(f"保存CSV失败：{str(e)}")
            return False

    def run_converter(self):
        """完整转换流程：读取JSON → 处理数据 → 保存合并CSV → 保存时间间隔信息"""
        print("=== 开始JSON转CSV处理 ===")
        self.read_json()
        self.process_data()
        self.save_to_csv()
        self.save_interval_info()
        print("\n=== 转换流程结束 ===")


if __name__ == '__main__':
    # 示例用法
    input_json_path = r'C:\Users\lizhuang1\Desktop\LiZhuang_JobRecord\shixi_work\PythonCode\Demand\管网数据示例\historical_data_2024-11-01.json'
    # 可选：指定输出路径
    output_csv_path = None  # 不指定则自动生成
    interval_json_path = None  # 不指定则自动生成

    converter = JsonToCsvConverter(input_json_path, output_csv_path, interval_json_path)
    converter.run_converter()