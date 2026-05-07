# 适用的表结构说明：
# 该类专门处理以下固定格式的长表数据（Excel文件），结构定义如下：
# 1. 列位置（从左到右，索引从0开始）：
#    - 第0列：时间戳列（列名不限，存储时间信息，如"2025-05-29 00:00:00"，将作为宽表的第一列）
#    - 第1列：位号名列（列名不限，存储位号标识，如"TAG_001"等字符串/整数，将作为宽表的特征列名）
#    - 第2列：记录值列（列名不限，存储对应时间戳+位号的实际测量值，为数值类型）
# 2. 数据示例（每行代表某个时间点下某个位号的一条记录值）：
#    app_time,tag_name,tag_value
#    2025-05-29 00:00:00,TAG_001,123.45
#    2025-05-29 00:00:00,TAG_002,67.89
# 3. 转换逻辑：
#    以时间戳为基准，将相同时间的不同位号记录值横向展开，位号名直接作为宽表的列名

import pandas as pd
import os

class LongToWideConverterPro:
    def __init__(self, input_file_path, output_file_path=None):
        """
        初始化函数，接收输入Excel文件路径和可选的输出文件路径。
        :param input_file_path: 输入Excel文件路径
        :param output_file_path: 输出文件路径（未指定则自动生成）
        """
        self.input_file_path = input_file_path
        self.output_file_path = output_file_path
        self.df = None
        self.pivot_df = None

    def read_excel_data(self):
        """
        读取Excel文件中指定工作表的数据。
        默认读取名为'Sheet1'的工作表，可根据实际情况修改工作表名称。
        """
        try:
            excel_file = pd.ExcelFile(self.input_file_path)
            # 读取默认工作表Sheet1，如需修改工作表名称，直接替换此处字符串
            self.df = excel_file.parse('Sheet1')
            print(f"成功读取文件：{self.input_file_path}")
            print(f"数据总行数：{len(self.df)}，总列数：{len(self.df.columns)}")
        except FileNotFoundError:
            print(f"错误：文件 {self.input_file_path} 未找到，请检查路径是否正确。")
        except KeyError:
            print("错误：指定的工作表'Sheet1'不存在，请检查工作表名称是否正确。")
        except Exception as e:
            print(f"读取数据失败：{str(e)}")

    def pivot_data(self):
        """
        将长表数据转换为宽表数据。
        基于固定列位置：第0列（时间戳）、第1列（位号名）、第2列（记录值）进行透视转换。
        """
        if self.df is None:
            print("错误：数据未成功读取，请先执行read_excel_data方法。")
            return

        # 基于固定列位置定位关键列
        time_col_name = self.df.columns[0]   # 第0列：时间戳列
        tag_col_name = self.df.columns[1]    # 第1列：位号名列
        value_col_name = self.df.columns[2]  # 第2列：记录值列

        try:
            # 执行透视操作：时间戳为索引，位号名为列，记录值为填充值
            self.pivot_df = self.df.pivot_table(
                index=time_col_name,
                columns=tag_col_name,
                values=value_col_name,
                aggfunc='first'  # 处理重复数据：取第一个值
            ).reset_index()

            print(f"转换完成，宽表总行数：{len(self.pivot_df)}，总列数：{len(self.pivot_df.columns)}")
            print(f"包含位号数量：{len(self.pivot_df.columns) - 1}")  # 减1是排除时间列
        except Exception as e:
            print(f"数据转换失败：{str(e)}")

    def save_pivot_data(self):
        """
        将转换后的宽表数据保存为Excel文件。
        未指定输出路径时，自动在输入文件同目录生成"原文件名_wide.xlsx"。
        """
        if self.pivot_df is None:
            print("错误：数据未成功转换，请先执行pivot_data方法。")
            return

        # 自动生成输出路径（未指定时）
        if self.output_file_path is None:
            file_dir = os.path.dirname(self.input_file_path)
            file_name = os.path.splitext(os.path.basename(self.input_file_path))[0] + '_wide.xlsx'
            self.output_file_path = os.path.join(file_dir, file_name)

        try:
            self.pivot_df.to_excel(self.output_file_path, index=False)
            print(f"\n数据已成功保存到：{self.output_file_path}")
        except Exception as e:
            print(f"保存文件失败：{str(e)}")

    def analyze_missing_values(self):
        """
        分析转换后数据中各列的缺失值情况，包括缺失数量和缺失比例，
        并按缺失比例从高到低排序展示。
        """
        if self.pivot_df is None:
            print("错误：无转换后的数据可供分析，请先执行pivot_data方法。")
            return

        total_rows = len(self.pivot_df)
        # 计算每列缺失值数量和比例
        missing_count = self.pivot_df.isnull().sum()
        missing_ratio = (missing_count / total_rows).round(4) * 100  # 保留两位小数，转为百分比

        # 组合缺失值分析结果
        missing_analysis = pd.DataFrame({
            '位号名称': missing_count.index,
            '缺失数量': missing_count.values,
            '缺失比例(%)': missing_ratio.values
        })

        # 按缺失比例从高到低排序，排除时间列
        time_col_name = self.df.columns[0]
        missing_analysis = missing_analysis[missing_analysis['位号名称'] != time_col_name]
        missing_analysis = missing_analysis.sort_values(by='缺失比例(%)', ascending=False)

        # 打印分析结果
        print("\n=== 缺失值分析结果 ===")
        print(f"总记录数：{total_rows}")
        print(f"无缺失值的位号数量：{len(missing_analysis[missing_analysis['缺失比例(%)'] == 0])}")
        print(f"存在缺失值的位号数量：{len(missing_analysis[missing_analysis['缺失比例(%)'] > 0])}")
        print("\n缺失值详情（按缺失比例排序）：")
        print(missing_analysis.to_string(index=False))

    def process_data(self):
        """
        按顺序调用核心方法，完成整个数据处理流程：
        读取数据 → 转换数据 → 保存数据 → 缺失值分析
        """
        print("=== 开始数据处理 ===")
        self.read_excel_data()
        self.pivot_data()
        self.save_pivot_data()
        self.analyze_missing_values()
        print("\n=== 数据处理流程结束 ===")


# if __name__ == "__main__":
#     # 示例用法（根据实际情况修改输入文件路径）
#     input_file_path = r'C:\Users\lizhuang1\Desktop\LiZhuang_JobRecord\shixi_work\PythonCode\Demand\示例.xlsx'
#     # 可选：指定输出文件路径，如 output_file_path = r'C:\xxx\自定义输出.xlsx'
#     output_file_path = None
#
#     # 创建转换器实例
#     converter = LongToWideConverterPro(input_file_path, output_file_path)
#     # 执行完整数据处理流程
#     converter.process_data()
