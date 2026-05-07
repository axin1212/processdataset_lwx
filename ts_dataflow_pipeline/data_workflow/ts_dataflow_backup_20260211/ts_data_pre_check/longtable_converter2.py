# 适用的表结构说明：
# 该类专门处理以下固定格式的长表数据（CSV文件），结构定义如下：
# 1. 列位置（从左到右，索引从0开始）：
#    - 第0列：id列（唯一标识，转换时会自动排除，不参与宽表生成）
#    - 第1列：时间戳列（存储时间信息，如"2025-05-29 00:00:00"，将作为宽表的第一列）
#    - 第2列：节点位号列（存储节点标识，如2、5、7等整数/字符串，将作为特征列的后缀）
#    - 第3列及以后：特征列（存储节点的各项属性，如压降、压力、温度等，列名不限）
# 2. 数据示例（每行代表某个时间点下某个节点的特征值）：
#    id,time,节点,压降,压力,温度
#    1,2025-05-29 00:00:00,2,0,890,183
#    2,2025-05-29 00:00:00,5,57000,900,155
# 3. 转换逻辑：
#    以时间戳为基准，将相同时间的不同节点特征横向展开，生成格式为"特征名_节点位号"的列（如"压降_2"）

import pandas as pd
import os

class LongToWideConverter:
    """长表转宽表转换器（支持CSV文件，带缺失值分析功能）"""
    def __init__(self, input_file_path, output_file_path=None):
        """
        初始化函数，接收输入CSV文件路径和可选的输出文件路径。
        :param input_file_path: 输入CSV文件路径
        :param output_file_path: 输出文件路径（未指定则自动生成）
        """
        self.input_file_path = input_file_path
        self.output_file_path = output_file_path
        self.df = None  # 原始长表数据
        self.wide_df = None  # 转换后的宽表数据

    def read_data(self):
        """读取CSV文件数据"""
        try:
            self.df = pd.read_csv(self.input_file_path)
            print(f"成功读取文件：{self.input_file_path}")
            print(f"原始数据总行数：{len(self.df)}，总列数：{len(self.df.columns)}")
            print(f"包含节点数量：{self.df.iloc[:, 2].nunique()}")  # 第2列是节点位号
            print(f"包含特征数量：{len(self.df.columns) - 3}")  # 总列数 - id - 时间 - 节点
        except FileNotFoundError:
            print(f"错误：文件 {self.input_file_path} 未找到，请检查路径是否正确。")
        except Exception as e:
            print(f"读取数据失败：{str(e)}")

    def convert(self):
        """长表转宽表（基于固定列位置处理）"""
        if self.df is None:
            print("错误：数据未成功读取，请先执行read_data方法。")
            return

        # 固定列位置定位关键列（不受列名影响）
        time_col_name = self.df.columns[1]  # 第1列：时间戳列名
        node_col_name = self.df.columns[2]  # 第2列：节点位号列名
        feature_cols = self.df.columns[3:]  # 第3列及以后：特征列

        try:
            # 选择需要的列：时间列 + 节点列 + 特征列
            selected_df = self.df[[time_col_name, node_col_name] + feature_cols.tolist()]

            # 转换为宽表：按时间和节点分组，填充缺失值为0
            self.wide_df = selected_df.set_index([time_col_name, node_col_name]).unstack(fill_value=0)

            # 重命名列：特征名_节点位号（如"压降_2"）
            self.wide_df.columns = [f'{feat}_{node}' for feat, node in self.wide_df.columns.values]

            # 重置索引，确保时间列在第一列
            self.wide_df.reset_index(inplace=True)
            cols = self.wide_df.columns.tolist()
            cols.insert(0, cols.pop(cols.index(time_col_name)))  # 时间列置顶
            self.wide_df = self.wide_df[cols]

            print(f"\n转换完成，宽表总行数：{len(self.wide_df)}，总列数：{len(self.wide_df.columns)}")
            print(f"宽表包含时间戳数量：{len(self.wide_df)}")
            print(f"宽表包含特征列数量：{len(self.wide_df.columns) - 1}")  # 减1排除时间列
        except Exception as e:
            print(f"数据转换失败：{str(e)}")

    def save_to_csv(self):
        """保存宽表数据（未指定输出路径时自动生成）"""
        if self.wide_df is None:
            print("错误：数据未成功转换，请先执行convert方法。")
            return

        # 自动生成输出路径（未指定时）
        if self.output_file_path is None:
            file_dir = os.path.dirname(self.input_file_path)
            file_name = os.path.splitext(os.path.basename(self.input_file_path))[0] + '_wide.csv'
            self.output_file_path = os.path.join(file_dir, file_name)

        try:
            self.wide_df.to_csv(self.output_file_path, index=False)
            print(f"\n宽表已成功保存到：{self.output_file_path}")
        except Exception as e:
            print(f"保存文件失败：{str(e)}")

    def analyze_missing_values(self):
        """分析转换后宽表的缺失值情况（原填充为0，此处分析原始缺失）"""
        if self.wide_df is None:
            print("错误：无转换后的数据可供分析，请先执行convert方法。")
            return

        # 分析原始长表的缺失值（宽表填充0后无缺失，需回源分析）
        print("\n=== 原始数据缺失值分析结果 ===")
        total_rows = len(self.df)
        missing_count = self.df.iloc[:, 3:].isnull().sum()  # 只分析特征列
        missing_ratio = (missing_count / total_rows).round(4) * 100  # 保留两位小数，转为百分比

        # 组合缺失值分析结果
        missing_analysis = pd.DataFrame({
            '特征列名': missing_count.index,
            '缺失数量': missing_count.values,
            '缺失比例(%)': missing_ratio.values
        })

        # 按缺失比例从高到低排序
        missing_analysis = missing_analysis.sort_values(by='缺失比例(%)', ascending=False)

        print(f"原始数据总记录数：{total_rows}")
        print(f"无缺失值的特征列数量：{len(missing_analysis[missing_analysis['缺失比例(%)'] == 0])}")
        print(f"存在缺失值的特征列数量：{len(missing_analysis[missing_analysis['缺失比例(%)'] > 0])}")
        print("\n缺失值详情（按缺失比例排序）：")
        print(missing_analysis.to_string(index=False))

    def process_data(self):
        """
        完整数据处理流程：
        读取数据 → 转换数据 → 保存数据 → 缺失值分析
        """
        print("=== 开始长表转宽表处理 ===")
        self.read_data()
        self.convert()
        self.save_to_csv()
        #self.analyze_missing_values()
        print("\n=== 数据处理流程结束 ===")


if __name__ == '__main__':
    # 示例用法（根据实际情况修改输入文件路径）
    input_file_path = r'C:\Users\lizhuang1\Desktop\LiZhuang_JobRecord\shixi_work\PythonCode\Demand\管网数据示例\hyrd_origindata_sample.csv'
    # 可选：指定输出文件路径，如 output_file_path = r'C:\xxx\自定义输出.csv'
    output_file_path = None

    # 创建转换器实例
    converter = LongToWideConverter(input_file_path, output_file_path)
    # 执行完整数据处理流程
    converter.process_data()
