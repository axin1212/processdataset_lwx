import pandas as pd
import os
from pathlib import Path
import chardet


class LongToWideConverter:
    """长表转宽表转换器（支持Excel和CSV文件，带缺失值分析功能）"""

    def __init__(self, input_file_path, output_file_path=None):
        """
        初始化函数，接收输入文件路径和可选的输出文件路径。
        :param input_file_path: 输入文件路径（支持Excel和CSV格式）
        :param output_file_path: 输出文件路径（未指定则自动生成）
        """
        self.input_file_path = input_file_path
        self.output_file_path = output_file_path
        self.df = None  # 原始长表数据
        self.wide_df = None  # 转换后的宽表数据
        self.file_extension = None  # 文件扩展名

    def detect_file_type(self):
        """
        检测输入文件的类型（Excel或CSV）
        """
        file_path = Path(self.input_file_path)
        self.file_extension = file_path.suffix.lower()

        if self.file_extension in ['.xlsx', '.xls']:
            return 'excel'
        elif self.file_extension == '.csv':
            return 'csv'
        else:
            raise ValueError(f"不支持的文件格式: {self.file_extension}，仅支持.xlsx、.xls和.csv格式")

    def detect_csv_encoding(self, file_path, sample_size=1024):
        """
        检测CSV文件的编码格式
        :param file_path: CSV文件路径
        :param sample_size: 检测样本大小（字节）
        :return: 检测到的编码格式
        """
        try:
            with open(file_path, 'rb') as f:
                raw_data = f.read(sample_size)
                result = chardet.detect(raw_data)
                encoding = result['encoding']
                confidence = result['confidence']

                # 常见的中文编码处理
                if encoding is None:
                    encoding = 'utf-8'
                elif encoding.lower() == 'gb2312':
                    encoding = 'gbk'  # pandas通常使用gbk而不是gb2312

                print(f"检测到CSV文件编码：{encoding} (置信度：{confidence:.2f})")
                return encoding
        except Exception as e:
            print(f"编码检测失败：{str(e)}，将使用utf-8编码")
            return 'utf-8'

    def read_data(self):
        """读取Excel或CSV文件数据"""
        try:
            file_type = self.detect_file_type()

            if file_type == 'excel':
                # 读取Excel文件
                excel_file = pd.ExcelFile(self.input_file_path)
                # 尝试读取不同的工作表名称
                sheet_names = excel_file.sheet_names
                print(f"Excel文件包含的工作表：{sheet_names}")

                # 优先读取第一个工作表
                if sheet_names:
                    sheet_name = sheet_names[0]
                    self.df = excel_file.parse(sheet_name)
                    print(f"成功读取Excel文件，工作表：{sheet_name}")
                else:
                    print("错误：Excel文件中没有工作表")
                    return False

            elif file_type == 'csv':
                # 读取CSV文件，尝试多种编码格式
                encodings_to_try = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig', 'latin1']
                detected_encoding = self.detect_csv_encoding(self.input_file_path)

                # 将检测到的编码添加到尝试列表的首位
                if detected_encoding not in encodings_to_try:
                    encodings_to_try.insert(0, detected_encoding)
                else:
                    encodings_to_try.remove(detected_encoding)
                    encodings_to_try.insert(0, detected_encoding)

                print(f"尝试编码顺序：{encodings_to_try[:3]}...")

                # 尝试不同编码读取CSV文件
                for encoding in encodings_to_try:
                    try:
                        self.df = pd.read_csv(self.input_file_path, encoding=encoding)
                        print(f"使用 {encoding} 编码成功读取CSV文件")
                        break
                    except UnicodeDecodeError as e:
                        print(f"编码 {encoding} 失败：{str(e)[:50]}...")
                        continue
                    except Exception as e:
                        print(f"编码 {encoding} 读取失败：{str(e)[:50]}...")
                        continue

                if self.df is None:
                    print("错误：无法使用任何编码读取CSV文件")
                    return False

            print(f"原始数据总行数：{len(self.df)}，总列数：{len(self.df.columns)}")

            # 显示前几列名称，帮助调试
            print(f"列名列表：{list(self.df.columns[:5])}...")

            # 检查是否有足够的列
            if len(self.df.columns) < 4:
                print(f"错误：数据列数不足，需要至少4列（id、时间、节点、特征），当前只有{len(self.df.columns)}列")
                return False

            print(f"包含节点数量：{self.df.iloc[:, 2].nunique()}")  # 第2列是节点位号
            print(f"包含特征数量：{len(self.df.columns) - 3}")  # 总列数 - id - 时间 - 节点
            return True

        except FileNotFoundError:
            print(f"错误：文件 {self.input_file_path} 未找到，请检查路径是否正确。")
            return False
        except KeyError as e:
            print(f"错误：指定的工作表不存在或CSV格式问题，请检查文件内容。错误详情：{str(e)}")
            return False
        except Exception as e:
            print(f"读取数据失败：{str(e)}")
            return False

    def convert(self):
        """长表转宽表（基于固定列位置处理）"""
        if self.df is None or self.df.empty:
            print("错误：数据未成功读取或数据为空，请先执行read_data方法。")
            return False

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

            # 显示前几列的名称
            print(f"宽表前5列名：{list(self.wide_df.columns[:5])}")

            return True
        except Exception as e:
            print(f"数据转换失败：{str(e)}")
            return False

    def save_to_csv(self):
        """保存宽表数据为CSV文件（未指定输出路径时自动生成）"""
        if self.wide_df is None:
            print("错误：数据未成功转换，请先执行convert方法。")
            return False

        # 自动生成输出路径（未指定时）
        if self.output_file_path is None:
            file_dir = os.path.dirname(self.input_file_path)
            input_file_name = os.path.splitext(os.path.basename(self.input_file_path))[0]
            self.output_file_path = os.path.join(file_dir, f"{input_file_name}_wide.csv")

        try:
            # 保存为CSV格式，使用utf-8-sig编码支持中文和Excel兼容
            self.wide_df.to_csv(self.output_file_path, index=False, encoding='utf-8-sig')
            print(f"\n宽表已成功保存到CSV文件：{self.output_file_path}")

            # 输出文件大小信息
            file_size = os.path.getsize(self.output_file_path)
            if file_size < 1024:
                size_str = f"{file_size} bytes"
            elif file_size < 1024 * 1024:
                size_str = f"{file_size / 1024:.1f} KB"
            else:
                size_str = f"{file_size / (1024 * 1024):.1f} MB"
            print(f"文件大小：{size_str}")

            return True
        except Exception as e:
            print(f"保存文件失败：{str(e)}")
            return False

    def analyze_missing_values(self):
        """分析转换后宽表的缺失值情况（原填充为0，此处分析原始缺失）"""
        if self.wide_df is None:
            print("错误：无转换后的数据可供分析，请先执行convert方法。")
            return False

        if self.df is None:
            print("错误：原始数据不可用，无法进行缺失值分析。")
            return False

        # 分析原始长表的缺失值（宽表填充0后无缺失，需回源分析）
        print("\n=== 原始数据缺失值分析结果 ===")
        total_rows = len(self.df)
        # 检查是否有特征列
        if len(self.df.columns) < 4:
            print("错误：数据列数不足，无法进行缺失值分析")
            return False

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

        if len(missing_analysis[missing_analysis['缺失比例(%)'] > 0]) > 0:
            print("\n缺失值详情（按缺失比例排序）：")
            print(missing_analysis.to_string(index=False))

            # 保存缺失值分析结果到CSV文件
            analysis_file = os.path.splitext(self.output_file_path)[0] + '_missing_analysis.csv'
            missing_analysis.to_csv(analysis_file, index=False, encoding='utf-8-sig')
            print(f"\n缺失值分析结果已保存到：{analysis_file}")
        else:
            print("\n所有特征列均无缺失值")

        return True

    def process_data(self):
        """
        完整数据处理流程：
        读取数据 → 转换数据 → 保存数据 → 缺失值分析
        """
        print("=" * 60)
        print("开始长表转宽表处理")
        print("=" * 60)
        print(f"输入文件：{self.input_file_path}")

        # 检测文件类型
        try:
            file_type = self.detect_file_type()
            print(f"检测到文件类型：{file_type.upper()}")
        except ValueError as e:
            print(f"错误：{str(e)}")
            return False

        # 执行处理流程
        if not self.read_data():
            return False
        if not self.convert():
            return False
        if not self.save_to_csv():
            return False
        if not self.analyze_missing_values():
            return False

        print("=" * 60)
        print("数据处理流程结束")
        print("=" * 60)
        return True


if __name__ == '__main__':
    # 示例用法（根据实际情况修改输入文件路径）

    # 1. 处理Excel文件示例
    # input_file_path = r'C:\Users\lizhuang1\Desktop\管网数据示例.xlsx'

    # 2. 处理CSV文件示例
    input_file_path = r'd:\lz_workfile\hyrd_origindata_sample.csv'

    # 可选：指定输出文件路径
    output_file_path =  r"D:\lz_workfile\长表转换2\test4.csv"

    # 创建转换器实例
    converter = LongToWideConverter(input_file_path, output_file_path)
    # 执行完整数据处理流程
    converter.process_data()