import pandas as pd
import os
from pathlib import Path
import chardet


class LongToWideConverterPro:
    def __init__(self, input_file_path, output_file_path=None):
        """
        初始化函数，接收输入文件路径和可选的输出文件路径。
        :param input_file_path: 输入文件路径（支持Excel和CSV格式）
        :param output_file_path: 输出文件路径（未指定则自动生成）
        """
        self.input_file_path = input_file_path
        self.output_file_path = output_file_path
        self.df = None
        self.pivot_df = None
        self.file_extension = None  # 存储文件扩展名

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
                elif encoding.lower() in ['gb2312', 'gb18030']:
                    encoding = 'gbk'  # pandas通常使用gbk
                elif encoding.lower() == 'ascii':
                    encoding = 'utf-8'  # ascii是utf-8的子集

                print(f"检测到CSV文件编码：{encoding} (置信度：{confidence:.2f})")
                return encoding
        except Exception as e:
            print(f"编码检测失败：{str(e)}，将使用utf-8编码")
            return 'utf-8'

    def read_data(self):
        """
        读取Excel或CSV文件中的数据。
        对于Excel文件，默认读取名为'Sheet1'的工作表。
        """
        try:
            file_type = self.detect_file_type()

            if file_type == 'excel':
                # 读取Excel文件
                excel_file = pd.ExcelFile(self.input_file_path)
                # 尝试读取不同的工作表名称
                sheet_names = excel_file.sheet_names
                print(f"Excel文件包含的工作表：{sheet_names}")

                # 优先读取第一个工作表，如果Sheet1不存在则使用第一个工作表
                target_sheet = 'Sheet1' if 'Sheet1' in sheet_names else sheet_names[0]
                self.df = excel_file.parse(target_sheet)
                print(f"成功读取Excel文件，工作表：{target_sheet}")

            elif file_type == 'csv':
                # 读取CSV文件，尝试多种编码格式
                encodings_to_try = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig', 'latin1', 'iso-8859-1']
                detected_encoding = self.detect_csv_encoding(self.input_file_path)

                # 将检测到的编码添加到尝试列表的首位
                if detected_encoding not in encodings_to_try:
                    encodings_to_try.insert(0, detected_encoding)
                else:
                    encodings_to_try.remove(detected_encoding)
                    encodings_to_try.insert(0, detected_encoding)

                print(f"尝试编码顺序：{encodings_to_try[:5]}...")

                # 尝试不同编码读取CSV文件
                for encoding in encodings_to_try:
                    try:
                        self.df = pd.read_csv(self.input_file_path, encoding=encoding)
                        print(f"使用 {encoding} 编码成功读取CSV文件")
                        break
                    except UnicodeDecodeError as e:
                        print(f"编码 {encoding} 解码失败：{str(e)[:50]}...")
                        continue
                    except pd.errors.EmptyDataError:
                        print(f"编码 {encoding}：文件为空或格式错误")
                        continue
                    except Exception as e:
                        print(f"编码 {encoding} 读取失败：{str(e)[:50]}...")
                        continue

                if self.df is None:
                    print("错误：无法使用任何编码读取CSV文件")
                    return False
                elif self.df.empty:
                    print("警告：读取的数据为空，请检查文件内容")
                    return False

            # 检查数据列数
            if len(self.df.columns) < 3:
                print(f"错误：数据列数不足，需要至少3列（时间、位号、值），当前只有{len(self.df.columns)}列")
                print(f"当前列名：{list(self.df.columns)}")
                return False

            print(f"数据总行数：{len(self.df)}，总列数：{len(self.df.columns)}")
            print(f"列名：{list(self.df.columns)}")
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

    def pivot_data(self):
        """
        将长表数据转换为宽表数据。
        基于固定列位置：第0列（时间戳）、第1列（位号名）、第2列（记录值）进行透视转换。
        """
        if self.df is None or self.df.empty:
            print("错误：数据未成功读取或数据为空，请先执行read_data方法。")
            return False

        # 基于固定列位置定位关键列
        time_col_name = self.df.columns[0]  # 第0列：时间戳列
        tag_col_name = self.df.columns[1]  # 第1列：位号名列
        value_col_name = self.df.columns[2]  # 第2列：记录值列

        try:
            # 显示列信息
            print(f"\n转换信息：")
            print(f"时间戳列：{time_col_name}")
            print(f"位号名列：{tag_col_name}")
            print(f"记录值列：{value_col_name}")

            # 检查数据类型
            print(f"时间戳唯一值数量：{self.df[time_col_name].nunique()}")
            print(f"位号名唯一值数量：{self.df[tag_col_name].nunique()}")

            # 执行透视操作：时间戳为索引，位号名为列，记录值为填充值
            self.pivot_df = self.df.pivot_table(
                index=time_col_name,
                columns=tag_col_name,
                values=value_col_name,
                aggfunc='first'  # 处理重复数据：取第一个值
            ).reset_index()

            # 重命名列，确保列名是字符串（避免元组格式）
            if isinstance(self.pivot_df.columns, pd.MultiIndex):
                self.pivot_df.columns = [str(col) for col in self.pivot_df.columns]

            print(f"\n转换完成，宽表总行数：{len(self.pivot_df)}，总列数：{len(self.pivot_df.columns)}")
            print(f"包含位号数量：{len(self.pivot_df.columns) - 1}")  # 减1是排除时间列

            # 显示前几列名称
            if len(self.pivot_df.columns) > 0:
                print(f"宽表前5列名：{list(self.pivot_df.columns[:5])}")

            return True
        except Exception as e:
            print(f"数据转换失败：{str(e)}")
            import traceback
            traceback.print_exc()  # 打印详细错误信息
            return False

    def save_pivot_data(self):
        """
        将转换后的宽表数据保存为CSV文件。
        未指定输出路径时，自动在输入文件同目录生成"原文件名_wide.csv"。
        """
        if self.pivot_df is None or self.pivot_df.empty:
            print("错误：数据未成功转换或转换后数据为空，请先执行pivot_data方法。")
            return False

        # 自动生成输出路径（未指定时）
        if self.output_file_path is None:
            file_dir = os.path.dirname(self.input_file_path)
            input_file_name = os.path.splitext(os.path.basename(self.input_file_path))[0]
            self.output_file_path = os.path.join(file_dir, f"{input_file_name}_wide.csv")
        else:
            # 确保输出路径是.csv文件
            if not self.output_file_path.lower().endswith('.csv'):
                self.output_file_path = os.path.splitext(self.output_file_path)[0] + '.csv'

        try:
            # 总是保存为CSV格式，使用utf-8-sig编码支持中文和Excel兼容
            self.pivot_df.to_csv(self.output_file_path, index=False, encoding='utf-8-sig')
            print(f"\n数据已成功保存到CSV文件：{self.output_file_path}")

            # 输出文件大小信息
            if os.path.exists(self.output_file_path):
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
        """
        分析转换后数据中各列的缺失值情况，包括缺失数量和缺失比例，
        并按缺失比例从高到低排序展示。
        """
        if self.pivot_df is None or self.pivot_df.empty:
            print("错误：无转换后的数据可供分析，请先执行pivot_data方法。")
            return False

        total_rows = len(self.pivot_df)

        if total_rows == 0:
            print("警告：转换后的数据为空，无法进行缺失值分析")
            return False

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
        if self.df is not None and len(self.df.columns) > 0:
            time_col_name = self.df.columns[0]
            missing_analysis = missing_analysis[missing_analysis['位号名称'] != time_col_name]

        missing_analysis = missing_analysis.sort_values(by='缺失比例(%)', ascending=False)

        # 打印分析结果
        print("\n=== 缺失值分析结果 ===")
        print(f"总记录数：{total_rows}")
        print(f"无缺失值的位号数量：{len(missing_analysis[missing_analysis['缺失比例(%)'] == 0])}")
        print(f"存在缺失值的位号数量：{len(missing_analysis[missing_analysis['缺失比例(%)'] > 0])}")

        if len(missing_analysis[missing_analysis['缺失比例(%)'] > 0]) > 0:
            print("\n缺失值详情（按缺失比例排序）：")
            print(missing_analysis.to_string(index=False))
        else:
            print("\n所有位号均无缺失值")

        # 将分析结果保存到文件
        try:
            analysis_file = os.path.splitext(self.output_file_path)[0] + '_missing_analysis.csv'
            missing_analysis.to_csv(analysis_file, index=False, encoding='utf-8-sig')
            print(f"\n缺失值分析结果已保存到：{analysis_file}")
        except Exception as e:
            print(f"保存缺失值分析结果失败：{str(e)}")

        return True

    def process_data(self):
        """
        按顺序调用核心方法，完成整个数据处理流程：
        读取数据 → 转换数据 → 保存数据 → 缺失值分析
        """
        print("=" * 60)
        print("开始数据处理")
        print("=" * 60)
        print(f"输入文件：{self.input_file_path}")
        print(f"输出文件：{self.output_file_path if self.output_file_path else '自动生成'}")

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
        if not self.pivot_data():
            return False
        if not self.save_pivot_data():
            return False
        if not self.analyze_missing_values():
            return False

        print("=" * 60)
        print("数据处理流程结束")
        print("=" * 60)
        return True


if __name__ == "__main__":
    # 示例用法
    # 支持Excel文件
    input_file_path = r'd:\lz_workfile\示例.xlsx'

    # 支持CSV文件
    # input_file_path = r'C:\Users\lizhuang1\Desktop\LiZhuang_JobRecord\shixi_work\PythonCode\Demand\示例.xlsx'

    # 可选：指定输出文件路径，如 output_file_path = r'C:\xxx\自定义输出.csv'
    # 如果不指定，会自动生成在输入文件同目录
    output_file_path = r"D:\lz_workfile\长表转换1\test2.csv"

    # 创建转换器实例
    converter = LongToWideConverterPro(input_file_path, output_file_path)
    # 执行完整数据处理流程
    converter.process_data()