import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import warnings
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')


class DataImputationVisualizer:
    """数据插值可视化类"""

    def __init__(self, complete_file=None, imputed_files=None, json_file=None):
        """
        初始化可视化器

        Parameters:
        -----------
        complete_file : str
            完整数据文件路径
        imputed_files : dict
            插值数据文件路径字典，格式为 {方法名: 文件路径}
        json_file : str
            JSON配置文件路径
        """
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
        plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

        # 文件路径
        self.complete_file = complete_file
        self.imputed_files = imputed_files or {}
        self.json_file = json_file

        # 数据存储
        self.df_complete = None
        self.df_imputed = {}
        self.target_column = None
        self.missing_periods = {}
        self.time_column = None

        # 可视化配置
        self.colors = ['green', 'orange', 'red', 'blue', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
        self.line_styles = ['--', '-.', ':', '-', (0, (3, 1, 1, 1)), (0, (5, 5)), (0, (5, 10)), (0, (1, 10))]
        self.markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']

    def set_file_paths(self, complete_file, imputed_files, json_file):
        """设置文件路径"""
        self.complete_file = complete_file
        self.imputed_files = imputed_files
        self.json_file = json_file

    def detect_time_column(self, df):
        """自动检测时间列"""
        time_indicators = ['time', 'date', 'timestamp', 'datetime']

        for col in df.columns:
            col_lower = col.lower()
            if any(indicator in col_lower for indicator in time_indicators):
                return col

            if pd.api.types.is_datetime64_any_dtype(df[col]):
                return col

        # 如果没有明显的时间列，尝试推断
        for col in df.columns:
            try:
                sample_value = df[col].iloc[0] if len(df) > 0 else None
                if sample_value and isinstance(sample_value, str) and len(sample_value) > 8:
                    pd.to_datetime(df[col].head(10))
                    return col
            except:
                continue

        return None

    def load_data(self):
        """加载所有数据，支持CSV和Parquet格式"""
        if not self.complete_file:
            raise ValueError("完整数据文件路径未设置")

        # 读取完整数据
        print(f"Loading complete data from: {self.complete_file}")
        self.df_complete = self._read_data_file(self.complete_file)
        print(f"Complete data shape: {self.df_complete.shape}")

        # 检测时间列
        self.time_column = self.detect_time_column(self.df_complete)
        if self.time_column:
            print(f"Detected time column: '{self.time_column}'")
            # 转换时间列
            self.df_complete[self.time_column] = pd.to_datetime(self.df_complete[self.time_column])
        else:
            print("Warning: No time column detected")
            self.time_column = None

        # 读取插值数据
        self.df_imputed = {}
        for method_name, file_path in self.imputed_files.items():
            try:
                print(f"Loading {method_name} data from: {file_path}")
                self.df_imputed[method_name] = self._read_data_file(file_path)
                
                if self.time_column:
                    # 确保时间列存在且转换为datetime
                    if self.time_column in self.df_imputed[method_name].columns:
                        self.df_imputed[method_name][self.time_column] = pd.to_datetime(
                            self.df_imputed[method_name][self.time_column]
                        )
                    else:
                        print(f"Warning: Time column '{self.time_column}' not found in {method_name} data")
                
                print(f"{method_name} data shape: {self.df_imputed[method_name].shape}")
            except FileNotFoundError:
                print(f"Error: Cannot find file {file_path}")
                continue
            except Exception as e:
                print(f"Error loading {method_name} data from {file_path}: {e}")
                continue

        return self.df_complete, self.df_imputed

    def _read_data_file(self, file_path):
        """
        读取数据文件，支持CSV和Parquet格式
        
        Parameters:
        -----------
        file_path : str
            文件路径
            
        Returns:
        --------
        pandas.DataFrame
            读取的数据
        """
        if not file_path:
            raise ValueError("文件路径不能为空")
        
        file_ext = file_path.lower().split('.')[-1]
        
        if file_ext == 'csv':
            # 优化CSV读取
            # 1. 使用low_memory减少内存使用
            # 2. 可以添加特定的dtype参数来加速
            return pd.read_csv(file_path, low_memory=False)
        
        elif file_ext in ['parquet', 'pq']:
            # Parquet通常比CSV读取更快
            try:
                # 优先使用pyarrow引擎，性能更好
                return pd.read_parquet(file_path, engine='pyarrow')
            except ImportError:
                # 如果pyarrow不可用，使用默认引擎
                print("Warning: PyArrow not available, using default parquet engine")
                return pd.read_parquet(file_path)
            except Exception as e:
                # 如果parquet读取失败，尝试其他方法
                print(f"Error reading parquet with pyarrow: {e}, trying fastparquet")
                try:
                    return pd.read_parquet(file_path, engine='fastparquet')
                except:
                    raise ValueError(f"Failed to read parquet file: {file_path}")
        
        else:
            # 尝试自动推断格式
            try:
                # 先尝试作为CSV读取
                return pd.read_csv(file_path, low_memory=False)
            except:
                raise ValueError(f"Unsupported file format for: {file_path}. Supported: csv, parquet")

    def load_json_config(self):
        """加载JSON配置文件"""
        if not self.json_file:
            print("Warning: JSON file path not set")
            return None, {}

        try:
            with open(self.json_file, 'r', encoding='utf-8') as f:
                completeness_data = json.load(f)

            # 获取目标列名和空缺时间段
            completeness_info = completeness_data.get("完整性检测结果", {})
            columns_info = completeness_info.get("columns", {})

            self.target_column = None
            for col_name, col_info in columns_info.items():
                if (col_info.get("status") == "incomplete" and
                        not any(indicator in col_name.lower() for indicator in ['time', 'date', 'timestamp'])):
                    self.target_column = col_name
                    break

            if self.target_column is None:
                print("Warning: No incomplete column found in JSON file")
                self.missing_periods = {}
            else:
                print(f"Target column: {self.target_column}")
                self.missing_periods = columns_info[self.target_column].get("missing_periods", {})

            print(f"Found {len(self.missing_periods)} missing periods")
            return self.target_column, self.missing_periods

        except Exception as e:
            print(f"Error reading JSON file: {e}")
            self.target_column = None
            self.missing_periods = {}
            return None, {}

    def load_all_data(self):
        """加载所有数据和配置"""
        self.load_data()
        self.load_json_config()
        return self.df_complete, self.df_imputed, self.target_column, self.missing_periods, self.time_column

    def visualize_missing_period_comparison(self, extension_minutes=5, save_fig=False, save_path=None):
        """为每个空缺时间段创建可视化比较图"""
        if not self.missing_periods or not self.target_column:
            print("No missing periods or target column to visualize")
            return

        if not self.time_column:
            print("No time column found, cannot create time-based visualization")
            return

        # 检查目标列是否存在
        if self.target_column not in self.df_complete.columns:
            print(f"Warning: Target column '{self.target_column}' not found in data")
            return

        for method_name, df in self.df_imputed.items():
            if self.target_column not in df.columns:
                print(f"Warning: Target column '{self.target_column}' not found in {method_name} data")
                return

        # 为每个空缺时间段创建图表
        figures = []
        for period_id, period_times in self.missing_periods.items():
            print(f"\nVisualizing missing period {period_id}: {period_times[0]} to {period_times[1]}")

            # 解析时间段
            start_time = pd.to_datetime(period_times[0])
            end_time = pd.to_datetime(period_times[1])

            # 扩展时间范围
            extended_start = start_time - timedelta(minutes=extension_minutes)
            extended_end = end_time + timedelta(minutes=extension_minutes)

            print(f"Extended time range: {extended_start} to {extended_end}")

            # 从完整数据中提取该时间段的数据
            mask_complete = (self.df_complete[self.time_column] >= extended_start) & (
                    self.df_complete[self.time_column] <= extended_end)
            period_data_complete = self.df_complete[mask_complete].copy()

            if len(period_data_complete) == 0:
                print(f"Warning: No data found in extended time range for period {period_id}")
                continue

            print(f"Found {len(period_data_complete)} data points in extended range")

            # 创建图表
            fig, ax = plt.subplots(figsize=(16, 10))

            # 绘制完整数据
            ax.plot(period_data_complete[self.time_column], period_data_complete[self.target_column],
                    'black', label='Complete Data', linewidth=3, alpha=0.9, marker='o', markersize=6)

            # 绘制各插值方法的数据
            for i, (method_name, df) in enumerate(self.df_imputed.items()):
                color_idx = i % len(self.colors)
                line_style_idx = i % len(self.line_styles)
                marker_idx = i % len(self.markers)

                # 从插值数据中提取相同时间段
                mask_imputed = (df[self.time_column] >= extended_start) & (df[self.time_column] <= extended_end)
                period_data_imputed = df[mask_imputed].copy()

                if len(period_data_imputed) > 0:
                    # 使用不同的颜色、线型和标记来区分不同的插值方法
                    ax.plot(period_data_imputed[self.time_column], period_data_imputed[self.target_column],
                            linestyle=self.line_styles[line_style_idx],
                            color=self.colors[color_idx],
                            marker=self.markers[marker_idx],
                            markersize=4,
                            label=f'{method_name}',
                            linewidth=2.5,
                            alpha=0.8)

            # 设置图表属性
            ax.set_title(f'Missing Period {period_id} - Imputation Comparison\n{self.target_column}',
                         fontsize=16, fontweight='bold', pad=20)
            ax.set_xlabel('Time', fontsize=14)
            ax.set_ylabel(f'{self.target_column} Value', fontsize=14)

            # 优化图例显示
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.,
                      fontsize=12, framealpha=0.9)

            ax.grid(True, alpha=0.3)

            # 格式化x轴时间显示
            plt.gcf().autofmt_xdate()

            # 添加文本说明
            missing_duration = end_time - start_time
            ax.text(0.02, 0.98,
                    f'Missing: {start_time.strftime("%H:%M:%S")} to {end_time.strftime("%H:%M:%S")}\nDuration: {missing_duration}',
                    transform=ax.transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
                    fontsize=12)

            # 调整布局以适应图例
            plt.tight_layout()

            # 保存图片
            if save_fig:
                if save_path is None:
                    save_path = f"missing_period_{period_id}.png"
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Figure saved as {save_path}")

            plt.show()
            figures.append(fig)

        return figures

    def get_data_info(self):
        """获取数据信息"""
        info = {
            'complete_data_shape': self.df_complete.shape if self.df_complete is not None else None,
            'imputed_methods': list(self.df_imputed.keys()),
            'target_column': self.target_column,
            'missing_periods_count': len(self.missing_periods),
            'time_column': self.time_column
        }
        return info

    def run_visualization(self, extension_minutes=5, save_fig=False, save_path=None):
        """运行完整的可视化流程"""
        # 加载数据
        self.load_all_data()

        # 获取数据信息
        info = self.get_data_info()
        print("Data Information:")
        for key, value in info.items():
            print(f"  {key}: {value}")

        # 生成可视化
        figures = self.visualize_missing_period_comparison(
            extension_minutes=extension_minutes,
            save_fig=save_fig,
            save_path=save_path
        )

        return figures


# 使用示例
def main():
    # 文件路径配置
    complete_file = r"d:\lz_workfile\缺失值填补测试数据集\B1-05-1号锅炉MFT.parquet"

    imputed_files = {
        'Mean Fill': r"D:\lz_workfile\缺失值填补测试数据集\filled_data_mean_fill.csv",
        'Backward Fill': r"D:\lz_workfile\缺失值填补测试数据集\filled_data_backward_fill.csv",
        'Forward Fill': r"D:\lz_workfile\缺失值填补测试数据集\filled_data_forward_fill.csv",
        'KNN Impute': r"D:\lz_workfile\缺失值填补测试数据集\filled_data_knn_impute.csv",
        'Linear Fill': r"D:\lz_workfile\缺失值填补测试数据集\filled_data_linear_interpolation.csv",
        # 'PSW Impute': "/home/xiatianhao/fill_result/fill_data/500_0.05_impute.csv"
    }

    json_file = r"d:\lz_workfile\缺失值填补测试数据集\B1-05-1号锅炉MFT_质量检测报告.json"

    # 创建可视化器实例
    visualizer = DataImputationVisualizer(complete_file, imputed_files, json_file)

    # 运行可视化
    visualizer.run_visualization(extension_minutes=2, save_fig=False)


if __name__ == "__main__":
    main()
