import os
import re
import pandas as pd
import numpy as np
import matplotlib
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pyarrow.parquet as pq
from functorch.dim import use_c

from data_read import find_description_by_tag
# 方法1: 尝试使用系统中常见的中文字体
matplotlib.font_manager.fontManager.addfont(r'/home/xiatianhao/SimHei.ttf')
# 设置 Matplotlib 使用 SimHei 字体
matplotlib.rc('font', family='SimHei')
plt.rcParams['font.sans-serif'] = ['SimHei']  # 正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False

def extract_info_from_txt(file_path):
    """从txt文件中提取时间范围、y变量和结论"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 提取时间范围
    time_pattern = r"'start_time': Timestamp\('([^']+)'\), 'end_time': Timestamp\('([^']+)'\)"
    time_match = re.search(time_pattern, content)

    # 提取y变量
    y_pattern = r"'y': \[([^]]+)\]"
    y_match = re.search(y_pattern, content)

    x_pattern = r"'u': \[([^]]+)\]"
    x_match = re.search(x_pattern, content)

    # 提取结论
    conclusion_pattern = r"结论：([^\n]+)"
    conclusion_match = re.search(conclusion_pattern, content)

    if time_match and y_match and conclusion_match and x_match:
        start_time = pd.to_datetime(time_match.group(1))
        end_time = pd.to_datetime(time_match.group(2))

        # 提取y变量名，去掉引号
        y_var_str = y_match.group(1).strip()
        x_var_str = x_match.group(1).strip()
        x_var = x_var_str.replace("'", "").replace('"', '').split(',')
        x_var = [item.strip() for item in x_var if item.strip()]
        print(x_var)
        # 处理可能的引号
        if y_var_str.startswith("'") and y_var_str.endswith("'"):
            y_vars = [y_var_str[1:-1]]
        elif y_var_str.startswith('"') and y_var_str.endswith('"'):
            y_vars = [y_var_str[1:-1]]
        else:
            y_vars = [y_var_str]

        conclusion = conclusion_match.group(1).strip()

        return {
            'start_time': start_time,
            'end_time': end_time,
            'y_vars': y_vars,
            'x_vars':x_var,
            'conclusion': conclusion
        }
    return None


def process_all_folders(base_folder):
    """处理所有子文件夹，提取信息"""
    results = []

    for i in range(1, 8):
        folder_path = os.path.join(base_folder, str(i))
        if os.path.exists(folder_path):
            txt_files = [f for f in os.listdir(folder_path) if f.endswith('.txt')]

            if txt_files:
                txt_file = os.path.join(folder_path, txt_files[0])
                info = extract_info_from_txt(txt_file)
                if info:
                    info['folder'] = i
                    results.append(info)

    return results


def create_color_mapping(conclusions):
    """为不同的结论创建颜色映射"""
    # 预定义颜色列表
    colors = [
        '#FFCCCC',  # 浅红色
        '#CCE5FF',  # 浅蓝色
        '#E2D9F3',  # 浅紫色
        '#FEF3CD',  # 橙色系
        '#FFF3CD',  # 浅黄色
        '#F8D7DA',  # 粉色系
        '#D1ECF1',  # 青色系
        '#D4EDDA',  # 浅绿色

    ]

    unique_conclusions = list(set(conclusions))
    color_mapping = {}

    for i, conclusion in enumerate(unique_conclusions):
        color_mapping[conclusion] = colors[i % len(colors)]

    return color_mapping


def downsample_to_5000(df, time_column, value_column):
    """将整个时间序列降采样到5000个点，正确保持时间格式"""
    # 确保时间列是datetime类型
    if not pd.api.types.is_datetime64_any_dtype(df[time_column]):
        df[time_column] = pd.to_datetime(df[time_column])

    # 按时间排序并确保没有重复
    df_sorted = df.sort_values(time_column).drop_duplicates(subset=time_column)

    # 如果数据点数已经小于等于5000，直接返回
    if len(df_sorted) <= 5000:
        result_df = df_sorted.copy()
        return result_df

    # 计算原始时间的数值表示（从1970-01-01开始的秒数，避免使用纳秒可能导致的溢出）
    # 使用timestamp()方法将datetime转换为浮点数秒数
    time_seconds = df_sorted[time_column].apply(lambda x: x.timestamp()).values

    # 创建等间隔的新时间点（秒数）
    new_time_seconds = np.linspace(
        time_seconds.min(),
        time_seconds.max(),
        5000
    )

    # 使用线性插值获取新时间点的值
    downsampled_values = np.interp(
        new_time_seconds,
        time_seconds,
        df_sorted[value_column].values
    )

    # 将秒数转换回datetime
    new_times = pd.to_datetime(new_time_seconds, unit='s')

    # 创建降采样后的DataFrame
    downsampled_df = pd.DataFrame({
        time_column: new_times,
        value_column: downsampled_values
    })

    return downsampled_df


def plot_with_background_colors(df, time_ranges, color_mapping, time_column, value_column,tag_descriptions=None):
    """绘制折线图并用不同颜色背景标记不同时间段"""
    fig, ax = plt.subplots(figsize=(15, 8))

    # 绘制折线图
    ax.plot(df[time_column], df[value_column], 'b-', linewidth=1, alpha=0.8, label=value_column)

    # 为每个时间范围添加背景色（基于原始时间范围，不依赖降采样数据）
    for time_range in time_ranges:
        start_time = time_range['start_time']
        end_time = time_range['end_time']
        conclusion = time_range['conclusion']
        color = color_mapping[conclusion]

        # 直接使用原始时间范围绘制背景色
        ax.axvspan(start_time, end_time,
                   alpha=0.3, color=color, label=f'{conclusion} (Folder {time_range["folder"]})')

    # 设置图形属性
    ax.set_xlabel('时间', fontsize=12)
    ax.set_ylabel(value_column, fontsize=12)
    ax.set_title(f'时间序列图（不同时间段用不同颜色背景标记）\n共标记了{len(time_ranges)}个时间段，按结论分类着色',
                 fontsize=14)

    # 添加图例（避免重复）
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper left', bbox_to_anchor=(1.05, 1))
    if tag_descriptions:
        # 创建描述文本
        desc_text = "位号描述:\n"
        for tag, desc in tag_descriptions.items():
            desc_text += f"• {tag}: {desc}\n"

        # 在图表左上角添加文本框
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.98, 0.02, desc_text, transform=ax.transAxes, fontsize=9,
                verticalalignment='bottom', bbox=props)

    # 设置x轴范围为所有时间范围的并集
    if len(time_ranges) > 0:
        all_start_times = [tr['start_time'] for tr in time_ranges]
        all_end_times = [tr['end_time'] for tr in time_ranges]
        display_start = min(all_start_times)
        display_end = max(all_end_times)

        # 检查是否还有数据在时间范围之外
        data_start = df[time_column].min()
        data_end = df[time_column].max()

        # 确保显示范围包含所有标记的时间范围和数据范围
        x_min = min(display_start, data_start)
        x_max = max(display_end, data_end)

        # 稍微扩展一下范围以便更好地显示
        time_span = x_max - x_min
        padding = time_span * 0.05  # 5%的padding
        ax.set_xlim(x_min - padding, x_max + padding)

    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig, ax


def create_summary_dataframe(time_ranges, color_mapping):
    """创建汇总信息的数据框"""
    summary_data = []
    for tr in time_ranges:
        summary_data.append({
            '文件夹': tr['folder'],
            '开始时间': tr['start_time'],
            '结束时间': tr['end_time'],
            'y变量': tr['y_vars'][0] if tr['y_vars'] else '',
            '结论': tr['conclusion'],
            '颜色': color_mapping[tr['conclusion']],
            '持续时间': tr['end_time'] - tr['start_time']
        })

    summary_df = pd.DataFrame(summary_data)
    summary_df = summary_df.sort_values('开始时间')
    return summary_df


def calculate_time_range_overlap(df, time_ranges, time_column):
    """计算每个时间范围在数据中的覆盖情况"""
    results = []

    for tr in time_ranges:
        start_time = tr['start_time']
        end_time = tr['end_time']

        # 找出在时间范围内的数据点
        mask = (df[time_column] >= start_time) & (df[time_column] <= end_time)
        points_in_range = mask.sum()

        # 计算时间范围的开始和结束在数据中是否有对应点
        has_start_point = any(df[time_column] == start_time)
        has_end_point = any(df[time_column] == end_time)

        results.append({
            'folder': tr['folder'],
            'start_time': start_time,
            'end_time': end_time,
            'points_in_range': points_in_range,
            'has_start_point': has_start_point,
            'has_end_point': has_end_point,
            'data_start': df[time_column].min(),
            'data_end': df[time_column].max()
        })

    return results

def read_1_parquet(parquet_folder, target_columns):
    """读取并合并parquet文件，优化内存使用"""
    # 获取所有parquet文件
    parquet_files = []
    for root, dirs, files in os.walk(parquet_folder):
        for file in files:
            if file.endswith('.parquet') and 'processed' not in file:
                parquet_files.append(os.path.join(root, file))

    if not parquet_files:
        return None

    for file_path in parquet_files:
        try:
            # 只读取列信息，不加载数据
            table = pq.read_table(str(file_path))
            file_columns = table.column_names

            # 找出需要且未处理的列
            if target_columns in file_columns:
                return str(file_path)


        except Exception as e:
            print("读取文件失败：",e)



# 主程序
def process_data_with_time_ranges(base_folder, parquet_path, time_column='时间'):
    """
    处理数据并生成带有时间范围背景色的图表

    参数:
    base_folder: 包含1-5子文件夹的根目录路径
    df: DataFrame，包含时间列和需要分析的数据列
    time_column: 时间列的列名（默认为'时间'）
    """

    # 1. 从所有文件夹中提取信息
    print("正在从子文件夹中提取信息...")
    time_ranges = process_all_folders(base_folder)

    if not time_ranges:
        print("错误: 未从文件夹中提取到任何有效信息")
        return None, None, None, None

    print(f"成功提取了 {len(time_ranges)} 个时间段的信息")

    # 显示提取的信息
    for i, tr in enumerate(time_ranges):
        y_var = tr['y_vars'][0] if tr['y_vars'] else '未知'
        print(
            f"文件夹 {tr['folder']}: {tr['start_time']} 到 {tr['end_time']}, y变量: {y_var}, 结论: {tr['conclusion']}")

    # 2. 检查y变量是否一致
    y_vars_set = set([tr['y_vars'][0] for tr in time_ranges if tr['y_vars']])
    if len(y_vars_set) > 1:
        print(f"警告: 不同文件夹中的y变量不一致: {y_vars_set}")
        print("将使用第一个文件夹中的y变量")

    # 3. 获取目标列名
    value_column = time_ranges[0]['y_vars'][0] if time_ranges[0]['y_vars'] else None
    u_column=time_ranges[0]['x_vars'] if time_ranges[0]['x_vars'] else None
    u_column.append(value_column)
    print(u_column)
    tag_dec=find_description_by_tag(parquet_path,u_column)
    print(tag_dec)
    if not value_column:
        print("错误: 未能从txt文件中提取y变量名")
        return None, None, None, None

    print(f"\n目标列名: {value_column}")
    df_path=read_1_parquet(parquet_path, value_column)
    df = pd.read_parquet(str(df_path),columns=[time_column,value_column])

    # 4. 检查DataFrame中是否有目标列
    if value_column not in df.columns:
        print(f"错误: DataFrame中没有找到列 '{value_column}'")
        print(f"DataFrame中的列: {df.columns.tolist()}")

        # 尝试查找类似的列
        similar_cols = [col for col in df.columns if value_column.lower() in col.lower()]
        if similar_cols:
            print(f"找到相似的列: {similar_cols}")
            if len(similar_cols) == 1:
                print(f"将使用 '{similar_cols[0]}' 作为目标列")
                value_column = similar_cols[0]
            else:
                print("请手动指定目标列名")
                return None, None, None, None
        else:
            return None, None, None, None

    # 5. 检查时间列是否存在
    if time_column not in df.columns:
        print(f"错误: DataFrame中没有找到时间列 '{time_column}'")
        print(f"DataFrame中的列: {df.columns.tolist()}")
        return None, None, None, None

    # 6. 检查数据是否覆盖时间范围
    print(f"\n检查数据时间范围:")
    data_start = pd.to_datetime(df[time_column].min())
    data_end = pd.to_datetime(df[time_column].max())
    print(f"数据时间范围: {data_start} 到 {data_end}")

    for tr in time_ranges:
        if tr['start_time'] < data_start:
            print(f"警告: 文件夹 {tr['folder']} 的开始时间 {tr['start_time']} 早于数据开始时间")
        if tr['end_time'] > data_end:
            print(f"警告: 文件夹 {tr['folder']} 的结束时间 {tr['end_time']} 晚于数据结束时间")

    # 7. 创建颜色映射
    conclusions = [tr['conclusion'] for tr in time_ranges]
    color_mapping = create_color_mapping(conclusions)

    print(f"\n结论颜色映射:")
    for conclusion, color in color_mapping.items():
        print(f"  '{conclusion}': {color}")

    # 8. 对整个时间序列降采样到5000个点
    print(f"\n开始降采样整个时间序列到5000个点...")
    print(f"原始数据点数: {len(df)}")

    downsampled_df = downsample_to_5000(df, time_column, value_column)

    print(f"降采样后数据点数: {len(downsampled_df)}")

    # 9. 检查降采样后的时间范围覆盖
    print("\n降采样后数据时间范围:")
    downsampled_start = downsampled_df[time_column].min()
    downsampled_end = downsampled_df[time_column].max()
    print(f"降采样数据时间范围: {downsampled_start} 到 {downsampled_end}")

    # 10. 计算每个时间范围在数据中的覆盖情况
    print("\n计算每个时间范围在降采样数据中的覆盖情况:")
    overlap_info = calculate_time_range_overlap(downsampled_df, time_ranges, time_column)

    for info in overlap_info:
        print(f"文件夹 {info['folder']}: 时间范围内有 {info['points_in_range']} 个数据点")

    # 11. 创建汇总信息表
    summary_df = create_summary_dataframe(time_ranges, color_mapping)
    print("\n时间段汇总信息:")
    print(summary_df.to_string(index=False))

    # 12. 创建图表
    print("\n正在生成图表...")
    fig, ax = plot_with_background_colors(downsampled_df, time_ranges, color_mapping, time_column, value_column,tag_dec)

    return fig, summary_df, downsampled_df, value_column



# 使用示例
if __name__ == "__main__":
    # 假设您的文件夹结构

    for i in range(1122,1123):
        base_folder = f"/home/xiatianhao/results/batch_{i}/"
        parquet_folder = "/5T-1-FTP/Industrial_Net/Process_Data/Process_Data_base_DCS/安徽华尔泰/"  # 请替换为实际路径
        if os.path.exists(base_folder):
            print(f'开始第{i}个任务')
            # 运行处理函数
            fig, summary_df, downsampled_df, value_column = process_data_with_time_ranges(base_folder,parquet_folder)
            if fig is not None:
                plt.show()

                    # 保存结果
                fig.savefig(f'/home/xiatianhao/results/batch_{i}/time_series_with_marked_periods.png', dpi=300, bbox_inches='tight')

                print(f"\n结果已保存:")
                print(f"- 图表: time_series_with_marked_periods.png")
                print(f"- 使用的目标列: {value_column}")