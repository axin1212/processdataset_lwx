import os
import pandas as pd
from pathlib import Path


def find_description_by_tag(folder_path, tag_names):
    """
    在指定文件夹中查找包含位号的csv文件，并获取description

    参数:
        folder_path: 文件夹路径
        tag_names: 位号名称列表或单个位号名称

    返回:
        字典格式：{位号名称: description} 或 None
    """
    if isinstance(tag_names, str):
        tag_names = [tag_names]

    results = {}

    # 遍历文件夹中的所有csv文件
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.endswith('.csv'):
                file_path = os.path.join(root, file)

                try:
                    # 读取csv文件
                    df = pd.read_csv(file_path)

                    # 检查是否包含所需的列
                    if 'column_name' in df.columns and 'description' in df.columns:
                        # 查找匹配的位号
                        for tag in tag_names:
                            if tag not in results:  # 只查找尚未找到的位号
                                matched_row = df[df['column_name'] == tag]
                                if not matched_row.empty:
                                    description = matched_row.iloc[0]['description']
                                    results[tag] = description
                                    print(f"在文件 {file_path} 中找到位号 '{tag}'")

                    # 如果已经找到所有位号，提前退出
                    if len(results) == len(tag_names):
                        return results

                except Exception as e:
                    print(f"读取文件 {file_path} 时出错: {e}")
                    continue

    # 返回结果
    if results:
        return results
    else:
        print("未找到匹配的位号信息")
        return None


# 使用示例
if __name__ == "__main__":
    # 请在这里提供实际信息
    folder_address = "/5T-1-FTP/Industrial_Net/Process_Data/Process_Data_base_DCS/安徽华尔泰/"  # 请替换为实际路径
    tag_names = ["SIC_P1703A.MV"]  # 请替换为实际位号名称

    # 调用函数
    result = find_description_by_tag(folder_address, tag_names)

    if result:
        print("\n找到的位号对应关系:")
        for tag, desc in result.items():
            print(f"{tag}: {desc}")
    else:
        print("未找到任何匹配的位号")