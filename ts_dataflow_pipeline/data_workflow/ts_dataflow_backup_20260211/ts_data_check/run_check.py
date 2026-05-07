from data_quality_checker import DataQualityChecker
from collections import defaultdict

if __name__ == "__main__":
    # 配置检测参数
    input_file = r"C:\Users\lizhuang1\Documents\WXWork\1688856376699463\Cache\File\2025-10\500_0.05_false.csv" # 替换为实际文件路径
    output_dir = r"C:\Users\lizhuang1\Documents\WXWork\1688856376699463\Cache\File\2025-10"  # 结果输出目录

    # 初始化检查器并运行
    checker = DataQualityChecker(
        file_path=input_file,
        output_dir=output_dir
    )
    processed_data, results,timename = checker.run_all_checks()
    # 打印结果摘要
    print(f"检测完成！处理后数据共{len(processed_data)}行")
