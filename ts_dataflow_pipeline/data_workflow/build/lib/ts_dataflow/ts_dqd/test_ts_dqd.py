from ts_dataflow.ts_dqd.quality_check import *

# # 示例用法1：从文件加载
file_path = "/home/5tpub1/lwx/数据工作流/123.csv"
output_dir = "output_file"
checker = DataQualityChecker(file_path=file_path, output_dir=output_dir)
processed_df, results, columns = checker.run_all_checks()

processed_df.to_csv("/home/5tpub1/lwx/数据工作流/123_ok.csv", index=False)
# print(results)
