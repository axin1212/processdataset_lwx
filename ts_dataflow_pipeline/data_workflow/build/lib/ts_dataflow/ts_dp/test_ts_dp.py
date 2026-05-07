from ts_dataflow.ts_dp.Fill import *


# 假设的时间列名
time_column = 'timeStamp'

# 创建填充器
filler = TimeSeriesGapFiller(time_column=time_column)

# 示例数据
original_df = pd.read_csv("/home/5tpub1/lwx/数据工作流/data_workflow/output_file/123_processed.csv")

# 使用所有方法进行填充
results = filler.fill_gaps_all_methods(
    df=original_df,
    json_file_path="/home/5tpub1/lwx/数据工作流/data_workflow/output_file/检测结果_20251024_094457.json",  # 改为文件路径
    methods=None,  # 使用所有可用方法
    max_gap_length=10000,
)