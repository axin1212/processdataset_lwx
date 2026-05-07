####  数据工作流工具集说明文档

###  项目概述
   本项目包含两个数据转换工具，用于处理 CSV 格式的长表数据，将其转换为便于分析的宽表结构，并提供缺失值分析功能，适用于不同场景下的表格数据重塑需求。
   
## 工具 1：csv 长表转宽表工具（longtable_converter1.py）

  # 功能说明
   专门处理 csv格式的长表数据，将 "时间戳 + 位号 + 值" 结构的长表转换为以时间戳为索引、位号为列的宽表，并分析数据缺失情况。

  # 适用输入格式（csv 文件）
    列位置定义（从左到右，索引 0 开始）：
        第 0 列：时间戳列（列名不限，存储时间信息，如 "2025-05-29 00:00:00"）
        第 1 列：位号名列（列名不限，存储位号标识，如 "TAG_001" 等）
        第 2 列：记录值列（列名不限，存储对应时间戳 + 位号的测量值，数值类型）
    ### 数据示例：
        app_time	tag_name	tag_value
        2025-05-29 00:00:00	TAG_001	123.45
        2025-05-29 00:00:00	TAG_002	67.89
  # 转换逻辑
        以时间戳为基准，将相同时间点的不同位号记录值横向展开，位号名直接作为宽表的列名，处理重复数据时取第一个值。

    ###转换后示例：  
        app_time	TAG_001	TAG_002
        2025-05-29 00:00:00	123.45	67.89

  # 核心功能
        1.读取 csv文件中指定工作表（默认 "Sheet1"）的数据
        2.基于固定列位置进行透视转换
        3.自动生成输出文件路径（可自定义）
        4.分析转换后宽表的缺失值情况（数量及比例）
  # 使用方法
    # 示例代码
    input_file_path = r'C:\path\to\your\input.xlsx'  # 输入Excel文件路径
    output_file_path = None  # 可选：自定义输出路径，None则自动生成
    
    # 创建转换器实例并执行处理流程
    converter = LongToWideConverterPro(input_file_path, output_file_path)
    converter.process_data()

## 工具 2：csv长表转宽表工具（longtable_converter2.py）
  # 功能说明
   专门处理 Excel 格式的长表数据，将 "id + 时间戳 + 节点 + 特征值" 结构的长表转换为以时间戳为索引、位号为列的宽表，并分析数据缺失情况。

  # 适用输入格式（JSON 文件）
    ### 数据示例：
        列位置定义（从左到右，索引 0 开始）：
        第 0 列：id 列（唯一标识，转换时自动排除）
        第 1 列：时间戳列（存储时间信息，如 "2025-05-29 00:00:00"）
        第 2 列：节点位号列（存储节点标识，如 2、5、7 等）
        第 3 列及以后：特征列（存储节点的各项属性，如压降、压力、温度等）

  # 转换逻辑
        以时间戳为基准，将相同时间点的不同节点特征横向展开，生成格式为 "特征名_节点位号" 的列（如 "压降_2"、"压力_5"），缺失值填充为 0。

    ### 转换后示例：  
        time	压降_2	压力_2	温度_2	压降_5	压力_5	温度_5
        2025-05-29 00:00:00	0	890	183	57000	900	155

  # 核心功能
        1.读取 csv 格式的长表数据
        2.基于固定列位置进行宽表转换
        3.自动生成输出文件路径（可自定义）
        4.分析原始数据中特征列的缺失值情况（数量及比例）
  # 使用方法
    # 示例代码
        # 示例代码
        input_file_path = r'C:\path\to\your\input.csv'  # 输入CSV文件路径
        output_file_path = None  # 可选：自定义输出路径，None则自动生成
        
        # 创建转换器实例并执行处理流程
        converter = LongToWideConverter(input_file_path, output_file_path)
        converter.process_data()

## 工具 3：json文件 转宽表工具（jsondata_converter_new.py）
  # 功能说明
   专门处理 JSON 格式的多变量时序数据，将其转换为以秒级时间戳为索引、各变量为列的宽表，并分析各变量的时间间隔分布特征（如最频繁间隔、分布统计等）。

  # 适用输入格式（Excel 文件）
        数据结构定义：
            顶层包含 "datas" 字段，其值为变量对象列表
            每个变量对象包含   "object" 字段（变量名称）和 "values" 字段（数据列表）每个数据项包含 "timestamp" 字段（时间戳，微秒或毫秒级）和 "value" 字段（变量值）
    ### 数据示例：
        {
          "code": 0,
          "datas": [
            {
              "error_code": 0,
              "object": "IS_4PQLL",
              "result_type": 131074,
              "values": [
                {
                  "quality": 1024,
                  "status": 0,
                  "timestamp": 1730390547618600,
                  "value": 0.0
                },
                {
                  "quality": 1024,
                  "status": 0,
                  "timestamp": 1730390847615300,
                  "value": 0.0
                },
                ...
            {
              "error_code": 0,
              "object": "IS_5PQLL",
              "result_type": 131074,
              "values": [
                {
                  "quality": 1024,
                  "status": 4,
                  "timestamp": 1730390404000000,
                  "value": 5.061119079589844
                },
                {
                  "quality": 1024,
                  "status": 4,
                  "timestamp": 1730390412000000,
                  "value": 4.841396808624268
                },
  # 转换逻辑
        1.读取 JSON 数据并提取所有变量的时序信息
        2.将linux时间戳转换为秒级标准时间格式（如 "25/11/01 00:00:00"）
        3.生成全局完整的秒级时间序列（从最早到最晚时间戳）
        4.以时间戳为基准，将各变量数据横向合并，缺失值保留为 NaN

    ### 转换后示例：  
        timestamp IS_4PQLLe IS_5PQLL
        2025/11/01 00:00:00 0.0 5.061119079589844
        1025/11/01 00:00:01 0.0 4.841396808624268

  # 核心功能
        1.支持读取 JSON 格式的多变量时序数据，自动处理格式错误
        2.智能识别时间戳精度（微秒 / 毫秒），统一转换为秒级标准时间格式
        3.生成包含完整秒级时间序列的宽表 CSV，确保时间维度连续
        4.分析各变量的时间间隔特征：
            计算相邻时间戳的间隔（秒级）
            统计间隔分布及出现次数
            识别最频繁出现的时间间隔
        5.自动生成输出文件路径（支持自定义），当目标路径权限不足时自动备份到桌面
  # 使用方法
    # 示例代码
        # 示例代码
        from ts_dataflow.ts_data_pre_check import JsonToCsvConverter   # 导入工具包

        input_json_path = r'C:\path\to\your\input.json' # 输入 JSON 文件路径
        output_csv_path = None # 可选：自定义 CSV 输出路径，None 则自动生成
        interval_json_path = None # 可选：自定义时间间隔分析结果的 JSON 输出路径，None 则自动生成
        
        json_converter = JsonToCsvConverter(input_json_path)
        json_converter.run_converter()  # 一键转换

## 通用说明
# 依赖环境
Python 3.x
pandas（数据处理核心库）
openpyxl（Excel 文件处理依赖，需额外安装） 

# 安装依赖命令：
pip install pandas openpyxl

# 输出文件命名规则
未指定输出路径时，工具会自动在输入文件同目录生成输出文件：
Excel 工具：原文件名_wide.xlsx
CSV 工具：原文件名_wide.csv

# 处理流程
所有工具均遵循统一处理流程：
读取输入文件数据
执行长表转宽表转换
保存转换后的宽表数据
分析数据缺失值情况并输出报告
