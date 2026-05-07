# 数据工作流工具集说明文档
一个完整的数据处理工作流工具集，包含数据预处理、质量检测、数据处理、数据可视化、异常检测、模型评估和全局数据质量检测模块七大模块。

🏗️ 项目架构
```text
    ts_dataflow/
    ├── ts_data_pre_check/         # 数据预处理模块（将非标准的数据格式转换为标准的时序宽表）
    ├── ts_data_check/             # 数据质量检测模块（检测csv或者parquet文件的规范性、唯一性和完整性）
    ├── ts_data_process/           # 数据处理模块（涵盖不同缺失值填补方法、布尔数据转换）
    ├── ts_data_visualization/     # 数据可视化模块（不同填充方法的可视化）
    ├── ts_data_anomalydetect/     # 异常检测模块（集成多种异常检测方法）
    ├── ts_evaluation/             # 模型评估模块（预测模型评估指标，如rmse，mae，r2，vgs等）
    ├── ts_data_quality_analyzer/  # 全局数据质量检测模块（空值、重复值、零值、一值、唯一值、负值检测、恒定值检测）
    └── setup.py                   # 安装配置
```

## 📦 安装（安装整个工具集）
```bash
pip install ts_dataflow-1.0.7-py3-none-any.whl
```

### 依赖环境
Python 3.6+
### 第三方库
第三方依赖库：pandas, psutil, pyarrow, openpyxl, numpy, scikit-learn, chardet, matplotlib, plotly pyod joblib  torch suod numba scipy

### 一键安装依赖
```bash
pip install pandas psutil pyarrow openpyxl numpy scikit-learn chardet matplotlib plotly pyod joblib scipy torch suod numba
```       
  
🔧 模块详解
## 1. 数据预处理模块 (ts_data_pre_check)
    在数据进入质量检测前的预处理工具，支持多种数据格式转换(转换成标准的宽表)。

### 1.1主要功能
    JSON数据转换: 将时序JSON数据转换为规整的CSV格式（支持一种特定结构）
    长表转宽表: 支持CSV和Excel格式的长表数据转换 (支持两种特定结构)
    数据聚合: 多文件按列合并，支持CSV和Parquet格式

#### 1.1.1 JSON数据转换（jsondata_converter_new.py）
##### 功能说明
      将时序JSON数据转换为规整的CSV格式，支持时间戳转换和变量合并。
##### 数据示例：
```json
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
```

##### 转换逻辑
        1.读取 JSON 数据并提取所有变量的时序信息
        2.将linux时间戳转换为秒级标准时间格式（如 "25/11/01 00:00:00"）
        3.生成全局完整的秒级时间序列（从最早到最晚时间戳）
        4.以时间戳为基准，将各变量数据横向合并，缺失值保留为 NaN

##### 转换后示例：
        timestamp IS_4PQLLe IS_5PQLL
        2025/11/01 00:00:00 0.0 5.061119079589844
        1025/11/01 00:00:01 0.0 4.841396808624268

##### 核心功能
        1.支持读取 JSON 格式的多变量时序数据，自动处理格式错误
        2.智能识别时间戳精度（微秒 / 毫秒），统一转换为秒级标准时间格式
        3.生成包含完整秒级时间序列的宽表 CSV，确保时间维度连续
        4.分析各变量的时间间隔特征：
            计算相邻时间戳的间隔（秒级）
            统计间隔分布及出现次数
            识别最频繁出现的时间间隔
        5.自动生成输出文件路径（支持自定义），当目标路径权限不足时自动备份到桌面

##### 使用方法
```python
        """
        输入文件：待转换的json文件（必要）
                输出文件地址（可选）
                推测时间间隔信息文件的地址（可选）
        输出文件：转换完的宽表（csv）
                推测时间间隔信息文件（json）       
        """
        from ts_dataflow.ts_data_pre_check import JsonToCsvConverter   # 导入工具包

        input_json_path = r'C:\path\to\your\input.json' # 输入 JSON 文件路径
        output_csv_path = None # 可选：自定义 CSV 输出路径，None 则自动生成
        interval_json_path = None # 可选：自定义时间间隔分析结果的 JSON 输出路径，None 则自动生成
            
        json_converter = JsonToCsvConverter(input_json_path)
        json_converter.run_converter()  # 一键转换
```
  
#### 1.1.2 长表转宽表
##### 支持表结构1：（longtable_converter1.py）
###### 功能说明
   专门处理 excel和csv 格式的长表数据，将 "时间戳 + 位号 + 值" 结构的长表转换为以时间戳为索引、位号为列的宽表，并分析数据缺失情况。

###### 适用输入格式（csv 文件）
    列位置定义（从左到右，索引 0 开始）：
        第 0 列：时间戳列（列名不限，存储时间信息，如 "2025-05-29 00:00:00"）
        第 1 列：位号名列（列名不限，存储位号标识，如 "TAG_001" 等）
        第 2 列：记录值列（列名不限，存储对应时间戳 + 位号的测量值，数值类型）
    数据示例：
        app_time	tag_name	tag_value
        2025-05-29 00:00:00	TAG_001	123.45
        2025-05-29 00:00:00	TAG_002	67.89
###### 转换逻辑
    以时间戳为基准，将相同时间点的不同位号记录值横向展开，位号名直接作为宽表的列名，处理重复数据时取第一个值。

    转换后示例：  
        app_time	TAG_001	TAG_002
        2025-05-29 00:00:00	123.45	67.89

###### 核心功能
        1.读取 Excel和csv文件中指定工作表（Excel默认 "Sheet1"）的数据
        2.基于固定列位置进行透视转换
        3.自动生成输出文件路径（可自定义）
        4.分析转换后宽表的缺失值情况（数量及比例）
###### 使用方法
    # 示例代码
```python
    """
    输入文件：待转换的Excel或csv文件（必要）
            输出宽表文件地址（可选）
    输出文件：转换完的宽表      
    """
    from ts_dataflow.ts_data_pre_check import LongToWideConverterPro   # 导入工具包

    input_file_path = r'C:\path\to\your\input.xlsx'  # 输入Excel文件路径
    output_file_path = None  # 可选：自定义输出路径，None则自动生成
            
    # 创建转换器实例并执行处理流程
    converter = LongToWideConverterPro(input_file_path, output_file_path)
    converter.process_data()
```

##### 支持表结构2（longtable_converter2.py）
###### 功能说明
   专门处理 csv 格式的长表数据，将 "id + 时间戳 + 节点 + 特征值" 结构的长表转换为以时间戳为索引、位号为列的宽表，并分析数据缺失情况。

###### 适用输入格式
    ### 数据示例：
        列位置定义（从左到右，索引 0 开始）：
        第 0 列：id 列（唯一标识，转换时自动排除）
        第 1 列：时间戳列（存储时间信息，如 "2025-05-29 00:00:00"）
        第 2 列：节点位号列（存储节点标识，如 2、5、7 等）
        第 3 列及以后：特征列（存储节点的各项属性，如压降、压力、温度等）
###### 转换逻辑
    以时间戳为基准，将相同时间点的不同位号记录值横向展开，位号名直接作为宽表的列名，处理重复数据时取第一个值。

    转换后示例：  
        time	压降_2	压力_2	温度_2	压降_5	压力_5	温度_5
        2025-05-29 00:00:00	0	890	183	57000	900	155

###### 核心功能
        1.读取 Excel或csv 文件中指定工作表的数据
        2.基于固定列位置进行透视转换
        3.自动生成输出文件路径（可自定义）
        4.分析转换后宽表的缺失值情况（数量及比例）
###### 使用方法
    # 示例代码
```python
        """
        输入文件：待转换的Excel或csv 文件（必要）
                  输出宽表文件地址（可选）
        输出文件：转换完的宽表（csv）      
        """
        from ts_dataflow.ts_data_pre_check import LongToWideConverter  # 导入工具包

        input_file_path = r'C:\path\to\your\input.xlsx'  # 输入Excel文件路径
        output_file_path = None  # 可选：自定义输出路径，None则自动生成
        
        # 创建转换器实例并执行处理流程
        converter = LongToWideConverter(input_file_path, output_file_path)
        converter.process_data()
```

#### 1.1.3 数据聚合（data_deal_concat.py）
##### 功能说明
  专门处理多个xlsx、CSV和Parquet文件，按列分组聚合，将每个列组的数据从所有输入文件中提取并合并，输出为Parquet文件，同时生成列名文件。

##### 适用输入格式（JSON 文件）
- ** 支持文件类型 **：.csv、.parquet、.parq、.xlsx
- ** 输入目录结构 **：任意包含上述文件的文件夹
- ** 数 据 格 式 **：任意结构化的表格数据，支持：
        xlsx文件
        CSV文件（自动检测编码）
        Parquet文件（小文件，直接全量读取）

##### 转换逻辑
      1.列扫描与规范化：扫描所有文件的列名，检测时间列并统一重命名为指定名称（默认"时间"）：保留首次出现的列顺序，生成全局唯一列名列表
      2.列分组策略：将全局列列表按指定大小分组（如每组500列）,每组独立处理，确保输出文件列数可控
      3.数据聚合:从每个文件中提取当前组所需的列;合并所有文件的对应列数据；支持按行数分片输出，控制单个文件大小
      4.输出格式：
        Parquet文件：存储实际数据
        .columns.txt文件：JSON格式存储列名列表

###### 核心功能
        1.多格式支持：同时处理CSV和Parquet以及xlsx文件
        2.智能编码检测：自动识别CSV文件编码（UTF-8、GB18030等）
        3.时间列统一：自动识别并重命名时间相关列
        4.内存优化：CSV支持分块读取（chunksize）；按行数自动刷出文件，避免内存溢出
        5.列名管理：处理重复列，保留首次出现
        6.灵活分组：可配置每组的列数和行数
###### 使用方法
        示例代码
```python
        """
        输入文件：任意包含.csv、.parquet、.parq的文件夹
        输出文件：转换完的宽表 
        """
        from ts_dataflow.ts_data_pre_check import CSVAggregator

        # 设置输入输出路径
        data_folder = "/path/to/your/data/"  # 包含CSV和Parquet文件的目录
        output_dir = "/path/to/output/"      # 输出目录

        # 创建聚合器实例
        agg = CSVAggregator(
            data_folder, 
            output_dir, 
            verbose=True,           # 显示处理日志
            time_column='时间'      # 统一时间列名
        )

        # 执行聚合处理
        outputs = agg.aggregate_by_column_groups(
            columns_per_parquet=500,      # 每组最多列数
            rows_per_parquet=200000,      # 每个文件最多行数
            chunksize=50000,              # CSV读取块大小
            compression='snappy',         # Parquet压缩格式
            output_prefix='columns_split' # 输出文件前缀
        )

        # 查看生成的文件
        for parquet_path, cols_txt_path in outputs:
            print(f"数据文件: {parquet_path}")
            print(f"列名文件: {cols_txt_path}")
```

## 2. 数据预处理模块 (ts_data_check)
### 2.1 主要功能
      是一个专注于时间序列数据质量检测与修复的Python库，提供了全面的时间序列数据质量评估和处理功能。该库能够自动检测并修复时间格式不规范、时间戳重复、数据缺失等常见的数据质量问题，确保时间序列数据的完整性、规范性和一致性。
### 2.2 核心能力
#### 2.2.1 数据加载与预处理
- **多格式支持**：支持CSV、Parquet等多种数据格式的自动识别和加载
- **智能编码检测**：使用chardet库自动检测CSV文件的编码格式
- **双重表头处理**：自动检测并处理包含重复表头的文件
- **大数据优化**：根据数据规模自动选择单进程或并行处理模式

#### 2.2.3 时间格式规范检测与修复
- **格式规范性检测**：验证时间列是否符合标准格式（默认：%Y-%m-%d %H:%M:%S）
- **智能格式转换**：支持12种常见时间格式的自动识别和转换
- **采样间隔推断**：基于有效时间戳自动推断数据采样间隔
- **异常时间戳修复**：利用前后有效时间戳和采样间隔进行异常修复
- **并行处理优化**：大数据集自动启用并行检测和修复

#### 2.2.3 时间戳唯一性检测与去重
- **重复时间戳检测**：高效检测数据集中的重复时间戳
- **智能去重策略**：
  - 完全重复行自动删除
  - 全为空值重复行保留非空值记录
  - 特征值差异行提供详细信息供人工核查
- **数据重排序**：去重后按时间戳重新排序
- **处理统计报告**：提供详细的去重统计信息

#### 2.2.4 数据完整性检测与缺失分析
- **缺失值统计**：计算每列的缺失数量、缺失率等统计指标
- **缺失时间段检测**：识别连续的缺失数据时间段
- **并行计算优化**：根据数据规模自动选择并行策略（按行分块或按列分块）
- **详细报告生成**：生成包含时间列和所有特征列的完整性报告
- **多维度缺失分析**：从总体和列级别提供缺失情况分析

### 2.3. 技术架构与实现逻辑
#### 2.3.1 核心类结构

| 类名 | 主要职责 | 文件 |
|------|----------|------|
| DataQualityChecker | 主控制器，协调整个检测流程 | "data_quality_checker.py"|
| TimeFormatChecker | 时间格式规范检查与修复 | "time_format_checker.py"|
| TimestampUniquenessChecker | 时间戳唯一性检测与去重 | "timestamp_uniqueness_checker.py" |
| DataIntegrityChecker | 数据完整性检测与缺失分析 | "data_integrity_checker.py"|

### 2.3.2 工作流程

1. **初始化与配置**：创建`DataQualityChecker`实例，设置数据文件路径、时间列名称等参数
2. **数据加载**：根据文件类型自动选择加载方法，并进行初步数据清洗
3. **时间格式检查与修复**：调用`TimeFormatChecker`检测并修复时间格式问题
4. **时间戳唯一性检查与去重**：调用`TimestampUniquenessChecker`处理重复时间戳
5. **数据完整性检测**：调用`DataIntegrityChecker`分析数据缺失情况
6. **结果汇总与保存**：收集各检测阶段的结果，生成综合报告并保存

### 2.4. 使用指南
#### 2.4.1 基本用法
```python 
    """
    输入：待检测的csv或者parquet文件
    输出：1.处理后的csv或者parquet文件
          2. 检测日志json，包括缺失率及缺失对应的时间段等信息
    """
    from ts_dataflow.ts_data_check import DataQualityChecker

    # 创建检测器实例
    checker = DataQualityChecker(
        file_path="data.csv",
        #target_columns=["feature1", "feature2"],  # 可选，默认检测所有列
        #time_column="timestamp",  # 可选，自动检测
        #log_path = r'C:\path\to\your\address'  # 可选，存放检测日志的文件（目录）
        #output_dir = r'C:\path\to\your\address'# 可选，存放检测报告（json）的文件目录
    )
    # 执行完整检测流程
    processed_data, results, timename = checker.run_all_checks()
```

## 3. 数据处理模块 (ts_data_process)
### 3.1 主要功能
   这是一个用于处理时间序列数据的Python工具集，提供布尔特征自动转换和时间序列空缺填充功能。
   
#### 3.1.1 布尔特征自动转换器（auto_bool_encoder.py）
##### 功能说明
   用于自动识别和转换数据集中的布尔/状态型特征，支持超大数据集的分块处理。

##### 主要特征
- **分块处理**：支持大数据集的流式处理，避免内存溢出
- **智能识别**：自动识别布尔型列并转换为数值
- **可配置映射**：支持自定义布尔值映射关系
- **内存监控**：实时监控内存使用情况
- **多格式支持**：支持CSV和Parquet文件格
  
##### 使用方法：
```python 
    """
      输入：1.待处理的dataframe或csv文件
      输出：1.转换完的数据
            2.转换报告
    """
    from ts_dataflow.ts_data_process import BooleanFeatureConverterEnhanced

    # 初始化转换器
    converter = BooleanFeatureConverterEnhanced(
        threshold=0.9,        # 布尔列匹配阈值
        chunksize=1_000_000,  # 分块大小
        monitor=True          # 启用监控
    )

    # 处理现有DataFrame
    df_converted, report = converter.fit_transform_dataframe(df)

    # 或直接处理文件
    df_converted, report = converter.fit_transform_file("data.csv", file_type='csv')
```

#### 工具 2：时间序列空缺填充器 (Fill.py)
##### 功能说明
    提供多种插值方法填补时间序列数据中的空缺段。

##### 支持的插值方法：
    线性插值 (linear_interpolation)
    均值填充 (mean_fill)
    前向填充 (forward_fill)
    后向填充 (backward_fill)
    KNN插补 (knn_impute)
  
  ##### 主要功能：
    多方法比较：同时使用多种方法填充并比较结果

    智能上下文提取：根据空缺长度自动调整上下文数据量

    空缺长度限制：可设置最大处理空缺长度

    结果可视化：提供填充效果比较和分析

  ##### 使用方法：
```python 
    """
      输入：1.时间列名称
           2.待处理的数据文件（csv，parquet）
           3.检测报告（质量检测得出的json文件）
      输出：1.处理后的csv或者parquet文件
           2. 检测日志
    """
    from ts_dataflow.ts_data_process import TimeSeriesGapFiller

    # 假设的时间列名
    time_column = 'Time'

    # 创建填充器
    filler = TimeSeriesGapFiller(time_column=time_column)

    # 示例数据
    original_df = pd.read_csv("/home/xiatianhao/fill_result/data/100w_0.1_false.csv")

    # 使用所有方法进行填充
    results = filler.fill_gaps_all_methods(
        df=original_df,
        json_file_path="/home/xiatianhao/output_file/检测结果_20251020_135156.json",  # 改为文件路径
        methods=None,  # 使用所有可用方法
        max_gap_length=10000,
    )

    # 比较不同方法的结果
    comparison_df = filler.compare_methods(results, original_df,save_path="/home/xiatianhao/fill_result/fill_result/comparison_results.csv")
    print("方法比较结果:")
    print(comparison_df)

    # 保存所有结果
    filler.save_all_results(results, "/home/xiatianhao/fill_result/fill_data")

    # 也可以单独使用某个方法
    # linear_result = filler.fill_gaps_single_method(
    #     df=original_df,
    #     json_file_path="/home/xiatianhao/output_file/检测结果_20251020_103308.json",  # 改为文件路径
    #     method='linear_interpolation',
    #     max_gap_length=50,
    # )
    # filler.save_filled_data(linear_result, "/home/xiatianhao/linear_filled.csv")
```

## 4. 数据可视化模块 (ts_data_visualization)
    提供多种插值方法结果的对比可视化，帮助用户直观评估不同插值方法的效果。
### 4.1 主要功能：
- **多方法对比**：同时可视化多种插值方法与原始完整数据的对比
- **时间段聚焦**：针对每个空缺时间段进行详细的可视化分析
- **自动时间检测**：自动识别数据中的时间列
- **灵活配置**：支持自定义时间范围扩展和图像保存

### 4.2 支持的输入文件：
- **完整数据文件**：包含完整时间序列的CSV文件
- **插值数据文件**：不同插值方法处理后的CSV文件
- **JSON配置文件**：质量检测生成的空缺时间段信息

#### 4.3 使用方法：
```python
    """
    输入参数：完成填充的数据文件complete_file
              不同方法填充对比的结果文件imputed_files
              填充日志文件json_file
    输出参数：可视化图表(每个空缺时间段的插值方法对比图)
    """

    from ts_dataflow.ts_data_visualization import DataImputationVisualizer

    # 文件路径配置
    complete_file = "data/complete_data.csv"

    imputed_files = {
        'Mean Fill': "fill_data/filled_data_mean.csv",
        'Linear Fill': "fill_data/filled_data_linear.csv", 
        'KNN Impute': "fill_data/filled_data_knn.csv"
    }

    json_file = "检测结果.json"

    # 创建可视化器
    visualizer = DataImputationVisualizer(complete_file, imputed_files, json_file)

    # 运行可视化（扩展2分钟范围，不保存图像）
    figures = visualizer.run_visualization(
        extension_minutes=2,
        save_fig=False
    )

    # 获取数据信息
    info = visualizer.get_data_info()
    print(info)
```  

## 5. 异常检测模块 (ts_data_anomalydetect)
    提供多种异常检测方法，帮助用户识别数据中的异常值。
### 5.1 主要功能：
- **多种异常检测方法**：支持PCA, IForest, SUOD, INNE, KNN, ALAD, OCSVM, HBOS, ECOD等多种异常检测方法
- **自定义参数**：用户可根据数据特征自定义异常检测参数
- **可视化结果**：提供异常值可视化展示，帮助用户理解异常分布
- **批量处理**：支持对多个时间序列进行异常检测
- **模型评估**：提供异常检测模型的评估指标，帮助用户选择最优模型
- **结果导出**：支持将异常检测结果导出为CSV文件，方便后续分析

### 5.2 支持的数据格式：
- **CSV文件**：包含时间序列数据的CSV文件，第一列应为时间列，其他列为特征列
- **Parquet文件**：Apache Parquet格式的时间序列数据文件

### 5.3 主要参数：
- **time_column**：时间列名称，默认值为"Time"
- **feature_columns**：特征列名称列表，默认值为None（自动识别所有非时间列）
- **method**：异常检测方法，默认值为"IForest"（Isolation Forest）
- **params**：异常检测方法的自定义参数，默认值为None

### 5.3 使用方法：
```python
    """
    输入参数：时间序列数据文件（csv或parquet格式）
    输出参数：异常检测结果文件（csv格式）
    """

    from ts_dataflow.ts_data_anomalydetect import TimeSeriesAnomalyDetector
    from ts_dataflow.ts_data_anomalydetect import PCA, IForest, SUOD, INNE, KNN, ALAD, OCSVM, HBOS


    # 文件路径配置
    data_file = "data/complete_data.csv"

    # 创建异常检测器
    detector = TimeSeriesAnomalyDetector(
        clf_list=[PCA, IForest, SUOD, INNE, KNN, ALAD, OCSVM, HBOS],  # 异常检测方法列表，可自选模型数量及其组合
        weights=[1, 1, 1, 1, 1, 1, 1, 1],          # 每个异常检测方法的权重，默认值为1，确保数量和模型列表长度一致
        contamination=0.05,                      # 异常值比例，默认值为0.05
        output_folder="异常检测结果/测试数据"     # 异常检测结果输出文件夹，默认值为"异常检测结果/测试数据"
    )

    # 执行检测（输入文件路径）
    cleaned_data = detector.detect(
        file_path= data_file,  # 替换为实际文件路径
        is_parquet=False,  # 是否为Parquet文件，默认值为False（CSV文件）
        use_cols = []   # 要使用的特征列，默认值为None（自动识别所有非时间列）
    )
```
## 6. 模型评估模块 (ts_data_evaluate)
    提供全面的时序预测模型评估功能，支持传统误差指标、趋势分析、视觉对齐评分等高级评估指标。
### 6.1 主要功能：
- **传统误差指标**：MSE、RMSE、MAE、MAPE、SMAPE、R²
- **趋势分析指标**：趋势方向准确率(TDA)、趋势强度偏差率(TID)、趋势转折点检测率(TIPD)
- **综合评估指标**：趋势匹配度、幅值匹配度、视觉对齐评分(VAS)     

### 6.2 核心类与函数：
#### 6.2.1 评估计算器类 (EvaluationMetricsCalculator)

##### 功能说明
    支持多维时序数据的批量评估
    提供传统误差指标、趋势分析、视觉对齐评分等全面指标
    自动处理数据格式和异常值
    支持自定义权重和参数配置
##### 使用方法
针对单样本的真实值和预测值，评估计算器类的方法如下：
```python
    """
    输入数据：预测值数组 
            真实值数组 
    输出结果：包含所有评估指标的字典
    """
    from ts_dataflow.ts_evaluation import EvaluationMetricsCalculator
    import numpy as np

    from ts_dataflow.ts_evaluation.metrics import (
        calculate_mae, calculate_rmse, calculate_r2,
        calculate_vas, calculate_ssim, calculate_tid,
        calculate_tda, calculate_global_stat_score
    )
    from ts_dataflow.ts_evaluation import EvaluationMetricsCalculator

    # 加载数据
    y_true = np.load(r"C:path\to\your\true.npy")
    y_pred = np.load(r"C:path\to\your\preds.npy")

    # 计算评估指标
    """
    注意!!!!
    下面的指标计算函数，它们的输入参数为某个样本的真实值数组和预测值数组，只能是一维数组
    如果需要计算批量不同样本的评估指标，需要先将数据展平为二维数组，然后调用评估计算器类的方法
    """
    mae = calculate_mae(y_true, y_pred)                 # 平均绝对误差（越小越好）
    rmse = calculate_rmse(y_true, y_pred)               # 均方根误差（越小越好）
    r2 = calculate_r2(y_true, y_pred)                   # 决定系数 R²（越接近1越好）
    vas = calculate_vas(y_true, y_pred)                 # 视觉对齐评分（综合指标，0~1，越大越好）
    tda = calculate_tda(y_true, y_pred)                 # 趋势方向准确率（0~1，越大越好）
    tid = calculate_tid(y_true, y_pred)                 # 趋势强度偏差率（越小越好）
    ssim = calculate_ssim(y_true, y_pred)               # 一维结构相似性（0~1，越大越好）
    dtw_sim = calculate_dtw_similarity(y_true, y_pred)  # DTW 相似度（0~1，越大越好）
    peak_score = calculate_peak_score(y_true, y_pred)   # 峰值匹配得分（0~1，越大越好）
    global_stat = calculate_global_stat_score(y_true, y_pred)  # 全局统计结构相似度（0~1，越大越好
```

针对多样本的真实值和预测值，需要用循环计算，评估计算器类的方法如下：
```python
    """
    输入数据：预测值数组 (样本数, 预测长度, 目标数)
            真实值数组 (样本数, 预测长度, 目标数)
    输出结果：包含所有评估指标的字典
    """
    from ts_dataflow.ts_evaluation import EvaluationMetricsCalculator
    import numpy as np
    import pandas as pd

    from ts_dataflow.ts_evaluation.metrics import (
        calculate_mae, calculate_rmse, calculate_r2,
        calculate_vas, calculate_ssim, calculate_tid,
        calculate_tda, calculate_global_stat_score
    )
    from ts_dataflow.ts_evaluation import EvaluationMetricsCalculator

    # 加载数据
    y_true = np.load(r"C:path\to\your\true.npy")
    y_pred = np.load(r"C:path\to\your\preds.npy")

    # 计算评估指标
    n_samples, n_pred_length, n_features = y_true.shape
    detailed_results = []
    for sample_idx in range(n_samples):
        for feature_idx in range(n_features):
            true_1d = y_true[sample_idx, :, feature_idx]
            pred_1d = y_pred[sample_idx, :, feature_idx]
                
            result = {
                'sample_id': sample_idx,
                'feature_id': feature_idx,
                'mae': calculate_mae(true_1d, pred_1d),
                'rmse': calculate_rmse(true_1d, pred_1d),
                'r2': calculate_r2(true_1d, pred_1d),
                'vas': calculate_vas(true_1d, pred_1d),
                'tda': calculate_tda(true_1d, pred_1d),
                'tid': calculate_tid(true_1d, pred_1d),
                'ssim': calculate_ssim(true_1d, pred_1d),
                'dtw_sim': calculate_dtw_similarity(true_1d, pred_1d),
                'peak_score': calculate_peak_score(true_1d, pred_1d),
                'global_stat': calculate_global_stat_score(true_1d, pred_1d)
            }
            detailed_results.append(result)
    df = pd.DataFrame(detailed_results)
```

### 6.3 指标说明：
#### 6.3.1 传统误差指标
- **MSE**：均方误差，衡量预测值与真实值之间的平均平方差异。值越小表示模型预测越准确。
- **RMSE**：均方根误差，MSE的平方根，用于与原始数据单位一致。值越小表示模型预测越准确。
- **MAE**：平均绝对误差，衡量预测值与真实值之间的平均绝对差异。值越小表示模型预测越准确。
- **MAPE**：平均绝对百分比误差，将MAE归一化到百分比 scale，用于比较不同时间序列的预测误差。值越小表示模型预测越准确。
- **SMAPE**：对称平均绝对百分比误差，MAPE的对称版本，用于处理对称分布数据。值越小表示模型预测越准确。
- **R²**：决定系数，用于评估模型对数据变化的解释能力。值越接近1表示模型解释数据变化的能力越强。
#### 6.3.2 趋势分析指标
- **TDA**：趋势方向准确率，衡量模型预测趋势方向与真实趋势方向的一致程度。值越接近1表示模型趋势预测越准确。
- **TID**：趋势强度偏差率，衡量模型预测趋势强度与真实趋势强度的差异程度。值越小表示模型趋势预测越准确。
- **TIPD**：趋势转折点检测率，衡量模型在趋势转折点处的检测能力。值越接近1表示模型趋势转折点检测越准确。
#### 6.3.3 视觉对齐指标
- **VAS**：视觉对齐评分，综合评估模型预测与真实值的视觉对齐程度。值越接近1表示模型视觉对齐越准确。
- **SSIM**：结构相似性索引，衡量预测值与真实值之间的结构相似度。值越接近1表示模型结构相似度越高。
- **DTW相似度**：动态时间规整相似度，衡量预测值与真实值之间的时间对齐程度。值越接近1表示模型时间对齐越准确。
- **峰值匹配得分**：衡量模型预测峰值与真实峰值的匹配程度。值越接近1表示模型峰值匹配越准确。
- **全局统计结构相似度**：综合评估模型预测与真实值的全局统计结构相似度。值越接近1表示模型全局统计结构相似度越高。


## 7. 全局质量检测模块 (ts_data_quality_analyzer)
    提供全面的数据质量分析功能，帮助用户快速评估和诊断数据质量问题。
### 7.1 主要功能：
- **灵活检测模式**：支持按需检测特定列、特定指标，或全部检测
- **多种质量指标**：支持空值检测、重复值检测、零值检测、一值检测、唯一值检测、负值检测、恒定值检测等
- **智能优化**：根据数据大小自动选择最优读取和分析策略
- **并行处理**：支持多线程并行分析，大幅提升处理效率
- **详细报告**：生成详细的数据质量报告，支持多种输出格式
- **问题识别**：自动识别有质量问题的数据列

### 7.2 支持的数据格式：
- **CSV文件**：包含数据的CSV文件，支持大文件分块读取，第一列应为时间列，其他列为特征列
- **Parquet文件**：Apache Parquet格式的数据文件，使用pyarrow引擎高效读取

### 7.3 主要参数：
- **file_path**：数据文件路径（必填）
- **timestamp_col**：时间戳列名称，默认值为None（自动识别第一列为时间戳）
- **columns**：要分析的列，支持"all"、单个列名或列名列表
- **detection_type**：检测类型，支持多种预设检测模式
```text
    1. ALL  检测所有指标：基础统计（空值、均值、标准差等）、重复值检测、零值检测、一值检测、唯一值检测、负值检测、恒定值检测
    2. BASIC 仅检测基础统计信息：空值数量及比例、数值列的统计量（均值、标准差、最小值、最大值等）
    3. DUPLICATE 重复值检测：最频繁值及其频次、唯一值数量、重复率
    4. ZERO 零值检测：零值数量及比例、NaN值数量及比例、零值与NaN值的综合比例
    5. ONE 一值检测：值为1的数量及比例（仅数值列）
    6. UNIQUE 唯一值检测：唯一值数量及比例、同质化警告（唯一值比例低于10%）
    7. NEGATIVE 负值检测：负值数量及比例、是否存在负值
    8. CONSTANT 恒定值检测：连续相同值的区段识别、区段长度、位置和值
    9. WITHOUT_CONSTANT  除恒定值外的所有指标（恒定值检测较耗时，可选择跳过）
```
- **top_k**：重复值检测中显示Top-K个最频繁值，默认值为10
- **max_workers**：并行工作线程数，默认值为None（自动设置）

### 7.4 使用方法：
```python
    """
    输入参数：时间序列数据文件（csv或parquet格式）
    输出参数：全局质量检测报告文件（json格式）
    """
# -*- coding: gbk -*-
from ts_dataflow.ts_data_quality_analyzer import GlobalEvaluationAnalyzer, DetectionType

def main_test():
    file_path = "/var/lzzzz/2026年解析的项目/中国石油物资补充的/解析好的数据/B炉控制组1/B炉控制组1-1/B炉控制组1-1/B炉控制组1-1.parquet"

    # 创建分析器
    analyzer = GlobalEvaluationAnalyzer(file_path)
    print("\n" + "=" * 60)
    print("示例1: 检测所有列的除恒定值外的所有指标")
    print("=" * 60)
    # 检测所有列的所有指标（除恒定值外）
    results = analyzer.analyze(
      columns="all",  # 所有列
      # columns=["pressure", "flow_rate"],  #（可以改成需要检测的列）
      detection_type=DetectionType.WITHOUT_CONSTANT,  # 除恒定值外所有指标
      # detection_type=DetectionType.UNIQUE,   # 只检测所有列的唯一值比例
      # detection_type=DetectionType.ZERO,     # 只检测所有列的零值
      top_k=10
    )
    print(f"所有列除恒定值外检测结果: 共分析{len(results)}列")
    
    # 生成报告
    report = analyzer.generate_summary_report()
    print("\n" + report)

    # 获取问题列
    problems = analyzer.get_problematic_columns(threshold=0.7)
    print("\n问题列汇总:")
    for problem_type, cols in problems.items():
        if cols:
            print(f"{problem_type}: {cols}")

    # 保存结果（默认和检测文件一个路径：B炉控制组1-1_quality_analysis.json）
    analyzer.save_to_json()
    # 指定完整的文件路径
    # analyzer.save_to_json(output_path="/home/user/analysis_result.json")
      
if __name__ == "__main__":
    # 测试函数
    main_test()
```

### 7.5 结果分析：
输出结果详细说明
整体数据结构
```json
{
    "analysis_info": {
        "source_file": "data/example.parquet",
        "timestamp_col": "timestamp",
        "feature_columns": ["temperature", "pressure", "flow_rate"],
        "analysis_date": "2024-01-22 14:30:45",
        "total_rows": 10000,
        "analysis_mode": "flexible"
    },
    "results": {
        "temperature": {
            // 每列的具体分析结果...
        },
        "pressure": {
            // 每列的具体分析结果...
        }
    }
}
```
1. 基础统计信息 (basic_stats)
示例输出
```json
"basic_stats": {
    "null_count": 150,
    "null_percentage": 0.015,
    "mean": 25.63,
    "std": 3.24,
    "min": 18.52,
    "max": 35.18,
    "median": 25.01,
    "q1": 23.15,
    "q3": 28.42
}
```

字段说明
| 字段名 | 类型 | 说明 | 阈值建议 |
|--------|------|------|----------|
| `null_count` | `int` | 空值数量 | 关注绝对值大小 |
| `null_percentage` | `float` | 空值比例 (0-1) | < 0.05：良好；0.05-0.2：警告；> 0.2：严重 |
| `mean` | `float` | 平均值（仅数值列） | - |
| `std` | `float` | 标准差（仅数值列） | 反映数据离散程度 |
| `min` | `float` | 最小值（仅数值列） | 检查是否合理范围 |
| `max` | `float` | 最大值（仅数值列） | 检查是否合理范围 |
| `median` | `float` | 中位数（仅数值列） | 与平均值比较，判断偏斜 |
| `q1` | `float` | 第一四分位数（仅数值列） | - |
| `q3` | `float` | 第三四分位数（仅数值列） | - |

2. 值频次分析 (value_frequency)
```json
"value_frequency": {
    "top_k_values": [
        {
            "value": 0.0,
            "count": 1250,
            "percentage": 0.125
        },
        {
            "value": 25.0,
            "count": 980,
            "percentage": 0.098
        },
        {
            "value": "NaN",
            "count": 150,
            "percentage": 0.015
        }
    ],
    "total_unique_values": 45,
    "constant_segments": [
        {
            "start_index": 500,
            "end_index": 850,
            "length": 351,
            "value": 0.0
        },
        {
            "start_index": 1200,
            "end_index": 1350,
            "length": 151,
            "value": 25.0
        }
    ]
}
```
字段说明
top_k_values
| 字段名 | 类型 | 说明 |
|--------|------|------|
| `value` | `any` | 具体的值，NaN会显示为"NaN"字符串 |
| `count` | `int` | 该值出现的次数 |
| `percentage` | `float` | 该值占比 (0-1) |

恒定值区段检测 (constant_segments)
| 字段名 | 类型 | 说明 |
|--------|------|------|
| `start_index` | `int` | 区段开始的行索引（从0开始） |
| `end_index` | `int` | 区段结束的行索引 |
| `length` | `int` | 连续相同值的长度 |
| `value` | `any` | 在该区段保持的值 |

**检测逻辑**：连续相同值长度 ≥ 3600（默认）的行会被识别为恒定值区段

3. 重复值分析 (duplicate_analysis)
```json
"duplicate_analysis": {
    "duplicate_summary": {
        "most_frequent_value": 0.0,
        "most_frequent_count": 1250,
        "unique_values_count": 45,
        "duplication_rate": 0.955
    }
}
```
字段说明
| 字段名 | 类型 | 说明 | 计算公式 |
|--------|------|------|----------|
| `most_frequent_value` | `any` | 出现最频繁的值 | - |
| `most_frequent_count` | `int` | 最频繁值的出现次数 | - |
| `unique_values_count` | `int` | 唯一值的数量 | - |
| `duplication_rate` | `float` | 重复率 (0-1) | `1 - (唯一值数量 / 非空值总数)` |


4. 零值分析 (zero_value_analysis)
```json
"zero_value_analysis": {
    "zero_count": 1250,
    "zero_percentage": 0.125,
    "nan_count": 150,
    "nan_percentage": 0.015,
    "zero_nan_count": 1400,
    "zero_nan_percentage": 0.14
}
```
字段说明
| 字段名 | 类型 | 说明 | 阈值建议 |
|--------|------|------|----------|
| `zero_count` | `int` | 值为0的数量（仅数值列） | - |
| `zero_percentage` | `float` | 零值比例 (0-1) | > 0.3：可能存在问题 |
| `nan_count` | `int` | NaN值数量（所有列） | - |
| `nan_percentage` | `float` | NaN值比例 (0-1) | > 0.05：需要关注 |
| `zero_nan_count` | `int` | 零值+NaN值的总数 | - |
| `zero_nan_percentage` | `float` | 零值+NaN值的总比例 | 反映"无效值"占比 |


5. 一值分析 (one_value_analysis)
```json
"one_value_analysis": {
    "one_count": 320,
    "one_percentage": 0.032
}
```
字段说明
| 字段名 | 类型 | 说明 | 典型场景 |
|--------|------|------|----------|
| `one_count` | `int` | 值为1的数量（仅数值列） | - |
| `one_percentage` | `float` | 一值比例 (0-1) | 二分类指标中常见 |

6. 唯一值分析 (unique_value_analysis)
```json
"unique_value_analysis": {
    "unique_count": 45,
    "unique_percentage": 0.045,
    "homogenization_warning": true
}
```
字段说明
| 字段名 | 类型 | 说明 | 阈值 |
|--------|------|------|------|
| `unique_count` | `int` | 唯一值的数量 | - |
| `unique_percentage` | `float` | 唯一值比例 (0-1) | - |
| `homogenization_warning` | `bool` | 同质化警告标志 | 当 `unique_percentage < 0.1` 时为 `true` |


7. 负值分析 (negative_value_analysis)
```json
"negative_value_analysis": {
    "negative_count": 85,
    "negative_percentage": 0.0085,
    "has_negative": true
}
```
| 字段名 | 类型 | 说明 | 典型场景 |
|--------|------|------|----------|
| `negative_count` | `int` | 负值数量（仅数值列） | - |
| `negative_percentage` | `float` | 负值比例 (0-1) | - |
| `has_negative` | `bool` | 是否存在负值 | 温度、压力等物理量不应有负值 |


8. 恒定值检测结果 (constant_segments)
```json
"constant_segments": [
    {
        "start_index": 500,
        "end_index": 850,
        "length": 351,
        "value": 0.0
    },
    {
        "start_index": 1200,
        "end_index": 1350,
        "length": 151,
        "value": 25.0
    },
    {
        "start_index": 2000,
        "end_index": 2350,
        "length": 351,
        "value": "NaN"
    }
]
```
| 场景 | 可能原因 | 建议 |
|------|----------|------|
| 零值恒定区段 | 传感器故障、设备停机 | 检查设备状态 |
| 正常值恒定区段 | 稳态运行、控制设定 | 正常现象 |
| NaN值恒定区段 | 数据采集中断 | 检查数据采集系统 |

9. 问题列汇总 (get_problematic_columns)
```json
{
    'high_duplication': ['sensor_id', 'status_code'],
    'high_null_rate': ['pressure_sensor'],
    'low_uniqueness': ['constant_value'],
    'has_negative': ['temperature'],  # 温度不应为负
    'high_zero_rate': ['flow_rate'],
    'has_constant_segments': ['control_signal']
}
```

问题类型说明
| 问题类型 | 默认阈值 | 说明 |
|----------|----------|------|
| `high_duplication` | > 0.8 | 重复率过高 |
| `high_null_rate` | > 0.8 | 空值比例过高 |
| `low_uniqueness` | < 0.2 | 唯一值比例过低 |
| `has_negative` | `any` | 存在负值 |
| `high_zero_rate` | > 0.8 | 零值比例过高 |
| `has_constant_segments` | `any` | 存在恒定值区段 |

📞 技术支持
如遇问题请检查：

    依赖包是否完整安装

    输入数据格式是否符合要求

    文件路径和权限是否正确