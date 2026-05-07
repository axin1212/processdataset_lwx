#  数据工作流-数据处理工具包说明文档

##  项目概述
   这是一个用于处理时间序列数据的Python工具集，提供布尔特征自动转换和时间序列空缺填充功能。
   
## 工具 1： 布尔特征自动转换器（auto_bool_encoder.py）

  ### 功能说明
   用于自动识别和转换数据集中的布尔/状态型特征，支持超大数据集的分块处理。

  ### 主要特征
    分块处理：支持大数据集的流式处理，避免内存溢出

    智能识别：自动识别布尔型列并转换为数值

    可配置映射：支持自定义布尔值映射关系

    内存监控：实时监控内存使用情况

    多格式支持：支持CSV和Parquet文件格
  
  ###
  使用方法：
  from auto_bool_encoder import BooleanFeatureConverterEnhanced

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

## 工具 2：时间序列空缺填充器 (Fill.py)
  ### 功能说明
    提供多种插值方法填补时间序列数据中的空缺段。

  ### 支持的插值方法：
    线性插值 (linear_interpolation)

    均值填充 (mean_fill)

    前向填充 (forward_fill)

    后向填充 (backward_fill)

    KNN插补 (knn_impute)
  
  ### 主要功能：
    多方法比较：同时使用多种方法填充并比较结果

    智能上下文提取：根据空缺长度自动调整上下文数据量

    空缺长度限制：可设置最大处理空缺长度

    结果可视化：提供填充效果比较和分析

  ### 使用方法：
    from Fill import TimeSeriesGapFiller

    # 初始化填充器
    filler = TimeSeriesGapFiller(time_column='Time')

    # 使用所有方法进行填充
    results = filler.fill_gaps_all_methods(
        df=original_df,
        json_file_path="检测结果.json",
        max_gap_length=10000
    )

    # 比较不同方法
    comparison_df = filler.compare_methods(results, original_df)

    # 保存结果
    filler.save_all_results(results, "output_directory")