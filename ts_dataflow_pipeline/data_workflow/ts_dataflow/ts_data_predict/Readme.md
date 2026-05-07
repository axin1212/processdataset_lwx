# 工业时间序列可预测性分析工具

## 简介

本项目用于从工业过程数据（Parquet格式）中提取多个时间窗口，对关键过程变量进行可预测性分析、质量评估和可视化。它能够自动检测数据完整性，处理高相关变量导致的信息泄露，并生成分析报告。

## 功能特性

- **多窗口提取**：支持随机选择或指定多个时间窗口（默认14天/窗口）
- **数据质量评估**：计算平稳性（ADF检验）、可预测性分数、周期性强度等指标
- **信息泄露检测**：自动识别与目标变量线性耦合的控制变量，并移除后重新分析
- **结果可视化**：生成带标记的时间序列图，展示各窗口的可用性得分
- **汇总输出**：每个批次生成包含所有窗口指标和平均值的CSV文件

## 依赖环境

- Python 3.8+
- 依赖库：
  - pandas
  - numpy
  - pyarrow
  - matplotlib
  - scipy（可能被 `batch_eval` 依赖）
  - statsmodels（用于ADF检验）
  - 自定义模块：`predictability_chronos_mean_seg`、`result_visual`、`batch_eval`

安装依赖：
```bash
pip install pandas numpy pyarrow matplotlib scipy statsmodels
```

## 文件结构

```
.
├── extract_and_analyze.py          # 主程序脚本
├── predictability_chronos_mean_seg.py  # 可预测性分析模块
├── result_visual.py                 # 可视化模块
├── batch_eval.py                     # 批次评估模块
├── SimHei.ttf                        # 中文字体文件（需放置于指定路径）
└── all_mv_1115.json                  # 批次信息配置文件
```

## 配置说明

### 1. 批次信息 JSON 文件

JSON 文件结构示例：
```json
{
  "batch_001": {
    "key_value": ["目标变量名"],
    "batch_content": ["控制变量1", "控制变量2",...],
    "complete_content": ["变量1", "变量2", ...]   // 实际要提取的所有列
  }
}
```

### 2. 修改脚本中的路径和参数

在 `main.py` 中调整以下配置：

- `parquet_folder`：原始数据存放的根目录
- `json_path`：批次信息JSON文件路径
- `SimHei.ttf` 字体路径（已在代码中指定，可根据实际位置修改）

### 3. 时间窗口模式

- **随机选择模式**：设置 `use_random_windows = True`，并指定 `timeframe_days`（窗口长度，天）和 `num_windows`（窗口数量）。
- **指定窗口模式**：设置 `use_random_windows = False`，并在 `specified_windows` 列表中填写起止时间（字符串格式）。

指定窗口示例：
```python
specified_windows = [
    ('2024-12-12 17:46:31', '2024-12-19 17:46:31'),
    ('2025-05-01 23:27:49', '2025-05-08 23:27:49')
]
```

## 使用方法

### 基本运行

在终端中执行：
```bash
python main.py
```

### 工作流程

1. 读取JSON配置文件，获取每个批次需要分析的变量列表。
2. 对每个批次：
   - 提取多个时间窗口的数据（根据设置随机或指定）。
   - 对每个窗口计算质量指标（平稳性、可预测性、周期性等）。
   - 运行可预测性分析，检测信息泄露（线性耦合）。
   - 若发现线性耦合，自动移除相关变量并重试，直到无泄露或无法继续。
   - 保存窗口摘要到 `segment_summary.csv` 和带平均值的 `segment_summary_with_avg.csv`。
   - 生成时间序列可视化图 `time_series_with_marked_periods.png`。

### 输出目录

每个批次的结果保存在 `/home/xiatianhao/test/{batch_name}/` 下，包含：
- `1/`、`2/`、... 各窗口的详细分析结果（由 `PredictabilityAnalyzer` 生成）
- `segment_summary.csv`：各窗口指标汇总
- `segment_summary_with_avg.csv`：同上，最后一行包含各指标平均值
- `time_series_with_marked_periods.png`：可视化图表

## 主要函数说明

- `extract_multiple_timeframes()`：核心提取函数，根据参数选择随机或指定窗口。
- `calculate_quality_metrics()`：计算数据质量指标（ADF检验、可预测性分数等）。
- `detect_periodicity()`：检测时间序列的周期性。
- `analyze_with_usability()`：分析可用性得分。
- `PredictabilityAnalyzer_v1`：可预测性分析主类，包含诊断信息泄露的功能。
- `process_data_with_time_ranges()`：生成带标记的时间序列可视化图。

## 注意事项

1. **数据完整性**：程序会优先选择所有列非空的连续时间段，若无法满足则退而选择高完整性数据（95%以上非空）。
2. **内存管理**：程序采用逐段处理并释放内存的方式，避免大数据集占用过多内存。
3. **字体设置**：如需正常显示中文，请确保 `SimHei.ttf` 路径正确，或修改为系统存在的字体。
4. **时间列名**：代码中默认时间列名为 `'时间'`，请根据实际数据修改（在 `target_columns` 和 `time_column` 参数中体现）。
5. **并行处理**：目前为串行处理，若批次较多可考虑并行化改进。

## 常见问题

**Q: 找不到指定的时间窗口数据？**  
A: 请检查指定的起止时间是否在数据范围内，或尝试使用随机窗口模式。

**Q: 出现“信息泄露”提示后程序卡住？**  
A: 这是正常重试机制，程序会移除高相关变量后重新分析，直到无泄露或无法继续。

**Q: 图表中文显示为方框？**  
A: 确保字体文件路径正确，且matplotlib缓存已更新。可尝试重启Python环境或重新设置字体。

## 许可证

[根据实际情况填写]

---

如有问题或改进建议，请联系开发人员。
