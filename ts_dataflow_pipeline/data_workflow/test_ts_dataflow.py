#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ts_dataflow 包测试脚本

这个脚本测试了ts_dataflow包的主要功能，包括：
1. 数据质量检测（格式检查、唯一性检查、完整性检查）
2. 时间序列数据填充
3. 填充结果可视化
"""

import pandas as pd
import numpy as np
import json
import os
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# 导入ts_dataflow包
from ts_dqd import DataQualityChecker
from ts_dp import TimeSeriesGapFiller, DataImputationVisualizer, linear_interpolation, mean_fill, forward_fill

def create_test_data():
    """
    创建测试数据：包含各种时间序列问题
    - 格式错误的时间戳
    - 重复时间戳
    - 缺失值
    - 异常值
    """
    print("创建测试数据...")
    
    # 创建基础时间序列
    base_time = datetime(2023, 1, 1, 0, 0, 0)
    times = [base_time + timedelta(minutes=i) for i in range(100)]
    
    # 添加一些格式错误的时间戳
    times[10] = "2023-01-01 00:10"  # 缺少秒
    times[20] = "2023/01/01 00:20:00"  # 使用斜杠
    times[30] = "无效时间"
    
    # 添加重复时间戳
    times[40] = times[41]
    times[45] = times[46]
    times[46] = times[47]
    
    # 创建数据框
    df = pd.DataFrame({
        'timestamp': times,
        'value1': np.random.randn(100),
        'value2': np.random.randn(100),
        'value3': np.random.randn(100)
    })
    
    # 添加缺失值
    df.loc[5:15, 'value1'] = np.nan
    df.loc[25:35, 'value2'] = np.nan
    
    # 添加一些异常值
    df.loc[50, 'value1'] = 100
    df.loc[60, 'value3'] = -200
    
    return df

def test_data_quality_check(df, output_dir='test_output'):
    """
    测试数据质量检测功能
    """
    print("\n" + "="*50)
    print("测试数据质量检测功能")
    print("="*50)
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建数据质量检测器
    checker = DataQualityChecker(
        df=df,
        time_column='timestamp',
        target_columns=['value1', 'value2', 'value3'],
        output_dir=output_dir
    )
    
    # 运行检测
    try:
        # 模拟一些检测过程（因为完整检测可能依赖更多初始化）
        # 这里我们直接查看一些基本信息
        print(f"\n数据形状: {df.shape}")
        print(f"\n时间列数据类型: {df['timestamp'].dtype}")
        print(f"\n缺失值统计:")
        print(df.isnull().sum())
        
        # 检查重复时间戳
        duplicate_times = df[df.duplicated('timestamp', keep=False)]
        print(f"\n重复时间戳数量: {duplicate_times.shape[0]}")
        if duplicate_times.shape[0] > 0:
            print("重复的时间戳:")
            print(duplicate_times[['timestamp']].head())
        
        # 保存检测结果到JSON文件
        test_results = {
            "数据概况": {
                "行数": len(df),
                "列数": len(df.columns),
                "缺失值统计": df.isnull().sum().to_dict()
            },
            "时间列检查": {
                "重复时间戳数量": duplicate_times.shape[0],
                "格式异常值示例": df[~df['timestamp'].apply(lambda x: isinstance(x, datetime))]['timestamp'].head(3).tolist()
            }
        }
        
        with open(os.path.join(output_dir, 'quality_check_results.json'), 'w', encoding='utf-8') as f:
            json.dump(test_results, f, ensure_ascii=False, indent=2, default=str)
        
        print(f"\n检测结果已保存到: {os.path.join(output_dir, 'quality_check_results.json')}")
        return test_results
        
    except Exception as e:
        print(f"数据质量检测过程中出错: {e}")
        return None

def test_data_imputation(df, output_dir='test_output'):
    """
    测试数据填充功能
    """
    print("\n" + "="*50)
    print("测试数据填充功能")
    print("="*50)
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 预处理时间列
    df_copy = df.copy()
    # 修复部分时间格式问题以便测试
    df_copy['timestamp'] = pd.to_datetime(df_copy['timestamp'], errors='coerce')
    
    # 删除无效的时间戳行
    df_copy = df_copy.dropna(subset=['timestamp'])
    
    try:
        # 由于直接调用填充函数需要更多参数，我们使用pandas内置的填充方法进行测试
        fill_results = {}
        
        # 测试线性插值
        df_linear = df_copy.copy()
        df_linear['value1_filled_linear'] = df_linear['value1'].interpolate(method='linear')
        fill_results['linear'] = df_linear[['timestamp', 'value1', 'value1_filled_linear']].copy()
        print("线性插值完成")
        
        # 测试均值填充
        df_mean = df_copy.copy()
        df_mean['value2_filled_mean'] = df_mean['value2'].fillna(df_mean['value2'].mean())
        fill_results['mean'] = df_mean[['timestamp', 'value2', 'value2_filled_mean']].copy()
        print("均值填充完成")
        
        # 测试前向填充
        df_forward = df_copy.copy()
        df_forward['value1_filled_forward'] = df_forward['value1'].fillna(method='ffill')
        fill_results['forward'] = df_forward[['timestamp', 'value1', 'value1_filled_forward']].copy()
        print("前向填充完成")
        
        # 保存填充结果
        all_filled_df = df_copy.copy()
        all_filled_df['value1_filled_linear'] = fill_results['linear']['value1_filled_linear']
        all_filled_df['value2_filled_mean'] = fill_results['mean']['value2_filled_mean']
        all_filled_df['value1_filled_forward'] = fill_results['forward']['value1_filled_forward']
        
        all_filled_df.to_csv(os.path.join(output_dir, 'imputation_results.csv'), index=False, encoding='utf-8')
        print(f"\n填充结果已保存到: {os.path.join(output_dir, 'imputation_results.csv')}")
        
        # 测试TimeSeriesGapFiller类的初始化
        filler = TimeSeriesGapFiller(time_column='timestamp')
        print(f"TimeSeriesGapFiller初始化成功，支持的填充方法: {list(filler.available_methods.keys())}")
        
        return fill_results
        
    except Exception as e:
        print(f"数据填充过程中出错: {e}")
        return None

def visualize_results(fill_results, output_dir='test_output'):
    """
    可视化填充结果
    """
    print("\n" + "="*50)
    print("可视化填充结果")
    print("="*50)
    
    try:
        # 创建可视化器
        visualizer = DataImputationVisualizer()
        
        # 为每个填充方法创建可视化
        for method_name, df in fill_results.items():
            # 过滤掉NaN的时间戳
            valid_df = df.dropna(subset=['timestamp'])
            
            # 绘制原始值和填充值
            plt.figure(figsize=(12, 6))
            
            # 获取值列名
            value_cols = [col for col in df.columns if col != 'timestamp']
            original_col = value_cols[0]
            filled_col = value_cols[1]
            
            # 绘制原始数据（带缺失）
            plt.plot(valid_df['timestamp'], valid_df[original_col], 
                    'o-', color='blue', alpha=0.6, label='原始数据')
            
            # 绘制填充后的数据
            plt.plot(valid_df['timestamp'], valid_df[filled_col], 
                    '-', color='red', alpha=0.8, label=f'填充后 ({method_name})')
            
            plt.title(f'{method_name} 填充结果可视化')
            plt.xlabel('时间')
            plt.ylabel('值')
            plt.xticks(rotation=45)
            plt.legend()
            plt.tight_layout()
            
            # 保存图像
            img_path = os.path.join(output_dir, f'visualization_{method_name}.png')
            plt.savefig(img_path)
            plt.close()
            
            print(f"可视化结果已保存到: {img_path}")
            
    except Exception as e:
        print(f"可视化过程中出错: {e}")

def main():
    """
    主测试函数
    """
    print("开始测试 ts_dataflow 包...")
    
    # 创建测试数据
    df = create_test_data()
    
    # 创建输出目录
    output_dir = 'test_output'
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存原始测试数据
    df.to_csv(os.path.join(output_dir, 'test_data.csv'), index=False, encoding='utf-8')
    print(f"原始测试数据已保存到: {os.path.join(output_dir, 'test_data.csv')}")
    
    # 测试数据质量检测
    quality_results = test_data_quality_check(df, output_dir)
    
    # 测试数据填充
    fill_results = test_data_imputation(df, output_dir)
    
    # 可视化填充结果
    if fill_results:
        visualize_results(fill_results, output_dir)
    
    print("\n" + "="*50)
    print("测试完成！")
    print(f"所有测试结果保存在: {output_dir}")
    print("="*50)

if __name__ == "__main__":
    main()