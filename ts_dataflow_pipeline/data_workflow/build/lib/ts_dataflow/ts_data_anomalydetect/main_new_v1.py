# -*- coding: utf-8 -*-
"""
时间序列数据异常检测与清洗工具类
功能：对带时间索引的多变量数据进行自动化异常检测与清洗
"""
import os
import numpy as np
import time
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.preprocessing import MinMaxScaler

# 异常检测相关模型
from .models import PCA, IForest, SUOD, INNE, KNN, ALAD, OCSVM, ECOD, HBOS


class TimeSeriesAnomalyDetector:
    """时间序列异常检测与清洗类"""

    def __init__(self,
                 clf_list=None,
                 weights=None,
                 contamination=0.05,
                 neighbors=5,
                 alpha_threshold=0.7,
                 discrete_distinct_ratio=0.0001,
                 discrete_max_distinct=50,
                 output_folder="异常检测结果"):
        """
        初始化异常检测器
        Args:
            clf_list: 异常检测模型列表，默认[IForest, PCA, ECOD]
            weights: 模型融合权重，默认等权重
            contamination: 预期异常比例，默认0.05
            neighbors: 局部密度计算的邻居数量，默认5
            alpha_threshold: 阈值融合权重，默认0.7
            discrete_distinct_ratio: 离散变量判断比例阈值
            discrete_max_distinct: 离散变量最大不同值数量
            output_folder: 结果输出文件夹
        """
        # 模型与检测参数
        self.clf_list = clf_list or [IForest, PCA, ECOD]
        self.weights = weights or [1, 1, 1]
        self.contamination = contamination
        self.neighbors = neighbors
        self.alpha_threshold = alpha_threshold

        # 离散变量判断参数
        self.discrete_distinct_ratio = discrete_distinct_ratio
        self.discrete_max_distinct = discrete_max_distinct

        # 输出配置
        self.output_folder = output_folder
        self.output_cleaned = "清洗后的数据.csv"
        self.output_result = "变量异常检测结果.csv"

        # 内部数据存储
        self.df_raw = None
        self.df_processed = None
        self.df_clean = None
        self.exception_dict = {}
        self.results = []

        # 初始化配置
        self._init_config()

    def _init_config(self):
        """初始化显示配置"""
        # Pandas显示设置
        pd.set_option('display.max_columns', None)
        pd.set_option('display.max_colwidth', None)
        pd.set_option('display.float_format', '{:.4f}'.format)

        # Matplotlib中文配置
        plt.rcParams['font.family'] = 'SimHei'
        plt.rcParams['axes.unicode_minus'] = False

    # def _timer(func):
    #     """装饰器：计算函数运行时间"""
    #     def wrapper(self, *args, **kwargs):
    #         start = time.time()
    #         result = func(self, *args, **kwargs)
    #         print(f"{func.__name__} 耗时: {time.time() - start:.2f}秒")
    #         return result
    #     return wrapper

    def _print_step(self, step_name):
        """打印步骤信息"""
        print(f"\n======= {step_name} =======")

    def _create_output_folder(self):
        """创建输出文件夹"""
        folder_path = os.path.join(os.getcwd(), self.output_folder)
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
            print(f"已创建结果文件夹: {folder_path}")
        else:
            print(f"结果文件夹已存在: {folder_path}")
        return folder_path

    def _preprocess_data(self):
        """数据预处理"""
        # 计算整体缺失值比例
        total_values = self.df_raw.shape[0] * self.df_raw.shape[1]
        total_missing = self.df_raw.isnull().sum().sum()
        missing_ratio = (total_missing / total_values) * 100

        # 设置时间索引
        try:
            time_col = self.df_raw.columns[0]
            self.df_raw.set_index(time_col, inplace=True)
            self.df_raw.index.name = 'Time'
            self.df_raw.index = pd.to_datetime(self.df_raw.index, 
                                               errors='coerce')

            # 删除无效时间行
            nat_count = self.df_raw.index.isna().sum()
            if nat_count > 0:
                self.df_raw = self.df_raw[self.df_raw.index.notna()]
                print(f"删除无效时间行: {nat_count} 行，剩余 {self.df_raw.shape[0]} 行")
        except Exception as e:
            print(f"时间索引设置失败: {str(e)}")
            raise

        # 剔除全空列
        original_cols = self.df_raw.shape[1]
        self.df_raw.dropna(axis=1, how='all', inplace=True)
        dropped_cols = original_cols - self.df_raw.shape[1]
        print(f"剔除全空列: {dropped_cols} 列，剩余有效列: {self.df_raw.shape[1]} 列")

        # 缺失值填充
        missing_before = self.df_raw.isnull().sum().sum()
        #前向缺失和后向缺失
        self.df_processed = self.df_raw.fillna(method='ffill').fillna(method='bfill')
        missing_after = self.df_processed.isnull().sum().sum()
        filled_cnt = missing_before - missing_after

        print(f"缺失值填充: 填充前{missing_before}个，填充后{missing_after}个，成功填充{filled_cnt}个")
        return missing_ratio

    def _remove_duplicates(self):
        """去除重复行"""
        duplicate_count = self.df_processed.duplicated().sum()
        if duplicate_count > 0:
            self.df_processed = self.df_processed.drop_duplicates()
            print(f"去重处理: 移除 {duplicate_count} 条重复行，剩余 {self.df_processed.shape[0]} 条数据")
        else:
            print("去重处理: 未发现重复行")

    def _is_discrete(self, series):
        """判断是否为离散变量"""
        if isinstance(series, np.ndarray):
            series = pd.Series(series)

        non_nan_series = series.dropna()
        n_samples = len(non_nan_series)
        if n_samples == 0:
            return False

        distinct_values = non_nan_series.nunique()
        return distinct_values <= self.discrete_max_distinct

    def _handle_outliers(self):
        """处理异常值（暂时没用，先检测异常值）"""
        self.df_clean = self.df_processed.copy()
        all_exception_indices = []

        for col, labels in self.exception_dict.items():
            exception_index = self.df_clean.index[labels == 1]
            if len(exception_index) > 0:
                all_exception_indices.extend(exception_index)
                print(f"{col} 列检测到 {len(exception_index)} 个异常点")

        unique_exception_indices = list(set(all_exception_indices))
        self.df_clean = self.df_clean.drop(index=unique_exception_indices)
        print(f"异常值处理完成: 删除 {len(unique_exception_indices)} 行，剩余 {self.df_clean.shape[0]} 行")

    def _visualize_anomaly(self, series, labels, index, title, folder_path):
        """可视化异常检测结果"""
        fig, ax = plt.subplots(figsize=(14, 6))
        fig.suptitle(title, fontsize=14)

        y_min, y_max = np.min(series), np.max(series)
        buffer = (y_max - y_min) * 0.05
        y_lim = (y_min - buffer, y_max + buffer)

        ax.plot(index, series, 'b-', linewidth=0.8, label='原始数据')
        ax.scatter(
            index[labels == 1],
            series[labels == 1],
            color='red', s=30, label='异常点', alpha=0.7
        )
        ax.set_xlabel("时间")
        ax.set_ylabel("数值")
        ax.set_ylim(y_lim)
        ax.legend()
        ax.grid(linestyle='--', alpha=0.7)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        safe_title = title.replace(':', '').replace('/', '').replace('\\', '')
        img_path = os.path.join(folder_path, f"{safe_title}.png")
        plt.savefig(img_path, dpi=300, bbox_inches='tight')
        print(f"图表已保存至: {img_path}")
        plt.close()

    def _visualize_discrete(self, series, index, title, folder_path):
        """可视化离散变量"""
        fig, ax = plt.subplots(figsize=(14, 6))
        fig.suptitle(f"{title}（离散数据）", fontsize=14)

        ax.plot(index, series, 'b-', linewidth=0.8, marker='o', markersize=4, alpha=0.7)
        ax.set_xlabel("时间")
        ax.set_ylabel("离散值")
        ax.grid(linestyle='--', alpha=0.7)

        distinct_values = series.nunique()
        ax.text(0.02, 0.98, f"不同值数量: {distinct_values}",
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        safe_title = title.replace(':', '').replace('/', '').replace('\\', '')
        img_path = os.path.join(folder_path, f"{safe_title}_离散时序图.png")
        plt.savefig(img_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _adaptive_threshold(self, scores):
        """
        自适应阈值计算：具体原理如下：分析数据点和其邻居的离散程度，
        利用二阶导数找到数据分布的突变点，从而动态确定一个阈值
        :param scores: 各模型异常检测的加权得分
        """
        scores = np.sort(scores)
        n = len(scores)
        avg_dist = np.zeros(n)

        for i in range(n):
            # 确定邻居范围（当前位置向前后各扩展n_neighbors//2个）
            start = max(0, i - self.neighbors // 2)
            end = min(n, i + self.neighbors // 2 + 1)
            neighbors = scores[start:end]
            avg_dist[i] = np.mean(np.abs(neighbors - scores[i]))

        # 通过二阶导数找密度突变点（突变点即异常与正常的分界）
        diff = np.diff(avg_dist, n=2)  # 二阶导数（反映变化率的变化）
        threshold_idx = np.argmax(diff) + 1  # 最大二阶导数位置即突变点
        return scores[threshold_idx]

    def _ensemble_score(self, series):
        """
        多模型集成异常检测：判断数据点得分，确定异常点
        :param series: 待检测的特征列数据

        return 
        :param final_scores: 每个样本的融合异常分数 
        :param (final_scores > threshold).astype(int): 异常检测标签,
             将布尔结果转换为整数（1 表示异常，0 表示正常）
        """
        scores_list = []   # 用来存个模型的分数
        n_models = len(self.clf_list)   # 集成模型的个数
        print(f"当前任务共{n_models}个模型参与异常检测")
        weights = np.array(self.weights) / np.sum(self.weights)  # 各模型的权重
        print("矩阵的维度：", weights.shape)

        for clf_class in self.clf_list:
            try:
                clf = clf_class(contamination=self.contamination)
                clf.fit(series)
                raw_scores = clf.decision_scores_.reshape(-1, 1)

                scaler = MinMaxScaler()
                norm_scores = scaler.fit_transform(raw_scores).flatten()
                scores_list.append(norm_scores)   # 不同模型对每个点的异常检测得分
            except Exception as e:
                print(f"{clf_class.__name__} 运行失败: {str(e)}")
                raise

        all_scores = np.vstack(scores_list).T    # 转置 行：模型  列：样本点
        print("矩阵的维度：", all_scores.shape)
        # 计算各模型异常检测加权得分
        final_scores = np.dot(all_scores, weights)

        # 处理NaN值
        if np.isnan(final_scores).any():
            final_scores = np.nan_to_num(final_scores, nan=0.0)

        # 动态阈值
        threshold_density = self._adaptive_threshold(final_scores)
        # 比例阈值
        threshold_contamination = np.percentile(
            final_scores,
            100 * (1 - self.contamination)
        )
        # 综合阈值（动态阈值+比例阈值）
        threshold = (
            self.alpha_threshold * threshold_density 
            + (1 - self.alpha_threshold) * threshold_contamination
        )
        
        return final_scores, (final_scores > threshold).astype(int)

    def _analyze_single_var(self, col, folder_path):
        """
        分析单个变量
        :param col: 待分析的变量名（数据列名）
        :param folder_path: 可视化结果的保存路径
        """
        series = self.df_processed[col]
        n_samples = len(series)

        if n_samples < 10:
            print(f"变量 {col} 数据量不足（{n_samples}条），已跳过")
            return None, None

        # 离散变量判断
        distinct_values = series.nunique()
        distinct_ratio = distinct_values / n_samples

        if self._is_discrete(series):
            print(f"变量 {col} 为离散数据（不同值: {distinct_values}, 占比: {distinct_ratio:.2%}）")
            self._visualize_discrete(
                series=series,
                index=self.df_processed.index,
                title=f"{col} - 离散变量时序特征",
                folder_path=folder_path
            )
            return np.zeros(n_samples, dtype=int), {
                '变量名': col,
                '样本数': n_samples,
                '异常得分均值': None,
                '异常得分标准差': None,
                '最大得分': None,
                '异常比例(%)': 0.0,
                '数据质量等级': '离散数据，未检测',
                '是否为离散数据': True,
                '不同值数量': distinct_values
            }

        # 连续变量处理
        series_vals = series.values.reshape(-1, 1)
        print(f"变量 {col}，数据量: {n_samples} 条（连续数据）")

        # 对连续数据进行多模型集成异常检测，得到每个样本的综合异常分数final_scores 和异常标签 labels
        final_scores, labels = self._ensemble_score(series_vals)

        # 计算质量指标
        mean_score = np.mean(final_scores)
        std_score = np.std(final_scores)
        max_score = np.max(final_scores)
        abnormal_ratio = np.mean(labels) * 100

        # 质量评级
        clamped_abnormal = min(abnormal_ratio, 10.0) / 10.0   #若异常比例超过 10%，按 10% 计算
        # 计算综合质量加权得分
        quality_score = (mean_score * 0.4 + std_score * 0.2 +
                         clamped_abnormal * 0.3 + max_score * 0.1)

        if quality_score < 0.05:
            quality = "优秀"
        elif quality_score < 0.1:
            quality = "良好"
        elif quality_score < 0.2:
            quality = "一般"
        else:
            quality = "差"

        print(f"质量评级: {quality}（综合得分: {quality_score:.4f}）")
        print(f"  - 异常得分均值: {mean_score:.4f}，标准差: {std_score:.4f}")
        print(f"  - 异常比例: {abnormal_ratio:.2f}%")

        # 可视化
        self._visualize_anomaly(
            series=series_vals.flatten(),
            labels=labels,
            index=self.df_processed.index,
            title=f"{col} - 异常检测结果",
            folder_path=folder_path
        )

        return labels, {
            '变量名': col,
            '样本数': n_samples,
            '异常得分均值': mean_score,
            '异常得分标准差': std_score,
            '最大得分': max_score,
            '异常比例(%)': abnormal_ratio,
            '数据质量等级': quality,
            '是否为离散数据': False,
            '不同值数量': distinct_values
        }

    def detect(self, file_path, is_parquet=False, use_cols=None):
        """
        执行异常检测流程

        Args:
            file_path: 输入文件路径
            is_parquet: 是否为Parquet格式
            use_cols: （可选）需要处理的列名列表 

        Returns:
            df_clean: 清洗后的DataFrame
        """
        start_time = time.time()
        self._print_step("开始异常检测流程")

        # 1. 创建输出文件夹
        folder_path = self._create_output_folder()

        # 2. 读取数据
        self._print_step(f"读取{'Parquet' if is_parquet else 'CSV'}文件")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        if is_parquet:
            self.df_raw = pd.read_parquet(file_path, columns=use_cols) if use_cols else pd.read_parquet(file_path)
        else:
            self.df_raw = pd.read_csv(file_path, usecols=use_cols) if use_cols else pd.read_csv(file_path)

        # 3. 数据预处理
        self._print_step("数据预处理")
        missing_ratio = self._preprocess_data()
        print(f"总数据的缺失率为{missing_ratio}")
        self._remove_duplicates()

        # 4. 批量检测变量
        self._print_step(f"批量检测（共{len(self.df_processed.columns)}个变量）")
        for col in tqdm(self.df_processed.columns, desc="处理进度"):
            labels, result = self._analyze_single_var(col, folder_path)
            if result:
                self.results.append(result)
                self.exception_dict[col] = labels

        # 5. 保存检测结果
        if self.results:
            self._print_step("保存检测结果")
            df_result = pd.DataFrame(self.results)
            result_path = os.path.join(folder_path, self.output_result)
            df_result.to_csv(result_path, index=False, encoding='utf-8-sig')
            print(f"检测结果已保存至: {result_path}")

        # 6. 处理异常值并保存清洗后数据
        self._print_step("数据清洗")
        self._handle_outliers()
        cleaned_path = os.path.join(folder_path, self.output_cleaned)
        self.df_clean.to_csv(cleaned_path, encoding='utf-8-sig')
        print(f"清洗后的数据已保存至: {cleaned_path}")

        print(f"异常检测耗时 耗时: {time.time() - start_time:.2f}秒")

        return self.df_clean


# 使用示例
if __name__ == "__main__":
    # 初始化检测器
    detector = TimeSeriesAnomalyDetector(
        clf_list=[PCA, IForest, SUOD, INNE, KNN, ALAD, OCSVM, HBOS],
        weights=[1, 1, 1, 1, 1, 1, 1, 1],
        contamination=0.05,
        output_folder="异常检测结果/测试数据"
    )

    # 执行检测（输入文件路径）
    cleaned_data = detector.detect(
        file_path=r"C:\Users\lizhuang1\Desktop\LiZhuang_JobRecord\school_work\PythonCode\异常检测集成 (2)\stable.csv",  # 替换为实际文件路径
        is_parquet=False,
        use_cols = []
    )

    # 打印清洗后的数据信息
    print("\n清洗后的数据预览:")
    print(cleaned_data.head())