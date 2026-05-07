import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
from utils.metrics import calculate_vas
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf
import warnings
from scipy.stats import wasserstein_distance

import os
import matplotlib.pyplot as plt

# 忽略警告
warnings.filterwarnings('ignore')


class PredictabilityAnalyzer_v1():
    def __init__(self, lag_y=5, lag_u=5, test_size=0.2, tags=None, seg_col=None, exp_dir=None, use_gpu=False):

        # -----------------输入参数含义---------------------
        # lag_y: 目标变量的历史滞后阶数
        # lag_u: 控制变量的历史滞后阶数
        # test_size: 测试集比例
        # tags: 字典，包含 'y' (目标变量列表) 和 'u' (控制变量列表)
        # seg_col: 分段标识列名 (可选)
        # exp_dir: 实验结果保存目录
        # use_gpu: 是否使用GPU加速

        self.lag_y = lag_y
        self.lag_u = lag_u
        self.test_size = test_size
        self.results = {}
        self.tags = tags
        self.exp_dir = exp_dir
        self.seg_col = seg_col

        if not os.path.exists(self.exp_dir):
            os.makedirs(self.exp_dir)

        self.log_path = os.path.join(self.exp_dir, 'conclusion.txt')
        with open(self.log_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")

        self._log(f">>> 实验结果将保存至: {self.exp_dir}")

        # =========================================================
        # 判定阈值
        # =========================================================
        self.TH_W_DIST_SIG = 0.05  # 显著提升阈值 (用于 diagnose)
        self.TH_W_DIST_SIM = 0.05  # 相似度容忍阈值 (用于 horizon 探测)
        self.TH_TRANSIENT_IMP = 0.10  # 瞬态提升阈值 (用于瞬态检测)

        # XGBoost 参数
        self.xgb_params = {
            'n_estimators': 100,
            'max_depth': 7,
            'learning_rate': 0.1,
            'min_child_weight': 5,
            'gamma': 1.0,
            'reg_lambda': 3.0,
            'objective': 'reg:absoluteerror',
            'verbosity': 0,
            'random_state': 42
        }

        # GPU 配置
        if use_gpu:
            self.xgb_params['device'] = 'cuda'
            self.xgb_params['tree_method'] = 'hist'
            # 注意：GPU模式下通常不需要 n_jobs，或者设为 -1 也没影响
        else:
            self.xgb_params['n_jobs'] = -1

    def _log(self, message):
        print(message)
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(message + '\n')

    def _plot_pair_comparison(self, y_true, y_pred, model_name, step_k=1, n_points=100):
        """绘制 True vs Pred 对比图 (前100个点)"""
        plt.figure(figsize=(12, 5))

        # 防止数据不够100个点
        limit = min(len(y_true), n_points)
        x = np.arange(limit)

        plt.plot(x, y_true[:limit], label='True Value', color='black', linewidth=1.5, alpha=0.7)
        plt.plot(x, y_pred[:limit], label=f'{model_name} Prediction', color='dodgerblue', linewidth=1.5, linestyle='--')

        title = f"{model_name} vs True (First {limit} points)"
        if step_k > 1:
            title += f" @ Horizon k={step_k}"

        plt.title(title, fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xlabel("Time Step")
        plt.ylabel("Value")

        # 文件名处理
        safe_name = model_name.replace(" ", "_").lower()
        fname = f"plot_{safe_name}_k{step_k}.png"
        save_path = os.path.join(self.exp_dir, fname)

        plt.savefig(save_path)
        plt.close()

    # -------------------------------------------------------------------------
    # 核心工具函数
    # -------------------------------------------------------------------------

    def _calculate_wasserstein_norm(self, residuals_base, residuals_new):
        """
        计算两个残差分布的归一化 Wasserstein 距离
        关注：绝对误差分布 (|y - y_pred|)
        """
        abs_res_base = np.abs(residuals_base)
        abs_res_new = np.abs(residuals_new)

        # 计算原始 W-Distance
        dist = wasserstein_distance(abs_res_base, abs_res_new)

        # 归一化：除以 Base 的平均误差，使其成为相对量
        base_mean = np.mean(abs_res_base)
        if base_mean == 0: base_mean = 1e-9

        return dist / base_mean


    def _is_significant_improvement(self, residuals_new, residuals_base):
        """
        [核心判定] 判断 New 模型是否比 Base 模型有显著提升
        条件：
        1. New 的平均误差必须更小 (方向正确)
        2. 分布差异 (Wasserstein) 必须大于阈值 (幅度显著)
        """
        # 1. 方向校验 (Direction Check)
        mae_new = np.mean(np.abs(residuals_new))
        mae_base = np.mean(np.abs(residuals_base))

        if mae_new >= mae_base:
            return False  # 误差没变小，甚至变大了，肯定不是提升

        # 2. 幅度校验 (Magnitude Check via Distribution)
        norm_w_dist = self._calculate_wasserstein_norm(residuals_base, residuals_new)

        return norm_w_dist > self.TH_W_DIST_SIG

    def _check_white_noise(self, residuals):
        """自适应 Ljung-Box 检验 + ACF 兜底"""
        n = len(residuals)
        lag_val = int(min(10 * np.log10(n), n // 5))
        lag_val = max(lag_val, 10)

        lb_test = acorr_ljungbox(residuals, lags=[lag_val], return_df=True)
        p_value = lb_test['lb_pvalue'].values[0]

        if p_value > 0.05:
            return True
        else:
            # ACF 兜底
            acf_values = acf(residuals, nlags=lag_val, fft=True)[1:]
            if np.max(np.abs(acf_values)) < 0.05:
                return True
            return False

    def VAS_loss(self, y_true, y_pred):
        """每100个点计算 VAS 损失，用于模型评估"""
        vas_all = []
        step = 100
        if len(y_true) < step:
            return calculate_vas(y_true, y_pred)

        for i in range(0, len(y_true), step):
            # 处理切片越界自动截断
            end_idx = min(i + step, len(y_true))
            if end_idx - i < 2: continue  # 避免点太少
            vas = calculate_vas(y_true[i:end_idx], y_pred[i:end_idx])
            vas_all.append(vas)
        return np.mean(vas_all)

    # -------------------------------------------------------------------------
    # 数据处理与特征构造
    # -------------------------------------------------------------------------

    def _prepare_data(self, df, exclude_u_cols=None):
        data = df.copy()

        target_col = self.tags['y'][0]
        u_cols_config = self.tags['u']
        if isinstance(u_cols_config, str): u_cols_config = [u_cols_config]

        # 检查 Target 是否存在
        if target_col not in data.columns:
            raise ValueError(f"错误：数据集中缺少目标列 '{target_col}'，无法进行预测。")

        # 检查 U 是否存在，计算交集
        existing_cols = set(data.columns)
        u_cols = [col for col in u_cols_config if col in existing_cols]
        missing_u = [col for col in u_cols_config if col not in existing_cols]

        if missing_u:
            self._log(f"   [Warning] 配置文件中的以下控制量在数据集中不存在，将被忽略: {missing_u}")
            # 更新 self.tags['u']
            self.tags['u'] = u_cols

        if exclude_u_cols:
            u_cols = [col for col in u_cols if col not in exclude_u_cols]

        if not u_cols:
            self._log(f"   [Warning] 没有找到任何有效的控制量 u，模型将退化为纯历史预测 (Full == Only-y)。")

        # 定义安全操作算子
        def safe_shift(col, n):
            if self.seg_col:
                return data.groupby(self.seg_col)[col].shift(n)
            else:
                return data[col].shift(n)

        def safe_diff(col):
            if self.seg_col:
                return data.groupby(self.seg_col)[col].diff()
            else:
                return data[col].diff()

        # 筛选有效列
        cols_to_keep = [target_col] + u_cols + ([self.seg_col] if self.seg_col else [])
        data = data[cols_to_keep]

        # 构造 Diff
        data[f'{target_col}_diff'] = safe_diff(target_col)
        for u_tag in u_cols:
            data[f'{u_tag}_diff'] = safe_diff(u_tag)

        features_y, features_u_hist, features_u_curr = [], [], []

        # 构造 Lag 特征
        for i in range(1, self.lag_y + 1):
            col_raw, col_diff = f'y_lag_{i}', f'y_diff_lag_{i}'
            data[col_raw] = safe_shift(target_col, i)
            data[col_diff] = safe_shift(f'{target_col}_diff', i)
            features_y.extend([col_raw, col_diff])

        for i in range(1, self.lag_u + 1):
            for u_tag in u_cols:
                col_raw, col_diff = f'{u_tag}_lag_{i}', f'{u_tag}_diff_lag_{i}'
                data[col_raw] = safe_shift(u_tag, i)
                data[col_diff] = safe_shift(f'{u_tag}_diff', i)
                features_u_hist.extend([col_raw, col_diff])

        for u_tag in u_cols:
            col_raw, col_diff = f'{u_tag}_current', f'{u_tag}_diff_current'
            data[col_raw] = data[u_tag]
            data[col_diff] = data[f'{u_tag}_diff']
            features_u_curr.extend([col_raw, col_diff])

        data.dropna(inplace=True)
        split = int(len(data) * (1 - self.test_size))
        return data.iloc[:split], data.iloc[split:], features_y, features_u_hist, features_u_curr

    # -------------------------------------------------------------------------
    # 训练与预测
    # -------------------------------------------------------------------------

    def fit_predict(self, df):
        self._log(">>> 开始训练四个基准模型 (Target: Diff)...")
        train, test, y_feats, u_hist_feats, u_curr_feats = self._prepare_data(df)

        target_col = self.tags['y'][0]
        # Target: Diff
        y_train_diff = train[target_col] - train['y_lag_1']
        y_test = test[target_col]
        p_base = test['y_lag_1'].values

        self.y_test_values = y_test.values

        res = {}
        df_preds = pd.DataFrame({'y_true': y_test.values})
        metrics_list = []
        for model_type in ['Naive', 'Only-y', 'Full', 'Oracle']:
            if model_type == 'Naive':
                pred = p_base
            else:
                if model_type == 'Only-y':
                    feats = y_feats
                elif model_type == 'Full':
                    feats = y_feats+u_hist_feats
                else:
                    feats = y_feats+u_hist_feats + u_curr_feats

                model = xgb.XGBRegressor(**self.xgb_params)
                model.fit(train[feats], y_train_diff)
                pred_diff = model.predict(test[feats])
                pred = p_base + pred_diff

            rmse = np.sqrt(mean_squared_error(y_test.values, pred))
            mape = mean_absolute_percentage_error(y_test.values, pred)
            r2 = r2_score(y_test.values, pred)
            vas = self.VAS_loss(y_test.values, pred)
            residuals = y_test.values - pred

            # 存储残差用于后续 W-Distance 计算
            res[model_type] = {'RMSE': rmse, 'VAS': vas, 'Residuals': residuals}
            df_preds[f'pred_{model_type}'] = pred
            metrics_list.append({'Model': model_type, 'RMSE': rmse, 'VAS': vas, 'MAPE': mape, 'R2': r2})

            self._log(f"[{model_type}] RMSE: {rmse:.6f}, R2: {r2:.6f}, VAS: {vas:.6f}, MAPE: {mape:.6f}")

            # 绘制前100个点对比图
            self._plot_pair_comparison(y_test.values, pred, model_type, step_k=1)

        self.results = res

        # 保存结果
        pd.DataFrame(metrics_list).to_csv(os.path.join(self.exp_dir, 'metrics_summary.csv'), index=False)
        df_preds.to_csv(os.path.join(self.exp_dir, 'predictions.csv'), index=False)

        self._log(f">>> 结果已保存至 {self.exp_dir}")

        return res

    def _train_evaluate_useful(self, df, exclude_u_cols=None):
        train, test, y_feats, u_hist_feats, u_curr_feats = self._prepare_data(df, exclude_u_cols=exclude_u_cols)
        if len(train) < 50: return None

        y_train_diff = train[self.tags['y'][0]] - train['y_lag_1']
        y_test = test[self.tags['y'][0]].values
        p_base = test['y_lag_1'].values

        m2 = xgb.XGBRegressor(**self.xgb_params)
        m2.fit(train[y_feats + u_hist_feats + u_curr_feats], y_train_diff)
        p_oracle = p_base + m2.predict(test[y_feats + u_hist_feats + u_curr_feats])

        return {
            'res_naive': y_test - p_base,
            'res_oracle': y_test - p_oracle,
            'std_y': np.std(y_test),
            'y_values': y_test
        }

    def _train_evaluate_silent(self, df, exclude_u_cols=None):
        """静默训练，用于 Horizon 探测"""
        train, test, y_feats, u_hist_feats, u_curr_feats = self._prepare_data(df, exclude_u_cols=exclude_u_cols)
        if len(train) < 50: return None

        y_train_diff = train[self.tags['y'][0]] - train['y_lag_1']
        y_test = test[self.tags['y'][0]].values
        p_base = test['y_lag_1'].values

        # 1. Full
        m1 = xgb.XGBRegressor(**self.xgb_params)
        m1.fit(train[y_feats + u_hist_feats], y_train_diff)
        pred_full_diff = m1.predict(test[y_feats + u_hist_feats])
        p_full = p_base + pred_full_diff

        # 2. Oracle
        m2 = xgb.XGBRegressor(**self.xgb_params)
        m2.fit(train[y_feats + u_hist_feats + u_curr_feats], y_train_diff)
        pred_oracle_diff = m2.predict(test[y_feats + u_hist_feats + u_curr_feats])
        p_oracle = p_base + pred_oracle_diff

        res_naive = (y_test - p_base).copy()
        res_full = (y_test - p_full).copy()
        res_oracle = (y_test - p_oracle).copy()

        std_y = float(np.std(y_test))

        try:
            m1.get_booster().__del__()
        except:
            pass

        try:
            m2.get_booster().__del__()
        except:
            pass

        del m1
        del m2
        del pred_full_diff
        del pred_oracle_diff
        del p_full
        del p_oracle
        del train
        del test

        import gc
        gc.collect()

        return {
            'res_naive': res_naive,
            'res_full': res_full,
            'res_oracle': res_oracle,
            'std_y': std_y,
            'y_values': y_test.copy()
        }

    # -------------------------------------------------------------------------
    # 诊断与最大步长探测
    # -------------------------------------------------------------------------

    def _check_linear_leakage(self, df):
        """
        检查是否存在强线性泄露 (Trivial Linear Leakage)
        返回: (是否存在泄露, 最大相关系数, 对应的变量名)
        """
        target_col = self.tags['y'][0]
        y = df[target_col]

        max_corr = 0
        leaky_feat = None

        u_cols = self.tags['u']
        if isinstance(u_cols, str): u_cols = [u_cols]

        for u_col in u_cols:
            # 计算皮尔逊相关系数 (Pearson Correlation)
            corr = df[u_col].corr(y)
            abs_corr = abs(corr)

            if abs_corr > max_corr:
                max_corr = abs_corr
                leaky_feat = u_col

        # 判定阈值：如果相关系数 > 0.95，通常认为是物理公式直接计算或泄露
        # 工业上很少有非平凡的动态系统能达到 0.95 的瞬时线性相关
        is_leaky = max_corr > 0.95

        return is_leaky, max_corr, leaky_feat

    def _check_transient_improvement(self, y_true, res_only_y, res_full):
        # ---------------------------------------------------------
        # 1. 筛选关键时刻 (Filter Critical Moments)
        # ---------------------------------------------------------
        # 我们不看 y 的变化率，而是看 Only-y 哪里“痛” (误差大)
        # 选取 Only-y 误差最大的前 2% 样本
        threshold = np.percentile(res_only_y, 98)

        # [兜底]: 如果整个系统非常平稳，最大误差都微乎其微，说明全是噪声，没必要测
        if threshold < 1e-5:
            return False, 0.0

        # 生成掩码：只关注这些“难预测”的点
        mask_fail = res_only_y >= threshold

        # [兜底]: 如果点太少(比如数据量极小)，无法统计
        if np.sum(mask_fail) < 5:
            return False, 0.0

        # ---------------------------------------------------------
        # 2. 局部对比 (Local Comparison)
        # ---------------------------------------------------------
        # 计算在这些困难点上的 RMSE
        rmse_only_y_peak = np.sqrt(np.mean(res_only_y[mask_fail] ** 2))
        rmse_full_peak = np.sqrt(np.mean(res_full[mask_fail] ** 2))

        # ---------------------------------------------------------
        # 3. 计算改善率 (Improvement Rate)
        # ---------------------------------------------------------
        if rmse_only_y_peak == 0: return False, 0.0

        improvement = (rmse_only_y_peak - rmse_full_peak) / rmse_only_y_peak

        is_effective = improvement > self.TH_TRANSIENT_IMP

        if is_effective:
            self._log(
                f"   [瞬态检测] 发现隐性控制! 在Top2%误差均值处: Only-y({rmse_only_y_peak:.6f}) -> Full({rmse_full_peak:.6f}), 提升 {improvement:.1%}")
        else:
            self._log(
                f"   [瞬态检测] 未发现显著提升: Only-y({rmse_only_y_peak:.6f}) -> Full({rmse_full_peak:.6f}), 提升 {improvement:.1%}")

        return is_effective, improvement

    def _plot_horizon_curve(self, history, best_k):
        """绘制 Horizon 探测过程中的多指标变化曲线"""
        if not history: return

        df_hist = pd.DataFrame(history).sort_values('k')

        # 创建 2行3列 的子图
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f'Horizon Detection Analysis (Best k={best_k})', fontsize=16)

        # 定义要画的指标和对应的位置
        metrics_config = [
            ('w_dist', 'Wasserstein Dist (Full vs Oracle)', axes[0, 0], True),  # True表示越小越好
            ('rmse', 'RMSE (Full Model)', axes[0, 1], True),
            ('vas', 'VAS (Full Model)', axes[0, 2], False),  # False表示越大越好
            ('mape', 'MAPE (Full Model)', axes[1, 0], True),
            ('r2', 'R2 Score (Full Model)', axes[1, 1], False),
            ('R2_diff','R2 Score (DIFF)', axes[1, 2], False),
        ]

        valid_points = df_hist[df_hist['is_valid']]
        invalid_points = df_hist[~df_hist['is_valid']]

        for col, title, ax, lower_is_better in metrics_config:
            # 绘制曲线
            ax.plot(df_hist['k'], df_hist[col], marker='o', linestyle='-', alpha=0.7, label='Trend')

            # 标记有效/无效点
            ax.scatter(valid_points['k'], valid_points[col], color='green', s=60, zorder=5, label='Valid')
            ax.scatter(invalid_points['k'], invalid_points[col], color='red', s=60, marker='x', zorder=5,
                       label='Invalid')

            # 标记最佳 k
            if best_k > 1:
                ax.axvline(x=best_k, color='g', linestyle=':', alpha=0.8, label=f'Best k={best_k}')

            # 如果是 W-Dist，画阈值线
            if col == 'w_dist':
                ax.axhline(y=self.TH_W_DIST_SIM, color='r', linestyle='--', label=f'Thresh ({self.TH_W_DIST_SIM})')

            ax.set_title(title)
            ax.set_xlabel('Horizon Step (k)')
            ax.grid(True, alpha=0.3)
            if col == 'w_dist': ax.legend()  # 只在第一个图显示图例，避免杂乱

        # 最后一个子图留空或写总结
        #axes[1, 2].axis('off')
        #axes[1, 2].text(0.1, 0.5, f"Best Horizon: {best_k}\n\nMetrics at Best k:\n"
                                  #f"RMSE: {df_hist[df_hist['k'] == best_k]['rmse'].values[0]:.6f}\n"
                                  #f"R2:   {df_hist[df_hist['k'] == best_k]['r2'].values[0]:.6f}\n"
                                  #f"R2_Diff:   {df_hist[df_hist['k'] == best_k]['R2_diff'].values[0]:.6f}\n"
                                  #f"VAS:  {df_hist[df_hist['k'] == best_k]['vas'].values[0]:.6f}",
                        #fontsize=12, bbox=dict(facecolor='white', alpha=0.8))

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

        plot_path = os.path.join(self.exp_dir, 'horizon_metrics_curve.png')
        plt.savefig(plot_path)
        plt.close()
        self._log(f">>> 多指标 Horizon 曲线图已保存至 {plot_path}")


    def _evaluate_useful(self, df,k, exclude_u_cols=None):
        if k > 1:
            if self.seg_col:
                def downsample_segment(group):
                    block_ids = np.arange(len(group)) // k
                    res = group.groupby(block_ids).mean(numeric_only=True)
                    res[self.seg_col] = group[self.seg_col].iloc[0]
                    return res

                df_resampled = df.groupby(self.seg_col, group_keys=False).apply(downsample_segment).reset_index(
                    drop=True)
            else:
                df_resampled = df.groupby(np.arange(len(df)) // k).mean(numeric_only=True).reset_index(drop=True)
        else:
            df_resampled = df.copy()

        res = self._train_evaluate_useful(df_resampled, exclude_u_cols=exclude_u_cols)

        record = {'k': k, 'w_dist': None, 'rmse': None, 'vas': None, 'mape': None, 'r2': None,
                  'is_valid': False, 'reason': ''}

        if res is None:
            record['reason'] = 'Data Insufficient'
            return False, record


        if self._is_significant_improvement(res['res_naive'],res['res_oracle']):
            return True, record

        else:
            record['reason']='Data Invalid'
            return False, record




    def _evaluate_horizon_step(self, df, k, exclude_u_cols=None):
        """
        辅助函数：评估特定步长 k 是否有效
        返回: (is_valid, record_dict)
        """
        # 1. 降采样 (保持原有逻辑，支持 Seg)
        if k > 1:
            if self.seg_col:
                def downsample_segment(group):
                    block_ids = np.arange(len(group)) // k
                    res = group.groupby(block_ids).mean(numeric_only=True)
                    res[self.seg_col] = group[self.seg_col].iloc[0]
                    return res

                df_resampled = df.groupby(self.seg_col, group_keys=False).apply(downsample_segment).reset_index(
                    drop=True)
            else:
                df_resampled = df.groupby(np.arange(len(df)) // k).mean(numeric_only=True).reset_index(drop=True)
        else:
            df_resampled = df

        # 2. 训练评估
        res = self._train_evaluate_silent(df_resampled, exclude_u_cols=exclude_u_cols)
        if k < 300:
            w_self = self.rolling_wasserstein_self_drift(
                res['res_naive'],
                window=100,
                delta=10,
                use_abs=True
            )
            th_welf = np.percentile(w_self, 95)

            self.TH_W_DIST_SIM = min(0.1,th_welf)
            print(f"第{k}轮下的阈值计算{th_welf},最终阈值{self.TH_W_DIST_SIM}")

        else:
            self.TH_W_DIST_SIM = 0.1

        record = {'k': k, 'w_dist': None, 'rmse': None, 'vas': None, 'mape': None, 'r2': None,
                  'is_valid': False, 'reason': '','u_valid':True,'R2_diff':None}

        if res is None:
            record['reason'] = 'Data Insufficient'
            return False, record,None,None

        # 3. 计算指标
        y_true_k = res['y_values']
        y_pred_full_k = y_true_k - res['res_full']
        y_pred_naive_k = y_true_k - res['res_naive']
        y_pred_oracle_k = y_true_k - res['res_oracle']  # [新增] 还原 Oracle 预测值

        rmse_k = np.sqrt(mean_squared_error(y_true_k, y_pred_full_k))
        rmse_naive_k = np.sqrt(mean_squared_error(y_true_k, y_pred_naive_k))
        mape_k = mean_absolute_percentage_error(y_true_k, y_pred_full_k)
        r2_k = r2_score(y_true_k, y_pred_full_k)
        diff_r2=(rmse_naive_k - rmse_k)/rmse_naive_k
        vas_k = self.VAS_loss(y_true_k, y_pred_full_k)

        record.update({'rmse': rmse_k, 'vas': vas_k, 'mape': mape_k, 'r2': r2_k,'R2_diff':diff_r2})

        if len(y_true_k) > 0:
            self._plot_pair_comparison(y_true_k, y_pred_full_k, "Full_Model", step_k=k)
            self._plot_pair_comparison(y_true_k, y_pred_oracle_k, "Oracle_Model", step_k=k)

        # 4. 校验逻辑 (基于你提供的代码)
        is_valid_step = True
        u_valid = True
        fail_reason = ""

        # 4.1 Oracle 有效性 (底线)
        rmse_oracle = np.sqrt(np.mean(res['res_oracle'] ** 2))
        if rmse_oracle > 0.95 * res['std_y']:
            is_valid_step = False
            fail_reason = "Oracle Failed (Low R2)"

        # 4.2 Full 有效性 (vs Naive)
        if is_valid_step:
            if not self._is_significant_improvement(res['res_full'], res['res_naive']):
                if np.mean(res['res_full'] ** 2) >= np.mean(res['res_naive'] ** 2):
                    is_valid_step = False
                    u_valid = False
                    fail_reason = "Full < Naive"

        # 4.3 分布一致性 (Full vs Oracle)
        norm_w_dist = self._calculate_wasserstein_norm(res['res_oracle'], res['res_full'])
        record['w_dist'] = norm_w_dist
        record['u_valid'] = u_valid

        if is_valid_step:
            if norm_w_dist <= self.TH_W_DIST_SIM:
                pass  # Valid
            else:
                is_valid_step = False
                u_valid = True
                fail_reason = f"Dist > Threshold ({norm_w_dist:.6f})"

        record['is_valid'] = is_valid_step
        record['reason'] = fail_reason

        return is_valid_step, record, res,u_valid

    def find_usefule_predictable_horizon(self,df, max_limit=1200, exclude_u_cols=None):
        self._log(f"\n>>> 正在探测数据是否真的不可预测 (Exponential Search)...")
        n_samples = len(df)
        abs_limit = n_samples // 50
        if abs_limit < 1: abs_limit = 1

        if max_limit is None:
            search_limit = abs_limit
        else:
            search_limit = min(max_limit, abs_limit)

        high_k=5
        best_key=None
        while high_k <= search_limit:
            is_valid, rec= self._evaluate_useful(df, high_k, exclude_u_cols)

            if is_valid:
                self._log(f"   [Check k={high_k}] 有效 (数据在降采样{high_k}时，从不可预测向可预测转变) ")
                best_key = high_k
                break
            else:
                self._log(f"   [Check k={high_k}] 失效 (数据在降采样{high_k}时，仍不可预测)")
                high_k *= 2

        if best_key is None:
            return False,best_key

        else:
            return True,best_key



    def find_max_predictable_horizon(self, df, max_limit=1200, exclude_u_cols=None):
        self._log(f"\n>>> 正在探测最大可预测步长 (Exponential Search)...")
        if exclude_u_cols:
            self._log(f"   [Info] 已剔除泄露/干扰特征: {exclude_u_cols}")

        n_samples = len(df)
        abs_limit = n_samples // 50
        if abs_limit < 1: abs_limit = 1

        if max_limit is None:
            search_limit = abs_limit
        else:
            search_limit = min(max_limit, abs_limit)

        history_records = []
        best_k = 1
        best_k_res = None

        # =========================================================
        # 阶段 0: 处理 k=1 (复用 vs 重算)
        # =========================================================

        # 标记是否需要从 k=1 开始算
        start_from_k1 = True
        is_u_valid = True

        # 如果没有剔除特征，直接复用 fit_predict 的结果，节省时间
        if exclude_u_cols is None and self.results:
            self._log("   [Info] 复用 fit_predict 的 k=1 结果...")

            # 1. 重构 res 字典 (模拟 _train_evaluate_silent 的输出)
            y_true = self.y_test_values  # 在 fit_predict 中保存的
            res_k1 = {
                'y_values': y_true,
                'res_full': self.results['Full']['Residuals'],
                'res_oracle': self.results['Oracle']['Residuals'],
                'res_naive': self.results['Naive']['Residuals'],
                'res_only': self.results['Only-y']['Residuals'],
                'std_y': np.std(y_true)
            }

            # 2. 构造记录
            record = {'k': 1, 'w_dist': None, 'rmse': None, 'vas': None, 'mape': None, 'r2': None,
                      'is_valid': False, 'reason': '','u_valid':True,'R2_Diff':None}

            # 计算指标
            y_pred_full = y_true - res_k1['res_full']
            y_pred_naive = y_true - res_k1['res_naive']
            rmse_k = self.results['Full']['RMSE']
            rmse_naive_k = self.results['Naive']['RMSE']
            vas_k = self.results['Full']['VAS']
            # 注意：fit_predict 里没算 MAPE/R2 的话要补算，或者直接从 metrics_summary 取
            # ��里简单重算一下确保准确
            mape_k = mean_absolute_percentage_error(y_true, y_pred_full)
            r2_k = r2_score(y_true, y_pred_full)
            diff_r2=(rmse_naive_k-rmse_k)/rmse_naive_k

            record.update({'rmse': rmse_k, 'vas': vas_k, 'mape': mape_k, 'r2': r2_k,'R2_Diff': diff_r2})

            # 校验逻辑 (复制自 _evaluate_horizon_step)
            is_valid_step = True
            fail_reason = ""

            rmse_oracle = np.sqrt(np.mean(res_k1['res_oracle'] ** 2))
            if rmse_oracle > 0.95 * res_k1['std_y']:
                is_valid_step = False
                fail_reason = "Oracle Failed (Low R2)"

            if is_valid_step:
                w_dist_improvement = self._calculate_wasserstein_norm(res_k1['res_naive'], res_k1['res_full'])
                rmse_full = rmse_k
                rmse_naive = self.results['Naive']['RMSE']
                rmse_imp = (rmse_naive - rmse_full) / rmse_naive
                self._log(f"Gain {rmse_imp}")

                if rmse_imp < 0.001 and w_dist_improvement < 0.01:
                    is_valid_step = False
                    is_u_valid = False
                    fail_reason = f"Full ≈ Naive (No Gain, Imp={rmse_imp:.1%})"

                if rmse_full >= rmse_naive:
                    is_valid_step = False
                    is_u_valid = False
                    fail_reason = "Full < Naive"

            norm_w_dist = self._calculate_wasserstein_norm(res_k1['res_oracle'], res_k1['res_full'])
            record['w_dist'] = norm_w_dist

            if is_valid_step:
                if norm_w_dist > self.TH_W_DIST_SIM:
                    is_valid_step = False
                    is_u_valid = True
                    fail_reason = f"Dist > Threshold ({norm_w_dist:.6f})"

            record['is_valid'] = is_valid_step
            record['reason'] = fail_reason
            record['u_valid'] = is_u_valid

            # 保存记录
            history_records.append(record)

            if is_valid_step:
                self._log(f"   [Check k=1] 有效 (Diff: {norm_w_dist:.6f}, R2: {r2_k:.6f})")
                best_k_res = res_k1
                start_from_k1 = False  # 标记不用再算 k=1 了
            else:
                self._log(f"   [Check k=1] 失效 ({fail_reason})")
                # k=1 都失效了，直接结束
                self._plot_horizon_curve(history_records, 0)
                pd.DataFrame(history_records).to_csv(os.path.join(self.exp_dir, 'horizon_history.csv'), index=False)
                return 0,False

        # =========================================================
        # 阶段 1: 指数探索
        # =========================================================
        low = 1
        high = 2

        # 如果不能复用 (有剔除列) 或者复用逻辑未执行，则正常计算 k=1
        if start_from_k1:
            is_valid, rec, res_k1,is_u_valid = self._evaluate_horizon_step(df, 1, exclude_u_cols)
            history_records.append(rec)

            if is_valid:
                self._log(f"   [Check k=1] 有效 (Diff: {rec['w_dist']:.6f}, R2: {rec['r2']:.6f})")
                best_k_res = res_k1
            else:
                self._log(f"   [Check k=1] 失效 ({rec['reason']})")
                #self._plot_horizon_curve(history_records, 0)
                pd.DataFrame(history_records).to_csv(os.path.join(self.exp_dir, 'horizon_history.csv'), index=False)
                return 0,False

                # 开始倍增 (从 k=2 开始)
        while high <= search_limit:
            is_valid, rec, res_curr,is_u_valid = self._evaluate_horizon_step(df, high, exclude_u_cols)
            history_records.append(rec)

            if is_valid:
                self._log(f"   [Check k={high}] 有效 (Diff: {rec['w_dist']:.6f}, R2: {rec['r2']:.6f}) -> 倍增")
                best_k = high
                best_k_res = res_curr
                low = high
                high *= 2
            else:
                self._log(f"   [Check k={high}] 失效 ({rec['reason']}) -> 锁定区间 [{low}, {high}]")
                break

        high = min(high, search_limit)

        # =========================================================
        # 阶段 2: 二分精搜 (代码不变)
        # =========================================================
        if low < high:
            self._log(f"   >>> 进入精细化搜索区间: [{low}, {high}]")
            while low <= high:
                mid = (low + high) // 2

                existing_rec = next((r for r in history_records if r['k'] == mid), None)
                if existing_rec:
                    if existing_rec['is_valid']:
                        best_k = max(best_k, mid)
                        low = mid + 1
                    else:
                        high = mid - 1
                    continue

                is_valid, rec, res_curr,is_u_valid = self._evaluate_horizon_step(df, mid, exclude_u_cols)
                history_records.append(rec)

                if is_valid:
                    self._log(f"   [Binary k={mid}] 有效 (Diff: {rec['w_dist']:.6f}, R2: {rec['r2']:.6f})")
                    best_k = mid
                    best_k_res = res_curr
                    low = mid + 1
                else:
                    self._log(f"   [Binary k={mid}] 失效 ({rec['reason']})")
                    high = mid - 1

        else:
            self._log("未找到时滞信息")


        # --- 结束处理 ---
        self._plot_horizon_curve(history_records, best_k)
        pd.DataFrame(history_records).sort_values('k').to_csv(os.path.join(self.exp_dir, 'horizon_history.csv'),
                                                              index=False)

        if best_k_res is not None:
            y_true = best_k_res['y_values']
            y_pred_full = y_true - best_k_res['res_full']
            y_pred_oracle = y_true - best_k_res['res_oracle']

            df_best = pd.DataFrame({
                'y_true': y_true,
                'y_pred_full': y_pred_full,
                'y_pred_oracle': y_pred_oracle
            })
            df_best.to_csv(os.path.join(self.exp_dir, f'horizon_best_k{best_k}_preds.csv'), index=False)
            self._log(f">>> Best K ({best_k}) 的预测数据已保存")

        return best_k,is_u_valid

    def rolling_wasserstein_self_drift(self,residuals,window: int = 200,delta: int = 10,use_abs: bool = True):
        """
        估计残差分布的“自然 Wasserstein 漂移”

        Returns
        -------
        w_values : np.ndarray
            每个时间点上的 W(res(t), res(t+Δ))
        """

        if use_abs:
            residuals = np.abs(residuals)

        base_mean = np.mean(residuals)

        w_values = []

        max_start = len(residuals) - window - delta
        for t in range(max_start):
            w1 = residuals[t: t + window]
            w2 = residuals[t + delta: t + delta + window]

            if len(w1) < window or len(w2) < window:
                continue

            w = wasserstein_distance(w1, w2)

            if base_mean == 0: base_mean = 1e-9
            w=w/base_mean
            w_values.append(w)

        return np.asarray(w_values)

    def diagnose(self, df_source, result_json=None,remove_info=None):
        """
        基于 Wasserstein 距离分布差异的全流程诊断
        """
        self._log(str(result_json))
        res = self.results
        if not res: return "请先执行 fit_predict"

        conclusion = ""
        conclusion_prefix = ""  # 用于存放泄露警告
        need_horizon_check = False
        execute_step3 = False  # 控制是否进入动力学分析

        # 用于存储需要剔除的泄露列
        leaky_cols_to_exclude = []

        # 提取残差
        res_naive = res['Naive']['Residuals']
        res_only = res['Only-y']['Residuals']
        res_full = res['Full']['Residuals']
        res_oracle = res['Oracle']['Residuals']


        # ----------------------------
        # 新增：计算并准备打印每个模型相对于 Naive 的归一化 Wasserstein 距离，并排序
        # ----------------------------
        try:
            wd_map = {}
            wd_map['Naive'] = 0.0
            wd_map['Only-y'] = self._calculate_wasserstein_norm(res_naive, res_only)
            wd_map['Full'] = self._calculate_wasserstein_norm(res_naive, res_full)
            wd_map['Oracle'] = self._calculate_wasserstein_norm(res_naive, res_oracle)
        except Exception as e:
            # 遇到异常也要继续诊断，但标记为不可用
            self._log(f"[Warn] 计算 Wasserstein 距离失败: {e}")
            wd_map = {ks: None for ks in ['Naive', 'Only-y', 'Full', 'Oracle']}

        # 排序（按距离从大到小）
        sorted_wd = sorted(wd_map.items(), key=lambda x: (x[1] is not None, x[1]), reverse=True)
        # 构造可读字符串
        wd_lines = ["\nWasserstein (normalized) relative to Naive (sorted desc):"]
        for ks, v in sorted_wd:
            if v is None:
                wd_lines.append(f"  {ks}: N/A")
            else:
                wd_lines.append(f"  {ks}: {v:.6f}")
        wd_info_str = "\n".join(wd_lines) + "\n"

        # =========================================================================
        # Step 1: 全局可预测性 (Oracle vs Naive)
        # =========================================================================
        if not self._is_significant_improvement(res_oracle, res_naive):
            if self._check_white_noise(res_oracle):
                conclusion = "结论：随机系统 —— 不可预测 (白噪声)"
            else:
                conclusion = "结论：缺变量 —— 需寻找新特征 (非白噪声但无法预测)"
            useful_sate,best_key=self.find_usefule_predictable_horizon(df_source)
            if useful_sate:
                re_conclusion=f"补充结论：在降采样{best_key}后，数据可预测"
            else:
                re_conclusion="补充结论：在多次降采样后，数据仍不可预测，变量未找对或者目标变量不具备可预测性"
            final_out = conclusion +'\n'+re_conclusion+wd_info_str+remove_info
            self._log("\n" + "=" * 30)
            self._log(final_out)
            self._log("=" * 30)
            return final_out

        # =========================================================================
        # Step 2: 瞬时响应 vs 泄露检测 (Oracle vs Full)
        # =========================================================================
        if self._is_significant_improvement(res_oracle, res_full):

            # 检测平凡泄露
            is_leaky, max_corr, leaky_u = self._check_linear_leakage(df_source)

            if is_leaky:
                # [情况 A]：是泄露 -> 记录前缀，并强制进入 Step 3 分析背景动力学
                leaky_cols_to_exclude = [leaky_u]
                conclusion_prefix = f"结论：平凡线性耦合 / 数据泄露 (Trivial Leakage)\n" \
                                    f"       原因: y 与 {leaky_u} 存在强线性关系 (Corr={max_corr:.6f})。\n" \
                                    f"       [除去瞬时耦合后的动力学背景]：\n       "
                execute_step3 = False
            else:
                # [情况 B]：不是泄露 -> 纯粹的瞬时响应 -> 结束
                conclusion = "结论：瞬时响应系统 (需已知未来u，且非简单线性关系)"
                execute_step3 = False
                need_horizon_check = False
        else:
            # [情况 C]：Oracle ≈ Full -> 历史信息足够 -> 进入 Step 3
            execute_step3 = True

        # =========================================================================
        # Step 3: 外部驱动与动力学分析 (Full vs Only-y vs Naive)
        # =========================================================================
        # 只有 [情况 A] 和 [情况 C] 会进入这里
        if execute_step3:
            if self._is_significant_improvement(res_full, res_only):
                need_horizon_check = True
                if self._is_significant_improvement(res_only, res_naive):
                    conclusion = "结论：混合驱动系统 (Mixed Dynamics)"
                else:
                    conclusion = "结论：强外力驱动系统 (External Driven)"
            else:
                # Full 没有显著优于 Only-y
                if res['Full']['RMSE'] > res['Only-y']['RMSE'] * 1.02:
                    # 如果是泄露情况，这里可能会有点尴尬，但依然值得报告
                    conclusion = "结论：u的历史数据质量差 / 噪声大 (Toxic Feature)"
                    # 如果是泄露，通常意味着 u_current 很好，但 u_history 很差（比如白噪声u）

                elif self._is_significant_improvement(res_only, res_naive):
                    # 强惯性分支
                    self._log("   [提示] 当前判定为强惯性，正在进行多尺度深潜探测...")
                    k,u_v = self.find_max_predictable_horizon(df_source, exclude_u_cols=leaky_cols_to_exclude)

                    if u_v:
                        if k > 5:
                            conclusion = f"结论：慢响应控制系统 (Slow Response, k={k})"
                        else:
                            is_transient, imp = self._check_transient_improvement(self.y_test_values, res_only,
                                                                                  res_full)
                            if is_transient:
                                conclusion = f"结论：隐性控制驱动 (Transient Control, +{imp:.1%})"
                                need_horizon_check = True

                            else :
                                conclusion = f"结论：慢响应控制系统 (Slow Response, k={k})"
                    else:
                        conclusion = "结论：强惯性系统 —— 仅用 y 即可"
                    if k > 5: need_horizon_check = False
                else:
                    conclusion = "结论：平稳滤波系统 (Steady State / Noise)"

        # =========================================================================
        # 补充: 最大步长探测
        # =========================================================================
        if need_horizon_check:
            k,u_v = self.find_max_predictable_horizon(df_source, exclude_u_cols=leaky_cols_to_exclude)

        final_output = conclusion_prefix + conclusion

        if 'k' in locals() and k > 1:
            final_output += f"\n   >>> [补充] 外部控制量 u 的最大有效预测步长: {k}"
            if k > 30:
                ds = int(round(k / 25))
                if ds < 1: ds = 1
                final_output += f"\n   >>> [建议] 降采样 {ds} 倍，折算后预测 {k // ds} 步。"

        # 在结论中追加 Wasserstein 信息
        final_output += remove_info
        final_output += wd_info_str

        self._log("\n" + "=" * 30)
        self._log(final_output)
        self._log("=" * 30)

        return final_output


# ==========================================
# 测试代码
# ==========================================
if __name__ == "__main__":
    # 读取数据
    # path = "C:/I/dataset/AOP/data/LPG加氢异构/LPG异构4-10.csv"
    # df = pd.read_csv(path)
    # # df = df.iloc[15000:55000]  # 去掉第一列时间戳
    # df_col = df.columns.tolist()
    # tags = {
    #     'y': ['y1'],  # 目标变量
    #     'u': ['x1', 'x2', 'x3']  # 控制变量
    # }
    # analyzer = PredictabilityAnalyzer(lag_y=60, lag_u=60, tags=tags, exp_dir='./results/LPGyigou04_y1_all/')

    path = "C:/I/dataset/AOP/氢化塔液位数据202506-12/氢化塔液位_202506_5s_宽表_正常.csv"
    df = pd.read_parquet(path)
    df_col = df.columns.tolist()
    tags = {
        'y': ['XA_FT_1513060.PV'],  # 目标变量
        'u': ['XA_FIC1500062.MV', 'XA_LIC1300002.MV', 'XA_FIC1300064.MV', 'XA_LT_1500001.PV', 'XA_SIC1513A80.MV',
              'XA_SIC1513B80.MV']  # 控制变量
        # 'u': ['XA_FIC1500062.MV']  # 控制变量

    }
    analyzer = PredictabilityAnalyzer_v1(lag_y=120, lag_u=120, tags=tags,
                                      exp_dir='/remotefile/PrivatePool/xiatianhao/results/qinghuata_1513060_all/')

    # path = "C:/I/dataset/SDWH_GW/df_S40_new5_v3.csv"
    # df = pd.read_csv(path)
    # tags = {
    #     'y': ['29PI_00001.PV'],  # 目标变量
    #     # 'u': ['23PI_11061.PV', 'FSL_P_weighted', '11PI_00101.PV', '13PI_15009.PV', '01PI_41106.PV', '12PI_09231.PV', 'a16PZT_19201.PV', '14PI_31518.PV', '29TI_00001.PV', '29FI_00010.PV', '23TI_11061.PV','23FI_11061.PV', 'FSL_T_weighted', 'FSL_F_weighted', '11TI_00101.PV', '11FI_00101.PV', '13TI_15009.PV', '13FI_15011.PV', '01TI_41101.PV','01FI_41102.PV', '12TI_09231.PV', '12FI_09231.PV', '16TI_19201.PV', '16FI_19201.PV', '14TI_31512.PV','14FI_31517.PV']  # 控制变量
    #     'u': ['23PI_11061.PV', 'FSL_P_weighted', '11PI_00101.PV', '13PI_15009.PV', '01PI_41106.PV', '12PI_09231.PV', 'a16PZT_19201.PV', '14PI_31518.PV', '29TI_00001.PV', '29FI_00010.PV']  # 控制变量
    # }
    # analyzer = PredictabilityAnalyzer(lag_y=32, lag_u=32, tags=tags)

    # path = "C:/I/dataset/AOP/液位预测氧气含量/Oxygen_feed.csv"
    # df = pd.read_csv(path)
    # tags = {
    #     'y': ['XA_AIHH1684090.PV'],  # 目标变量
    #     # 'u': ['XA_LT_1684001.PV','XA_FT_1685061.PV', 'XA_PIC1684020.MV', 'XA_PT_1684020.PV', 'XA_TT_1684040.PV', 'XA_FT_1655A60.PV', 'XA_FT_1655B60.PV']  # 控制变量
    #     'u': ['XA_LT_1684001.PV','XA_FT_1685061.PV', 'XA_PIC1684020.MV', 'XA_PT_1684020.PV', 'XA_TT_1684040.PV']  # 控制变量
    # }
    # # tags = {
    # #     'y': ['XA_LT_1684001.PV'],  # 目标变量
    # #     'u': ['XA_FT_1685061.PV', 'XA_PIC1684020.MV', 'XA_PT_1684020.PV', 'XA_TT_1684040.PV', 'XA_FT_1655A60.PV', 'XA_FT_1655B60.PV']  # 控制变量
    # #     # 'u': ['XA_LT_1684001.PV', 'XA_LT_1684002.PV','XA_FT_1685061.PV', 'XA_PIC1684020.MV', 'XA_PT_1684020.PV', 'XA_TT_1684040.PV']  # 控制变量
    # # }
    # # # ,'XA_FT_1685061.PV'
    # analyzer = PredictabilityAnalyzer(lag_y=32, lag_u=32, tags=tags, seg_col='tag', exp_dir='./results/Oxygen_feed')

    # path = "C:/I/dataset/GXHY/ori_all.csv"
    # df = pd.read_csv(path)
    # tags = {
    #     'y': ['133_AI_2101A'],  # 目标变量
    #     'u': ['133_FI_2101A', '133_PI_2101', '133_FI_2102A', '133_PI_2102', '133_FI_2105A', '133_FI_2106A', '133_FI_2104A']  # 控制变量
    #     }
    # analyzer = PredictabilityAnalyzer(lag_y=32, lag_u=32, tags=tags, seg_col='seg_id', exp_dir='./results/GXHY_ori_all')

    # # 多个控制变量测试
    # np.random.seed(42)
    # n = 100000
    # u1 = np.random.uniform(1, 3, n)  # 控制变量改为随机噪声
    # u2 = np.random.uniform(2, 5, n)  # 控制变量改为随机噪声
    # y = np.zeros(n)
    # for i in range(2, n):
    #     target = 0.83 * y[i-1] -0.12*y[i-2] + 0.13 * u1[i-5] + 0.05 * u2[i-8] if i >= 8 else 0
    #     # target = 0.13 * y[i-1] -0.05*y[i-2] + 0.4 * u1[i-8] + 1.6 * u2[i-15] if i >= 15 else 0
    #     y[i] = target

    # df = pd.DataFrame({'u1': u1, 'u2': u2, 'y': y})
    # df_col = df.columns.tolist()
    # tags = {
    #     'y': df_col[-1:],  # 假设最后一列是目标变量
    #     'u': df_col[:-1]  # 中间列是控制变量
    # }
    # analyzer = PredictabilityAnalyzer(lag_y=16, lag_u=16, tags=tags)

    analyzer.fit_predict(df)
    diag_str = analyzer.diagnose(df)
    print("\n" + "=" * 50)
    print(diag_str)
    print("=" * 50)