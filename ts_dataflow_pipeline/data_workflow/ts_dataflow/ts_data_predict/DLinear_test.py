import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


# ==========================================
# 1. DLinear 模型定义 (保持不变)
# ==========================================
class MovingAvg(nn.Module):
    def __init__(self, kernel_size, stride):
        super(MovingAvg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, self.kernel_size // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        return x


class DLinear(nn.Module):
    def __init__(self, seq_len, pred_len):
        super(DLinear, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.decomposition = MovingAvg(kernel_size=25, stride=1)
        self.Linear_Trend = nn.Linear(self.seq_len, self.pred_len)
        self.Linear_Seasonal = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x):
        trend_init = self.decomposition(x)
        seasonal_init = x - trend_init
        trend_output = self.Linear_Trend(trend_init.squeeze(-1))
        seasonal_output = self.Linear_Seasonal(seasonal_init.squeeze(-1))
        return (trend_output + seasonal_output).unsqueeze(-1)


# ==========================================
# 2. 适配 DataFrame 的 Dataset
# ==========================================
class DFColumnDataset(Dataset):
    def __init__(self, data_array, seq_len, pred_len, stride=128):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.data = data_array.flatten()
        # 预先计算合法的起始索引
        self.indices = np.arange(0, len(self.data) - seq_len - pred_len + 1, stride)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        start = self.indices[index]
        x = self.data[start: start + self.seq_len]
        y = self.data[start + self.seq_len: start + self.seq_len + self.pred_len]
        return torch.FloatTensor(x).unsqueeze(-1), torch.FloatTensor(y).unsqueeze(-1)


# ==========================================
# 3. 核心执行逻辑
# ==========================================
def run_pipeline(df, target_column, seq_len=2048, pred_len=128, epochs=3):
    # --- A. 数据清洗与准备 ---
    print(f"正在处理列: {target_column} ...")
    series = df[target_column].ffill().bfill().values.reshape(-1, 1)  # 填充空值

    # 时序切分 (前80%训练, 后20%测试)
    train_split = int(len(series) * 0.8)
    train_raw = series[:train_split]
    test_raw = series[train_split:]

    # 归一化
    scaler = StandardScaler()
    train_norm = scaler.fit_transform(train_raw)
    test_norm = scaler.transform(test_raw)

    # 加载器 (针对60w数据，增加stride以防过拟合和计算过慢)
    train_loader = DataLoader(DFColumnDataset(train_norm, seq_len, pred_len, stride=256),
                              batch_size=64, shuffle=True)
    test_loader = DataLoader(DFColumnDataset(test_norm, seq_len, pred_len, stride=512),
                             batch_size=64, shuffle=False)

    # --- B. 初始化模型与优化器 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DLinear(seq_len, pred_len).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    # --- C. 训练循环 ---
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Epoch [{epoch + 1}/{epochs}] 平均 Loss: {epoch_loss / len(train_loader):.6f}")

    # --- D. 可视化与 Naive 对比 ---
    model.eval()
    # 随机取一组测试数据进行展示
    x_batch, y_batch = next(iter(test_loader))
    with torch.no_grad():
        preds = model(x_batch.to(device)).cpu().numpy()
        trues = y_batch.numpy()
        history = x_batch.numpy()

    plt.figure(figsize=(15, 10))
    for i in range(2):  # 展示前两个样本
        plt.subplot(2, 1, i + 1)

        # 反归一化还原物理量
        h_orig = scaler.inverse_transform(history[i])
        t_orig = scaler.inverse_transform(trues[i])
        p_orig = scaler.inverse_transform(preds[i])

        # Naive 预测: 未来 = 历史最后一点
        n_orig = np.full(pred_len, h_orig[-1])

        # 指标计算
        mlp_mse = np.mean((p_orig - t_orig) ** 2)
        naive_mse = np.mean((n_orig - t_orig) ** 2)
        skill_score = 1 - (mlp_mse / (naive_mse + 1e-9))

        # 绘图
        plt.plot(np.arange(seq_len), h_orig, label='History', color='#1f77b4', alpha=0.6)
        plt.plot(np.arange(seq_len, seq_len + pred_len), t_orig, label='Ground Truth', color='green', lw=1.5)
        plt.plot(np.arange(seq_len, seq_len + pred_len), p_orig, label='DLinear Predict', color='red', lw=2)
        plt.plot(np.arange(seq_len, seq_len + pred_len), n_orig, label='Naive Baseline', color='orange', linestyle='--',
                 lw=2)

        plt.axvline(x=seq_len, color='black', alpha=0.3)
        plt.title(f"Column: {target_column} | Skill Score: {skill_score:.4f} (越大越好)")
        plt.legend()
        plt.grid(alpha=0.2)

    plt.tight_layout()
    plt.show()

# ==========================================
# 使用说明：
# 假设你的 DataFrame 变量名叫 my_df，你想分析的列是 'TAG_001'
# ==========================================
# run_pipeline(my_df, 'TAG_001', seq_len=2048, pred_len=128)