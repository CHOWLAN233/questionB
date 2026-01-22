import numpy as np
import pandas as pd

def evaluation_score(y_true, y_pred, capacity):
    """
    y_true: 实际功率 (numpy array)
    y_pred: 预测功率 (numpy array)
    capacity: 开机容量/装机容量 (float 或 numpy array)
    注意：输入的数据应仅包含“白昼”时段
    """
    # 防止分母为0（虽然白昼通常不为0，但为了稳健）
    epsilon = 1e-6 
    
    # 归一化偏差向量 (关键：附件1要求除以 Ci)
    diff_norm = (y_true - y_pred) / (capacity + epsilon)
    
    # 1. RMSE (均方根误差)
    E_rmse = np.sqrt(np.mean(diff_norm ** 2))
    
    # 2. MAE (平均绝对误差)
    E_mae = np.mean(np.abs(diff_norm))
    
    # 3. R (相关系数)
    # 附件公式是 Pearson 相关系数
    if np.std(y_pred) < epsilon: # 防止预测值为常数导致除零
        r = 0
    else:
        r = np.corrcoef(y_true, y_pred)[0, 1]
    
    # 4. 准确率
    # 附件公式：(1 - E_rmse) * 100%
    accuracy = (1 - E_rmse) * 100
    
    print(f"--- 评估结果 ---")
    print(f"RMSE (归一化): {E_rmse:.4f}")
    print(f"MAE  (归一化): {E_mae:.4f}")
    print(f"相关系数 R:   {r:.4f}")
    print(f"准确率:       {accuracy:.2f}%")
    
    return E_rmse, accuracy

# --- 测试环节 (这是你现在要做的) ---
if __name__ == "__main__":
# 自己造一点假数据测试一下代码有没有跑通
    fake_true = np.array([10, 20, 30, 40, 50])
    fake_pred = np.array([12, 18, 33, 38, 55])
    cap = 100 # 假设装机容量是 100MW

    print("正在测试评分函数...")
    evaluation_score(fake_true, fake_pred, cap)