import pandas as pd
import numpy as np

def make_features(df):
    """
    【问题2专用版】
    只使用历史功率数据，不使用 NWP 气象数据。
    """
    # 复制一份，避免修改原始数据
    data = df.copy()
    
    # -------------------------------------------------------
    # 1. 强制剔除气象数据 (NWP) - 这是问题2的核心要求
    # -------------------------------------------------------
    # 找到所有以 'nwp_' 开头的列并删除
    nwp_cols = [c for c in data.columns if c.startswith('nwp_')]
    data.drop(columns=nwp_cols, inplace=True)
    # print(f"已剔除气象特征: {nwp_cols}") # 调试用
    
    # -------------------------------------------------------
    # 2. 构造“历史回忆”特征 (Lag Features)
    # -------------------------------------------------------
    # 既然不能看天气预报，那就只能看“昨天这个时候发了多少电”
    
    # Lag 1: 昨天同一时刻
    data['lag_1day'] = data['power'].shift(96 * 1)
    
    # Lag 2: 前天同一时刻
    data['lag_2day'] = data['power'].shift(96 * 2)
    
    # Lag 7: 上周同一时刻 (捕捉周循环)
    data['lag_7day'] = data['power'].shift(96 * 7)
    
    # -------------------------------------------------------
    # 3. 构造滑动窗口统计特征
    # -------------------------------------------------------
    # 基于昨天的序列计算均值和方差
    data['rolling_mean_1d_4'] = data['lag_1day'].rolling(window=4).mean()
    data['rolling_std_1d_4']  = data['lag_1day'].rolling(window=4).std()
    
    # -------------------------------------------------------
    # 4. 时间周期性编码 (这是允许的，因为时间不是外部气象数据)
    # -------------------------------------------------------
    data['hour_sin'] = np.sin(2 * np.pi * data.index.hour / 24)
    data['hour_cos'] = np.cos(2 * np.pi * data.index.hour / 24)
    data['month_sin'] = np.sin(2 * np.pi * data.index.month / 12)
    data['month_cos'] = np.cos(2 * np.pi * data.index.month / 12)
    
    # -------------------------------------------------------
    # 数据清洗
    # -------------------------------------------------------
    # 因为 shift 操作，前7天的数据会产生 NaN，必须丢弃
    data.dropna(inplace=True)
    
    # 准备输出
    y = data['power']
    
    # X 是特征，要把 'power' 这一列去掉（防止数据泄露）
    X = data.drop(columns=['power'])
    
    return X, y