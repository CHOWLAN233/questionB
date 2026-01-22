import pandas as pd
import numpy as np

def make_features(df):
    """
    输入: 清洗后的 DataFrame (必须包含 'power' 列，且索引为 datetime)
    输出: 包含丰富特征的 X (DataFrame) 和 标签 y (Series)
    """
    # 复制一份，避免修改原始数据
    data = df.copy()
    
    # -------------------------------------------------------
    # 技巧 1: 构造“历史回忆”特征 (Lag Features)
    # -------------------------------------------------------
    # 核心逻辑：预测明天的这个时候，参考价值最大的是“昨天的这个时候”
    # 15分钟一个点，一天 = 96 个点
    
    # Lag 1: 昨天同一时刻
    data['lag_1day'] = data['power'].shift(96 * 1)
    
    # Lag 2: 前天同一时刻 (防止昨天数据异常)
    data['lag_2day'] = data['power'].shift(96 * 2)
    
    # Lag 7: 上周同一时刻 (捕捉“周”的周期性，比如工作日/周末模式)
    data['lag_7day'] = data['power'].shift(96 * 7)
    
    # -------------------------------------------------------
    # 技巧 2: 构造“滑动窗口”统计特征 (Rolling Statistics)
    # -------------------------------------------------------
    # 看看过去 24 小时内的平均功率是多少？波动大吗？
    # 注意：这里我们要基于 lag_1day 来算，因为预测未来时，当天的实际值是未知的
    # 窗口设为 4 (过去1小时) 和 96 (过去24小时)
    data['rolling_mean_1d_4'] = data['lag_1day'].rolling(window=4).mean()
    data['rolling_std_1d_4']  = data['lag_1day'].rolling(window=4).std()
    
    # -------------------------------------------------------
    # 技巧 3: 时间周期性编码 (Cyclical Encoding)
    # -------------------------------------------------------
    # 将小时 (0-23) 和 分钟 (0-59) 映射到圆上
    # 这样模型就能理解 23点 和 0点 是紧挨着的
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
    # y 是我们要预测的目标
    y = data['power']
    
    # X 是特征，要把 'power' 这一列去掉（防止数据泄露，不能用答案去预测答案）
    X = data.drop(columns=['power'])
    
    # 还可以把不需要的原始 Nwp 列也 drop 掉（如果有的话），只保留构造的特征
    
    return X, y

# --- 单元测试 (Unit Test) ---
# 这是一个好习惯：写完函数立刻自测
if __name__ == "__main__":
    # 造一点假数据
    dates = pd.date_range(start='2023-01-01', periods=2000, freq='15T')
    dummy_df = pd.DataFrame({'power': np.random.rand(2000)*100}, index=dates)
    
    print("正在测试特征工厂...")
    try:
        X_test, y_test = make_features(dummy_df)
        print("测试成功！")
        print(f"原始形状: {dummy_df.shape}")
        print(f"特征形状: {X_test.shape}")
        print("前5行特征预览：")
        print(X_test.head())
    except Exception as e:
        print(f"测试失败: {e}")