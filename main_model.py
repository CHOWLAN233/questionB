import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

# 引入你自己写的模块
import features
import metrics

# ================= 配置区域 (一定要修改这里) =================
# 1. 数据文件路径 (队友洗好的数据)
DATA_PATH = 'station01_clean.csv' 

# 2. 光伏电站装机容量 (用于计算归一化误差，查看题目描述或附件)
# 如果不知道，可以暂时设为训练集的最大功率值


# 3. 定义“白昼”时段 (用于评估，只统计白天误差 )
# 简单起见，这里假设 7:00 - 19:00 是白天
DAY_START_HOUR = 7
DAY_END_HOUR = 19
# ==========================================================

def main():
    print(">>> Step 1: 读取数据...")
    try:
        df = pd.read_csv(DATA_PATH)
        df.rename(columns = {'date_time': 'timestamp'}, inplace=True)

        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)

        global CAPACITY 
        CAPACITY = df['power'].max()
        print(f"    自动推断装机容量 (Max Power): {CAPACITY:.2f} MW")
    except FileNotFoundError:
        print(f"错误：找不到文件 {DATA_PATH}。请先用 features.py 里的假数据测试。")
        return

    print(f"    数据加载成功，形状: {df.shape}")

    print(">>> Step 2: 特征工程 (调用 features.py)...")
    # 调用你刚才写的 features.py
    X, y = features.make_features(df)
    print(f"    特征构造完成。特征维度: {X.shape}")

    print(">>> Step 3: 划分训练集与测试集 (严格遵守竞赛规则)...")
    # 规则：第2、5、8、11个月的最后一周(7天)作为测试集 
    # 其余作为训练集
    
    # 获取索引中的月份和每月的总天数
    months = X.index.month
    days = X.index.day
    days_in_month = X.index.days_in_month
    
    # 定义测试集月份
    test_target_months = [2, 5, 8, 11]
    
    # 构建掩码 (Mask): 月份匹配 且 日期属于最后7天
    # 逻辑：当前日期 > (本月总天数 - 7)
    is_test_data = (np.isin(months, test_target_months)) & (days > (days_in_month - 7))
    
    X_train = X[~is_test_data]
    y_train = y[~is_test_data]
    X_test  = X[is_test_data]
    y_test  = y[is_test_data]

    print(f"    训练集大小: {X_train.shape[0]}")
    print(f"    测试集大小: {X_test.shape[0]} (预期应为 4 * 7 * 96 = 2688 左右)")

    print(">>> Step 4: 模型训练 (XGBoost)...")
    # 初始化模型 (参数调整到这里)
    model = xgb.XGBRegressor(
        n_estimators=500,       # 树的数量
        learning_rate=0.05,     # 学习率
        max_depth=6,            # 树的深度
        subsample=0.8,          # 防止过拟合
        colsample_bytree=0.8,   # 防止过拟合
        n_jobs=-1,              # 并行计算
        random_state=42,
        # === 新增下面这两行 ===
        early_stopping_rounds=50, # 早停策略
        eval_metric='rmse'        # 评估指标
    )
    
    model.fit(X_train, y_train, 
              eval_set=[(X_train, y_train), (X_test, y_test)],
              verbose=100) # 每100轮打印一次进度

    print(">>> Step 5: 预测与后处理...")
    y_pred = model.predict(X_test)
    
    # 物理约束修正：光伏功率不可能为负数
    y_pred = np.maximum(y_pred, 0)
    
    # 物理约束修正：如果该时刻理论辐照度为0(晚上)，强制预测为0
    # (可选优化：如果你有辐照度数据，可以加这一步；如果没有，XGBoost通常能学到晚上为0)
    
    print(">>> Step 6: 模型评估 (调用 metrics.py)...")
    
    # 筛选“白昼”数据进行评估 
    # 从测试集中提取小时
    test_hours = X_test.index.hour
    daytime_mask = (test_hours >= DAY_START_HOUR) & (test_hours <= DAY_END_HOUR)
    
    # 只取白天的真实值和预测值
    y_test_day = y_test[daytime_mask]
    y_pred_day = y_pred[daytime_mask]
    
    # 调用评分函数 (注意：传入装机容量)
    metrics.evaluation_score(y_test_day.values, y_pred_day, CAPACITY)

    print(">>> Step 7: 可视化结果...")
    # 画出测试集中前 300 个点的对比图
    plt.figure(figsize=(15, 5))
    plt.plot(y_test.values[:300], label='Actual Power', color='black')
    plt.plot(y_pred[:300], label='Predicted Power', color='red', linestyle='--')
    plt.title('Prediction vs Actual (First 3 Days of Test Set)')
    plt.legend()
    plt.grid(True)
    plt.show()

    # 输出特征重要性 (看看哪个特征最重要)
    xgb.plot_importance(model, max_num_features=10)
    plt.show()

if __name__ == "__main__":
    main()