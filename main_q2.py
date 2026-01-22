import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

# === 注意：这里导入的是刚才新建的 features_q2 ===
import features_q2 as features 
import metrics

# ================= 配置区域 =================
DATA_PATH = 'station01_clean.csv'  # 您的数据文件名
DAY_START_HOUR = 7
DAY_END_HOUR = 19
# ===========================================

def main():
    print(">>> Step 1: 读取数据 (Question 2: 纯历史数据模式)...")
    try:
        df = pd.read_csv(DATA_PATH)
        df.rename(columns={'date_time': 'timestamp'}, inplace=True)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        
        # 自动推断容量
        global CAPACITY
        CAPACITY = df['power'].max()
        print(f"    装机容量设定为: {CAPACITY:.2f} MW")
        
    except FileNotFoundError:
        print(f"错误：找不到文件 {DATA_PATH}")
        return

    print(">>> Step 2: 特征工程 (已剔除 NWP 气象数据)...")
    X, y = features.make_features(df)
    print(f"    特征维度: {X.shape} (列数应该很少，因为没有天气数据)")

    print(">>> Step 3: 划分训练集与测试集 (严格遵守竞赛规则)...")
    months = X.index.month
    days = X.index.day
    days_in_month = X.index.days_in_month
    
    # 规则：第2、5、8、11个月的最后一周
    test_target_months = [2, 5, 8, 11]
    is_test_data = (np.isin(months, test_target_months)) & (days > (days_in_month - 7))
    
    X_train = X[~is_test_data]
    y_train = y[~is_test_data]
    X_test  = X[is_test_data]
    y_test  = y[is_test_data]

    print(f"    训练集: {X_train.shape}, 测试集: {X_test.shape}")

    print(">>> Step 4: 模型训练 (XGBoost)...")
    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=42,
        early_stopping_rounds=50,
        eval_metric='rmse'
    )
    
    model.fit(X_train, y_train, 
              eval_set=[(X_train, y_train), (X_test, y_test)],
              verbose=100)

    print(">>> Step 5: 预测与后处理...")
    y_pred = model.predict(X_test)
    y_pred = np.maximum(y_pred, 0) # 修正负值

    print(">>> Step 6: 模型评估 (仅白昼)...")
    test_hours = X_test.index.hour
    daytime_mask = (test_hours >= DAY_START_HOUR) & (test_hours <= DAY_END_HOUR)
    
    metrics.evaluation_score(y_test[daytime_mask].values, y_pred[daytime_mask], CAPACITY)

    print(">>> Step 7: 可视化结果...")
    plt.figure(figsize=(15, 5))
    plt.plot(y_test.values[:300], label='Actual', color='black')
    plt.plot(y_pred[:300], label='Predicted (No Weather Data)', color='blue', linestyle='--')
    plt.title('Question 2 Result: Historical Data Only')
    plt.legend()
    plt.grid(True)
    plt.show() # 如果不显示图，可以注释掉这行

    print(">>> Step 8: 生成比赛提交表格 (附件表2格式)...")
    # 构造提交表格
    submission = pd.DataFrame()
    
    # 预报时间：就是测试集的时间点
    submission['预报时间'] = y_test.index
    
    # 起报时间：日前预测通常指在前一天 00:00 进行预测，或者简单起见设为预报时间减去一定小时
    # 这里为了表格规整，我们假设起报时间是该日的 00:00 (根据题目样例调整)
    submission['起报时间'] = submission['预报时间'].dt.normalize() 
    
    submission['实际功率 (MW)'] = y_test.values
    submission['预测功率 (MW)'] = y_pred
    
    # 调整列顺序，符合人类阅读习惯
    cols = ['起报时间', '预报时间', '实际功率 (MW)', '预测功率 (MW)']
    submission = submission[cols]
    
    # 保存文件 (utf-8-sig 保证中文不乱码)
    output_filename = 'Question2_Prediction.csv'
    submission.to_csv(output_filename, index=False, encoding='utf-8-sig')
    print(f"    文件已保存为: {output_filename}")

if __name__ == "__main__":
    main()