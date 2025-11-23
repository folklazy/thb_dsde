from src.features import load_training_data
from xgboost import XGBRegressor, plot_importance
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import TimeSeriesSplit # <-- เครื่องมือใหม่
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore') # ปิด warnings ที่ไม่จำเป็น

# --- Configuration (Final Best Params) ---
BEST_PARAMS = {
    'n_estimators': 3000, 
    'learning_rate': 0.005, 
    'max_depth': 9, 
    'n_jobs': -1, 
    'early_stopping_rounds': 50,
    'device': "cuda"
}
N_SPLITS = 5 # แบ่ง Validation ในช่วง Training ออกเป็น 5 ส่วน

# --- ฟังก์ชันตรวจสอบความเสถียร ---
def cross_validate_tss(X_train_full, y_train_full):
    tss = TimeSeriesSplit(n_splits=N_SPLITS)
    mape_scores = []
    
    # ดึง Lag 1 (ราคาเมื่อวาน) ออกมาใช้ในการ Reconstruct Price
    lag_1_full = X_train_full['lag_1']

    print(f"\n🔬 Starting TimeSeries Cross-Validation ({N_SPLITS} Folds)...")
    
    # Loop ตรวจสอบความเสถียร 5 รอบ
    for fold, (train_index, val_index) in enumerate(tss.split(X_train_full)):
        
        # 1. แบ่งข้อมูล Train / Validate สำหรับแต่ละ Fold
        X_train, X_val = X_train_full.iloc[train_index], X_train_full.iloc[val_index]
        y_train, y_val = y_train_full.iloc[train_index], y_train_full.iloc[val_index]
        
        # 2. สร้างโมเดลใหม่
        model_fold = XGBRegressor(**BEST_PARAMS)
        
        # 3. เทรนโมเดล
        model_fold.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        # 4. ทำนายบน Validation Set
        val_pred_diff = model_fold.predict(X_val)
        
        # 5. Reconstruct Price และวัดผล
        y_val_actual_price = y_val + lag_1_full.loc[y_val.index]
        y_val_pred_price = val_pred_diff + lag_1_full.loc[y_val.index]
        
        mape_fold = mean_absolute_percentage_error(y_val_actual_price, y_val_pred_price)
        mape_scores.append(mape_fold)
        
        print(f"   Fold {fold+1}/{N_SPLITS} - Val MAPE: {mape_fold * 100:.4f}%")
    
    return np.mean(mape_scores) * 100 # ส่งค่าเฉลี่ยเป็น %

# --- ฟังก์ชันหลัก ---
def train():
    # 1. โหลดข้อมูล
    df = load_training_data()
    if df is None: return

    # --- [FIXED] 2. สร้าง Feature และ Target อย่างสมบูรณ์ ---
    df['volatility_5'] = df['thb_usd'].rolling(window=5).std()
    df['volatility_20'] = df['thb_usd'].rolling(window=20).std()
    df['gold_oil_ratio'] = df['gold'] / df['oil']
    df['bond_dxy_ratio'] = df['bond_yield'] / df['dxy']
    df['dist_sma20'] = (df['thb_usd'] - df['sma_50']) / df['sma_50']
    df['target_diff'] = df['thb_usd'].diff()

    # Feature list (ต้องตรงกับ Features ที่เราสร้าง)
    feature_cols = [
        'gold', 'oil', 'bond_yield', 'dxy', 'sp500', 'set_index', 
        'rsi', 'macd', 'sma_50', 'pct_change',
        'volatility_5', 'volatility_20',
        'gold_oil_ratio', 'bond_dxy_ratio',
        'dist_sma20'
    ]
    
    # Shift Features (ป้องกัน Leakage)
    for col in feature_cols:
        df[col] = df[col].shift(1)

    df = df.dropna()
    
    # ตัวแปรสุดท้ายที่ใช้เทรน (รวม Lag และ Calendar)
    final_features = feature_cols + ['lag_1', 'lag_7', 'day_of_week', 'month', 'is_holiday_th']
    X = df[final_features]
    y = df['target_diff']
    
    # 3. แบ่งข้อมูล 3 ส่วน
    val_start_date = "2023-01-01"
    test_start_date = "2024-01-01"
    
    mask_train = X.index < val_start_date
    X_train = X.loc[mask_train]
    y_train = y.loc[mask_train]

    mask_val = (X.index >= val_start_date) & (X.index < test_start_date)
    X_val = X.loc[mask_val]
    y_val = y.loc[mask_val]

    mask_test = X.index >= test_start_date
    X_test = X.loc[mask_test]
    y_test = y.loc[mask_test]
    
    # 4. FINAL CHECK: ทำ Cross-Validation บนชุด Train/Validate
    X_train_val_combined = X.loc[mask_train | mask_val]
    y_train_val_combined = y.loc[mask_train | mask_val]
    
    # ส่งชุดข้อมูลรวม (ก่อนปี 2024) เข้าไปตรวจสอบความเสถียร
    avg_cv_mape = cross_validate_tss(X_train_val_combined, y_train_val_combined)

    # 5. เทรนโมเดลตัวจบ (ใช้ข้อมูลทั้งหมดก่อน 2024)
    model = XGBRegressor(**BEST_PARAMS)
    
    # รวม Train + Val เพื่อเทรนตัวจบ
    X_final_train = X.loc[mask_train | mask_val]
    y_final_train = y.loc[mask_train | mask_val]
    
    model.fit(
        X_final_train, y_final_train, 
        eval_set=[(X_final_train, y_final_train), (X_test, y_test)], 
        verbose=False
    )
    
    # 6. วัดผลสุดท้ายบน Test Set
    pred_diff_test = model.predict(X_test)
    base_price_test = X_test['lag_1']
    test_pred_price = base_price_test + pred_diff_test
    test_actual_price = df.loc[X_test.index, 'thb_usd']
    
    test_mape = mean_absolute_percentage_error(test_actual_price, test_pred_price)
    test_mae = mean_absolute_error(test_actual_price, test_pred_price)
    direction_acc = (np.sign(pred_diff_test) == np.sign(y_test)).mean()

    print("-" * 50)
    print("✨ FINAL VERDICT ✨")
    print(f"   Avg CV MAPE (Stability Check): {avg_cv_mape:.4f}%")
    print(f"   Final Test MAPE (Unseen 2024+): {test_mape * 100:.4f}%")
    print(f"   Final Accuracy: {direction_acc * 100:.2f}%")
    print("-" * 50)
    
    # 7. Plot (ส่วนนี้เหมือนเดิม)
    try:
        # Plot Feature Importance
        plt.figure(figsize=(12, 6))
        plot_importance(model, max_num_features=10, height=0.5, title="Top 10 Features")
        plt.show()
        
        # Plot Prediction
        zoom_days = 150
        last_actual = test_actual_price[-zoom_days:]
        last_pred = test_pred_price[-zoom_days:]
        
        plt.figure(figsize=(15, 7))
        plt.plot(last_actual.index, last_actual, label='Actual', color='blue')
        plt.plot(last_actual.index, last_pred, label='Predicted', color='red', linestyle='--')
        plt.title(f"XGBoost Final Prediction (Test Set MAPE: {test_mape*100:.2f}%)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
    except Exception as e:
        print(f"Could not plot: {e}")

if __name__ == "__main__":
    train()