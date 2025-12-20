import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from xgboost import XGBRegressor, plot_importance
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from src.de.utils.gcp_connector import PROJECT_ID, DATASET_ID

warnings.filterwarnings('ignore')

# --- Config ---
SEED = 42
VAL_START_DATE = "2023-01-01"
TEST_START_DATE = "2024-01-01"

BEST_PARAMS = {
    'n_estimators': 3000, 
    'learning_rate': 0.005, 
    'max_depth': 9, 
    'min_child_weight': 1,
    'subsample': 0.8, 
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1, 
    'reg_lambda': 1.0, 
    'n_jobs': -1, 
    'early_stopping_rounds': 50,
    'device': "cuda",         # แก้เป็น "cpu" ถ้าไม่มีการ์ดจอแยก
    'enable_categorical': True,
    'random_state': SEED,
    'seed': SEED
}

def load_data():
    print("📥 Loading XGBoost Data...")
    table_id = f"{PROJECT_ID}.{DATASET_ID}.fx_gold_model_features"
    query = f"SELECT * FROM `{table_id}` ORDER BY record_date ASC"
    try:
        df = pd.read_gbq(query, project_id=PROJECT_ID)
        df['record_date'] = pd.to_datetime(df['record_date'])
        df = df.set_index('record_date')
        return df
    except Exception as e:
        print(f"Error: {e}")
        return None

def calculate_metrics(model, X, y_true_price, y_lag1):
    pred_diff = model.predict(X)
    pred_price = y_lag1 + pred_diff
    
    mape = mean_absolute_percentage_error(y_true_price, pred_price)
    mae = mean_absolute_error(y_true_price, pred_price)
    
    actual_diff = y_true_price - y_lag1
    nonzero = (actual_diff != 0) & (pred_diff != 0)
    acc = (np.sign(actual_diff[nonzero]) == np.sign(pred_diff[nonzero])).mean() if nonzero.sum() > 0 else 0.0
        
    return mape, mae, acc, pred_price

def train_xgboost():
    df = load_data()
    if df is None: return

    # Features
    features = [
        'gold', 'oil', 'bond_yield', 'dxy', 'sp500', 'set_index', 
        'rsi', 'macd', 'pct_change', 'volatility_5', 'volatility_20',
        'gold_oil_ratio', 'bond_dxy_ratio', 'dist_sma20',
        'lag_1', 'lag_7', 'day_of_week', 'month', 'is_holiday_th'
    ]
    features = [c for c in features if c in df.columns]
    
    # Casting Category
    for c in ['day_of_week', 'month', 'is_holiday_th']:
        if c in df.columns: df[c] = df[c].astype('category')

    X = df[features]
    y = df['target_diff']
    
    # Split
    mask_train = X.index < VAL_START_DATE
    mask_val = (X.index >= VAL_START_DATE) & (X.index < TEST_START_DATE)
    mask_test = X.index >= TEST_START_DATE
    
    X_train, y_train = X.loc[mask_train], y.loc[mask_train]
    X_val, y_val = X.loc[mask_val], y.loc[mask_val]
    X_test, y_test = X.loc[mask_test], y.loc[mask_test]
    
    print(f"🚀 Training XGBoost...")
    model = XGBRegressor(**BEST_PARAMS)
    model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)], verbose=False)
    
    # Evaluate
    train_mape, train_mae, train_acc, _ = calculate_metrics(model, X_train, X_train['lag_1']+y_train, X_train['lag_1'])
    val_mape, val_mae, val_acc, _ = calculate_metrics(model, X_val, X_val['lag_1']+y_val, X_val['lag_1'])
    test_mape, test_mae, test_acc, test_pred = calculate_metrics(model, X_test, X_test['lag_1']+y_test, X_test['lag_1'])
    
    # --- Report Table ---
    print("\n" + "="*55)
    print("📊 XGBOOST PERFORMANCE SUMMARY")
    print("="*55)
    print(f"{'Set':<10} | {'MAE (THB)':<10} | {'MAPE (%)':<10} | {'Accuracy (%)':<10}")
    print("-" * 55)
    print(f"{'Train':<10} | {train_mae:<10.4f} | {train_mape*100:<10.4f} | {train_acc*100:.2f}")
    print(f"{'Val':<10}   | {val_mae:<10.4f} | {val_mape*100:<10.4f} | {val_acc*100:.2f}")
    print(f"{'Test':<10}  | {test_mae:<10.4f} | {test_mape*100:<10.4f} | {test_acc*100:.2f}")
    print("-" * 55)
    
    # --- Plot 1: Feature Importance ---
    plt.figure(figsize=(10, 8))
    # 'gain' คือค่าที่บอกว่า feature นี้ช่วยลด Error ได้มากแค่ไหน (คุณภาพ)
    # 'weight' คือจำนวนครั้งที่ถูกใช้ (ปริมาณ) -> แนะนำใช้ 'gain' หรือ 'total_gain'
    plot_importance(model, max_num_features=15, height=0.5, importance_type='gain', title="XGBoost Feature Importance (Gain)", show_values=False)
    plt.tight_layout()
    plt.show()

    # --- Plot 2: Prediction ---
    y_true_test = X_test['lag_1'] + y_test
    plt.figure(figsize=(15, 6))
    plt.plot(y_true_test.index, y_true_test, label='Actual', color='black', alpha=0.6)
    plt.plot(y_true_test.index, test_pred, label='XGBoost', color='blue', alpha=0.8, linestyle='--')
    plt.title(f"XGBoost Test Result | MAE: {test_mae:.4f} THB")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    train_xgboost()