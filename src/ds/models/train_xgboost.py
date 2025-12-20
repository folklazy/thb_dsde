import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from xgboost import XGBRegressor, plot_importance
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import TimeSeriesSplit  # <--- เพิ่มตัวนี้
from src.de.utils.gcp_connector import PROJECT_ID, DATASET_ID

warnings.filterwarnings('ignore')

# --- Config ---
SEED = 42
N_SPLITS = 5  # แบ่งทดสอบ 5 รอบ (Walk-Forward)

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

def train_xgboost_walk_forward():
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
    
    # --- 🔄 Walk-Forward Validation Logic ---
    print(f"🚀 Starting Walk-Forward Validation ({N_SPLITS} splits)...")
    
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    
    metrics_history = []
    fold = 1
    
    # สร้าง list ไว้เก็บผลการทำนายทั้งหมดเพื่อมาพล็อตกราฟต่อกัน
    all_y_true = []
    all_y_pred = []
    all_dates = []

    best_iterations = [] # เก็บจำนวนรอบที่ดีที่สุดของแต่ละ Fold

    for train_index, test_index in tscv.split(X):
        # Split Data
        X_train_full, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train_full, y_test = y.iloc[train_index], y.iloc[test_index]
        
        # --- FIX LEAKAGE: Split Train into Train & Validation ---
        # ใช้ 10-20% ท้ายของ Train Set เป็น Validation Set สำหรับ Early Stopping
        val_size = int(len(X_train_full) * 0.15) 
        if val_size < 1: val_size = 1
        
        X_train = X_train_full.iloc[:-val_size]
        y_train = y_train_full.iloc[:-val_size]
        
        X_val = X_train_full.iloc[-val_size:]
        y_val = y_train_full.iloc[-val_size:]

        # Train Model (สร้างใหม่ทุกรอบเพื่อไม่ให้จำค่าเดิม)
        # ปรับ device อัตโนมัติ
        run_device = "cuda" if BEST_PARAMS.get('device') == 'cuda' and try_check_gpu() else "cpu"
        current_params = BEST_PARAMS.copy()
        current_params['device'] = run_device

        model = XGBRegressor(**current_params)
        
        # ใช้ X_val ที่แบ่งออกมาจาก Train เป็นตัววัด Early Stopping (ไม่เห็น X_test)
        eval_set = [(X_train, y_train), (X_val, y_val)]
        model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
        
        if model.best_iteration is not None:
            best_iterations.append(model.best_iteration)
        
        # Evaluate
        # Note: เราใช้ X_test (ที่เป็นอนาคตของรอบนั้นๆ) มาวัดผล
        mape, mae, acc, pred_price = calculate_metrics(
            model, X_test, 
            X_test['lag_1'] + y_test, 
            X_test['lag_1']
        )
        
        print(f"   🔹 Fold {fold}/{N_SPLITS} | Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)} | MAE: {mae:.4f} | Acc: {acc*100:.1f}%")
        
        metrics_history.append({'fold': fold, 'mae': mae, 'mape': mape, 'acc': acc})
        
        # เก็บผลลัพธ์ไว้พล็อตกราฟรวม
        all_y_true.extend((X_test['lag_1'] + y_test).values)
        all_y_pred.extend(pred_price)
        all_dates.extend(X_test.index)
        
        fold += 1

    # --- 📊 Summary Report ---
    avg_mae = np.mean([m['mae'] for m in metrics_history])
    avg_mape = np.mean([m['mape'] for m in metrics_history])
    avg_acc = np.mean([m['acc'] for m in metrics_history])

    print("\n" + "="*55)
    print("📊 WALK-FORWARD VALIDATION SUMMARY")
    print("="*55)
    print(f"Avg MAE  : {avg_mae:.4f} THB")
    print(f"Avg MAPE : {avg_mape*100:.4f} %")
    print(f"Avg Acc  : {avg_acc*100:.2f} %")
    print("-" * 55)

    # --- Plot 1: Walk-Forward Predictions ---
    # กราฟนี้จะแสดงผลการทำนาย "เสมือนจริง" ว่าถ้าโมเดลรันต่อเนื่องมาเรื่อยๆ จะแม่นแค่ไหน
    
    plt.figure(figsize=(15, 6))
    plt.plot(all_dates, all_y_true, label='Actual Price', color='black', alpha=0.6)
    plt.plot(all_dates, all_y_pred, label='Walk-Forward Prediction', color='blue', alpha=0.8, linestyle='--')
    plt.title(f"Walk-Forward Validation Result (Aggregated) | Avg MAE: {avg_mae:.4f}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    # --- 🏆 Final Production Model ---
    print("\n📦 Training Final Model on ALL DATA for Production...")
    
    # หาค่าเฉลี่ย Best Iteration จากที่ทำ Cross-Validation มา
    if best_iterations:
        avg_best_iter = int(np.mean(best_iterations))
        print(f"ℹ️  Optimal n_estimators from CV: {avg_best_iter} (Avg of {best_iterations})")
    else:
        avg_best_iter = BEST_PARAMS['n_estimators']
        print(f"⚠️  No best_iteration found. Using default: {avg_best_iter}")

    # สำหรับ Final Model เราไม่มี Validation Set ในอนาคต ดังนั้นต้องปิด Early Stopping
    # หรือใช้ค่าเฉลี่ย best_iteration จาก CV ก็ได้ แต่ง่ายสุดคือ Train เต็มโดยไม่ใช้ Early Stopping
    final_params = BEST_PARAMS.copy()
    if 'early_stopping_rounds' in final_params:
        del final_params['early_stopping_rounds'] # ลบออกเพราะไม่มี eval_set
    
    # Update n_estimators to avoid overfitting
    final_params['n_estimators'] = avg_best_iter
    
    run_device = "cuda" if BEST_PARAMS.get('device') == 'cuda' and try_check_gpu() else "cpu"
    final_params['device'] = run_device

    final_model = XGBRegressor(**final_params)
    final_model.fit(X, y, verbose=False)
    
    # Save Feature Importance from Final Model
    plt.figure(figsize=(10, 8))
    plot_importance(final_model, max_num_features=15, height=0.5, importance_type='gain', title="Final Model Feature Importance (Gain)", show_values=False)
    plt.tight_layout()
    plt.show()
    
    # Return model object (เผื่อเอาไป save เป็นไฟล์)
    return final_model

def try_check_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False

if __name__ == "__main__":
    model = train_xgboost_walk_forward()
    # model.save_model("xgboost_fx_model.json") # เปิดบรรทัดนี้ถ้าต้องการบันทึกไฟล์โมเดลไปใช้ต่อ
    print(f"\n✅ Training Completed! (Model not saved)")