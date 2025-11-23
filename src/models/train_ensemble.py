import pandas as pd
import numpy as np
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer, QuantileLoss
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data.encoders import NaNLabelEncoder
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
import matplotlib.pyplot as plt
import ta

from src.features import load_training_data

# --- Config ---
CUTOFF_DATE = "2024-01-01"
# TFT Config
MAX_ENCODER_LENGTH = 60
MAX_PREDICTION_LENGTH = 1
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 0.005

def get_data():
    # โหลดและเตรียมข้อมูล (ใช้สูตร Advanced Features)
    df = load_training_data()
    if df is None: return None

    # Feature Engineering
    df['volatility_5'] = df['thb_usd'].rolling(window=5).std()
    df['gold_oil_ratio'] = df['gold'] / df['oil']
    df['bond_dxy_ratio'] = df['bond_yield'] / df['dxy']
    sma_50 = ta.trend.sma_indicator(df['thb_usd'], window=50)
    df['dist_sma20'] = (df['thb_usd'] - sma_50) / sma_50
    
    # Target: Diff
    df['target_diff'] = df['thb_usd'].diff()
    
    # Shift Features (ป้องกัน Leakage)
    features_to_shift = [
        "gold", "oil", "bond_yield", "dxy", "sp500", "set_index",
        "rsi", "macd", "pct_change", "sma_50", 
        "volatility_5", "gold_oil_ratio", "bond_dxy_ratio", "dist_sma20"
    ]
    
    for col in features_to_shift:
        df[col] = df[col].shift(1)

    df = df.dropna().reset_index()
    
    # TFT Requirements
    df['time_idx'] = (df['record_date'] - df['record_date'].min()).dt.days
    df['group_id'] = 'THB_USD'
    df['month'] = df['month'].astype(str)
    df['day_of_week'] = df['day_of_week'].astype(str)
    df['is_holiday_th'] = df['is_holiday_th'].astype(str)
    
    return df, features_to_shift

def train_xgboost(df, features):
    print("\n🚀 Training Model 1: XGBoost...")
    
    # เตรียมข้อมูลสำหรับ XGBoost
    cols = features + ['lag_1', 'lag_7', 'day_of_week', 'month', 'is_holiday_th']
    # แปลง type ให้ xgboost เข้าใจ (วันหยุด/เดือน เป็นตัวเลขหรือ category ก็ได้ แต่ xgboost ชอบตัวเลขมากกว่า)
    # แต่ใน df เราแปลงเป็น str เพื่อ TFT ไปแล้ว เราต้องแปลงกลับหรือใช้ astype('category')
    X = df[cols].copy()
    for c in ['day_of_week', 'month', 'is_holiday_th']:
        X[c] = X[c].astype('category')
        
    y = df['target_diff']
    
    # Split
    train_mask = df['record_date'] < CUTOFF_DATE
    test_mask = df['record_date'] >= CUTOFF_DATE
    
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    
    # Train
    model = XGBRegressor(
        n_estimators=1000, learning_rate=0.01, max_depth=6,
        subsample=0.7, colsample_bytree=0.8,
        n_jobs=-1, early_stopping_rounds=50,
        enable_categorical=True # ให้รองรับ category
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    # Predict
    preds = model.predict(X_test)
    
    # Return ผลลัพธ์พร้อม time_idx เพื่อไป merge
    result = df.loc[test_mask, ['time_idx', 'record_date', 'thb_usd', 'target_diff']].copy()
    result['pred_xgb'] = preds
    return result

def train_tft(df, features):
    print("\n🚀 Training Model 2: TFT...")
    
    cutoff_idx = df[df['record_date'] >= CUTOFF_DATE].iloc[0]['time_idx']
    training_cutoff = cutoff_idx - MAX_PREDICTION_LENGTH
    
    training = TimeSeriesDataSet(
        df[lambda x: x.time_idx <= training_cutoff],
        time_idx="time_idx",
        target="target_diff",
        group_ids=["group_id"],
        min_encoder_length=MAX_ENCODER_LENGTH // 2,
        max_encoder_length=MAX_ENCODER_LENGTH,
        min_prediction_length=1,
        max_prediction_length=MAX_PREDICTION_LENGTH,
        allow_missing_timesteps=True,
        time_varying_unknown_reals=["target_diff"] + features,
        time_varying_known_categoricals=["month", "day_of_week", "is_holiday_th"],
        categorical_encoders={
            "month": NaNLabelEncoder(add_nan=True),
            "day_of_week": NaNLabelEncoder(add_nan=True),
            "is_holiday_th": NaNLabelEncoder(add_nan=True),
        },
        target_normalizer=GroupNormalizer(groups=["group_id"], transformation=None),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training, df, predict=False, stop_randomization=True,
        min_prediction_idx=training_cutoff + 1
    )
    
    train_dl = training.to_dataloader(train=True, batch_size=BATCH_SIZE, num_workers=0)
    val_dl = validation.to_dataloader(train=False, batch_size=BATCH_SIZE*10, num_workers=0)

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=LEARNING_RATE,
        hidden_size=64,
        attention_head_size=4,
        dropout=0.3,
        hidden_continuous_size=16,
        output_size=7,
        loss=QuantileLoss(),
        log_interval=10,
        reduce_on_plateau_patience=4,
    )

    trainer = pl.Trainer(
        max_epochs=EPOCHS,
        accelerator="gpu", devices=1,
        enable_model_summary=False,
        gradient_clip_val=0.1,
        callbacks=[EarlyStopping(monitor="val_loss", patience=10)],
        logger=False # ปิด log เพื่อความเร็ว
    )
    trainer.fit(tft, train_dl, val_dl)
    
    best_model_path = trainer.checkpoint_callback.best_model_path
    best_tft = TemporalFusionTransformer.load_from_checkpoint(best_model_path)
    
    raw_predictions = best_tft.predict(val_dl, mode="raw", return_x=True)
    pred_diff = raw_predictions.output.prediction[:, 0, 3]
    time_idx_actual = raw_predictions.x['decoder_time_idx'][:, 0].cpu().numpy()
    
    result = pd.DataFrame({'time_idx': time_idx_actual, 'pred_tft': pred_diff.cpu().numpy()})
    return result

def run_ensemble():
    # 1. เตรียมข้อมูล
    df, features = get_data()
    if df is None: return

    # 2. เทรนแยกกัน
    res_xgb = train_xgboost(df, features)
    res_tft = train_tft(df, features)
    
    # 3. รวมร่าง (Ensemble)
    # Merge ด้วย time_idx
    final = pd.merge(res_xgb, res_tft, on='time_idx', how='inner')
    
    print("\n⚖️ Calculating Ensemble Results...")
    
    # สูตรผสม: (XGB * 0.4) + (TFT * 0.6)
    # เราให้ TFT เยอะกว่านิดหน่อยเพราะมันจัดการ Time Series ได้ดีกว่า
    final['pred_diff_ensemble'] = (final['pred_xgb'] * 0.4) + (final['pred_tft'] * 0.6)
    
    # Reconstruct Price (แปลงส่วนต่างกลับเป็นราคาจริง)
    # Price(t) = Price(t-1) + Diff
    # Price(t-1) คือ thb_usd(t) - target_diff(t)
    final['prev_price'] = final['thb_usd'] - final['target_diff']
    
    final['pred_price_xgb'] = final['prev_price'] + final['pred_xgb']
    final['pred_price_tft'] = final['prev_price'] + final['pred_tft']
    final['pred_price_ens'] = final['prev_price'] + final['pred_diff_ensemble']
    
    # Calculate Metrics
    y_true = final['thb_usd']
    
    def print_metrics(name, y_pred, pred_diff):
        mae = mean_absolute_error(y_true, y_pred)
        mape = mean_absolute_percentage_error(y_true, y_pred)
        
        # Direction Accuracy (ไม่นับ 0)
        nonzero = pred_diff != 0
        if nonzero.sum() > 0:
            da = (np.sign(final.loc[nonzero, 'target_diff']) == np.sign(pred_diff[nonzero])).mean()
        else: da = 0
        
        print(f"   [{name}] MAPE: {mape*100:.2f}% | MAE: {mae:.4f} | Dir Acc: {da*100:.2f}%")

    print("-" * 50)
    print_metrics("XGBoost ", final['pred_price_xgb'], final['pred_xgb'])
    print_metrics("TFT     ", final['pred_price_tft'], final['pred_tft'])
    print("-" * 50)
    print_metrics("ENSEMBLE", final['pred_price_ens'], final['pred_diff_ensemble'])
    print("-" * 50)
    
    # Plot
    try:
        zoom = 100
        plt.figure(figsize=(15, 8))
        plt.plot(final['record_date'][-zoom:], y_true[-zoom:], label='Actual', color='black', linewidth=2)
        # plt.plot(final['record_date'][-zoom:], final['pred_price_xgb'][-zoom:], label='XGB', color='green', alpha=0.5, linestyle=':')
        # plt.plot(final['record_date'][-zoom:], final['pred_price_tft'][-zoom:], label='TFT', color='blue', alpha=0.5, linestyle=':')
        plt.plot(final['record_date'][-zoom:], final['pred_price_ens'][-zoom:], label='Ensemble (Hybrid)', color='red', linewidth=2, linestyle='--')
        
        plt.title("Ensemble Prediction (XGBoost + TFT)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('ensemble_result.png')
        print("📸 Ensemble Graph saved to: ensemble_result.png")
    except Exception as e:
        print(e)

if __name__ == "__main__":
    run_ensemble()