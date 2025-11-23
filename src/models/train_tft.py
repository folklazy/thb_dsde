from src.features import load_training_data
from xgboost import XGBRegressor, plot_importance
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer, QuantileLoss
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data.encoders import NaNLabelEncoder
import ta

# --- Config (Deep Tuning) ---
MAX_ENCODER_LENGTH = 120
MAX_PREDICTION_LENGTH = 1
BATCH_SIZE = 128
EPOCHS = 50
LEARNING_RATE = 0.001

def train():
    # 1. โหลดข้อมูล
    df = load_training_data()
    if df is None: return

    print("⚙️ Engineering Advanced Features...")

    # --- Feature Engineering ---
    df['volatility_5'] = df['thb_usd'].rolling(window=5).std()
    df['volatility_20'] = df['thb_usd'].rolling(window=20).std()
    df['gold_oil_ratio'] = df['gold'] / df['oil']
    df['bond_dxy_ratio'] = df['bond_yield'] / df['dxy']
    sma_50 = ta.trend.sma_indicator(df['thb_usd'], window=50)
    df['dist_sma20'] = (df['thb_usd'] - sma_50) / sma_50
    
    df['target_diff'] = df['thb_usd'].diff()
    
    features_to_shift = [
        "gold", "oil", "bond_yield", "dxy", "sp500", "set_index",
        "rsi", "volatility_5", "volatility_20", 
        "gold_oil_ratio", "bond_dxy_ratio", "dist_sma20"
    ]
    
    features_to_shift = [c for c in features_to_shift if c in df.columns]
    
    print("🔧 Shifting features...")
    for col in features_to_shift:
        df[col] = df[col].shift(1)

    df = df.dropna().reset_index()
    
    df['time_idx'] = (df['record_date'] - df['record_date'].min()).dt.days
    df['group_id'] = 'THB_USD'
    df['month'] = df['month'].astype(str)
    df['day_of_week'] = df['day_of_week'].astype(str)
    df['is_holiday_th'] = df['is_holiday_th'].astype(str)
    
    # --- แบ่งข้อมูล 3 ส่วน ---
    val_start_idx = df[df['record_date'] >= "2023-01-01"].iloc[0]['time_idx']
    test_start_idx = df[df['record_date'] >= "2024-01-01"].iloc[0]['time_idx']
    
    training_cutoff = val_start_idx - 1
    validation_cutoff = test_start_idx - 1

    print("-" * 50)
    print(f"📌 Split Info:")
    print(f"   Train Cutoff Idx : {training_cutoff} (Until 2022)")
    print(f"   Val Cutoff Idx   : {validation_cutoff} (2023)")
    print(f"   Test Start Idx   : {test_start_idx} (2024+)")
    print("-" * 50)

    # 2.1 Training Set
    training = TimeSeriesDataSet(
        df[lambda x: x.time_idx <= training_cutoff],
        time_idx="time_idx",
        target="target_diff",
        group_ids=["group_id"],
        min_encoder_length=60,
        max_encoder_length=MAX_ENCODER_LENGTH,
        min_prediction_length=1,
        max_prediction_length=MAX_PREDICTION_LENGTH,
        allow_missing_timesteps=True,
        time_varying_unknown_reals=["target_diff"] + features_to_shift,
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

    # 2.2 Validation Set (2023)
    validation = TimeSeriesDataSet.from_dataset(
        training, 
        df[lambda x: x.time_idx <= validation_cutoff], 
        predict=False, stop_randomization=True,
        min_prediction_idx=training_cutoff + 1
    )
    
    # 2.3 Test Set (2024+)
    testing = TimeSeriesDataSet.from_dataset(
        training, 
        df, 
        predict=False, stop_randomization=True,
        min_prediction_idx=validation_cutoff + 1
    )
    
    train_dl = training.to_dataloader(train=True, batch_size=BATCH_SIZE, num_workers=0)
    val_dl = validation.to_dataloader(train=False, batch_size=BATCH_SIZE*10, num_workers=0)
    test_dl = testing.to_dataloader(train=False, batch_size=BATCH_SIZE*10, num_workers=0)

    # 3. Model
    print("🧠 Building TFT Model (3-Way Split)...")
    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=LEARNING_RATE,
        hidden_size=48,         
        attention_head_size=4,
        dropout=0.45,           
        hidden_continuous_size=16,
        optimizer="adam",
        weight_decay=1e-3,
        output_size=7,
        loss=QuantileLoss(),
        log_interval=10,
        reduce_on_plateau_patience=5,
    )

    # 4. Train
    print(f"🚀 Training TFT on GPU ({EPOCHS} Epochs)...")
    trainer = pl.Trainer(
        max_epochs=EPOCHS,
        accelerator="gpu",
        devices=1,
        enable_model_summary=True,
        gradient_clip_val=0.1,
        callbacks=[
            LearningRateMonitor(), 
            EarlyStopping(monitor="val_loss", patience=15, min_delta=1e-5) 
        ],
        logger=True
    )
    
    trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)

    # 5. Evaluate & Check Overfitting
    best_model_path = trainer.checkpoint_callback.best_model_path
    print(f"🏆 Loading Best Model: {best_model_path}")
    best_tft = TemporalFusionTransformer.load_from_checkpoint(best_model_path)
    
    # Helper Function
    def calculate_metrics(dataloader):
        raw_preds = best_tft.predict(dataloader, mode="raw", return_x=True)
        pred_diff = raw_preds.output.prediction[:, 0, 3]
        time_idx = raw_preds.x['decoder_time_idx'][:, 0].cpu().numpy()
        
        res = pd.DataFrame({'time_idx': time_idx, 'pred_diff': pred_diff.cpu().numpy()})
        final = pd.merge(res, df, on='time_idx', how='left')
        
        final['prev_price'] = final['thb_usd'] - final['target_diff']
        final['pred_price'] = final['prev_price'] + final['pred_diff']
        
        mape = mean_absolute_percentage_error(final['thb_usd'], final['pred_price'])
        return mape, final

    print("\n🔍 Checking for Overfitting...")
    
    # A. Train Score
    train_eval_ds = TimeSeriesDataSet.from_dataset(
        training, df[lambda x: x.time_idx <= training_cutoff], 
        predict=False, stop_randomization=True
    )
    train_eval_dl = train_eval_ds.to_dataloader(train=False, batch_size=BATCH_SIZE*10, num_workers=0)
    train_mape, train_final = calculate_metrics(train_eval_dl)

    # B. Validation Score (2023)
    val_mape, val_final = calculate_metrics(val_dl)

    # C. Test Score (2024+)
    test_mape, test_final = calculate_metrics(test_dl)

    print("-" * 50)
    print(f"🏆 Overfitting Check Results:")
    print(f"   Train MAPE: {train_mape * 100:.4f}%")
    print(f"   Val   MAPE: {val_mape * 100:.4f}%")
    print(f"   Test  MAPE: {test_mape * 100:.4f}%")
    
    gap = test_mape - train_mape
    print(f"   Gap (Train vs Test): {gap * 100:.4f}%")
    
    if train_mape < (test_mape / 2):
        print("⚠️  Warning: Gap สูงเกิน -> มีแนวโน้ม Overfitting")
    else:
        print("✅ Status: Good Fit")
        
    # Final Metrics
    final = test_final
    threshold = 0.005 
    meaningful_change = (final['target_diff'].abs() > threshold) & (final['pred_diff'].abs() > threshold)
    if meaningful_change.sum() > 0:
        dir_acc = (np.sign(final.loc[meaningful_change, 'target_diff']) == np.sign(final.loc[meaningful_change, 'pred_diff'])).mean()
    else: dir_acc = 0.0
    
    raw_dir_acc = (np.sign(final['target_diff']) == np.sign(final['pred_diff'])).mean()
    mae = mean_absolute_error(final['thb_usd'], final['pred_price'])
    
    print("-" * 50)
    print(f"🎯 TFT Final Performance (Test Set 2024+):")
    print(f"   Raw Accuracy: {raw_dir_acc * 100:.2f}%")
    print(f"   Significant Move Accuracy (>0.005): {dir_acc * 100:.2f}%")
    print(f"   Error (MAE): {mae:.4f} THB")
    print("-" * 50)
    
    try:
        # Plotting Logic
        plt.figure(figsize=(18, 8))
        
        # 1. Actual Price (เส้นจริง)
        plt.plot(df['record_date'], df['thb_usd'], label='Actual Price', color='black', alpha=0.3, linewidth=1)
        
        # 2. Train Prediction (สีเขียว)
        plt.plot(train_final['record_date'], train_final['pred_price'], label='Train (Learn)', color='green', alpha=0.8, linewidth=1)
        
        # 3. Validation Prediction (สีส้ม)
        plt.plot(val_final['record_date'], val_final['pred_price'], label='Validation (Tune)', color='orange', alpha=0.9, linewidth=1.5)
        
        # 4. Test Prediction (สีแดง)
        plt.plot(test_final['record_date'], test_final['pred_price'], label='Test (Exam)', color='red', alpha=0.9, linewidth=1.5)
        
        # เส้นแบ่งช่วง
        train_end_date = train_final['record_date'].max()
        val_end_date = val_final['record_date'].max()
        
        plt.axvline(train_end_date, color='gray', linestyle='--', label='Train End')
        plt.axvline(val_end_date, color='gray', linestyle='--', label='Val End')
        
        # [FIXED] ใช้ตัวแปรที่ถูกต้อง
        plt.title(f"TFT Model Performance (Test Acc: {raw_dir_acc*100:.2f}%, MAPE: {test_mape*100:.2f}%)")
        plt.xlabel("Date")
        plt.ylabel("THB/USD")
        plt.legend(loc='upper left')
        plt.grid(True, alpha=0.3)
        
        print("📊 Displaying Full Prediction Graph... (Close window to finish)")
        plt.show() 
        
        # Importance
        raw_predictions = best_tft.predict(test_dl, mode="raw", return_x=True)
        interpretation = best_tft.interpret_output(raw_predictions.output, reduction="sum")
        best_tft.plot_interpretation(interpretation)
        
        print("📊 Displaying Importance Graph... (Close window to finish)")
        plt.show()
        
    except Exception as e:
        print(f"Could not plot: {e}")

if __name__ == "__main__":
    train()