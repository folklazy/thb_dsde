import pandas as pd
import numpy as np
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer, QuantileLoss
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data.encoders import NaNLabelEncoder
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
import matplotlib.pyplot as plt
import ta
import warnings

# [FIXED] ใช้ Connector ของ GCP
from src.de.utils.gcp_connector import PROJECT_ID, DATASET_ID

warnings.filterwarnings("ignore")

# --- Config (Deep Tuning) ---
MAX_ENCODER_LENGTH = 120
MAX_PREDICTION_LENGTH = 1
BATCH_SIZE = 128
EPOCHS = 50
LEARNING_RATE = 0.001

# --- 1. Load Data from BigQuery ---
def load_gold_data_from_bq():
    print("📥 Loading data from BigQuery (Gold Layer)...")
    table_id = f"{PROJECT_ID}.{DATASET_ID}.fx_gold_model_features"
    query = f"SELECT * FROM `{table_id}` ORDER BY record_date ASC"
    
    try:
        df = pd.read_gbq(query, project_id=PROJECT_ID)
        df['record_date'] = pd.to_datetime(df['record_date'])
        
        # Clean Duplicates (เผื่อไว้)
        df = df.drop_duplicates(subset=['record_date'], keep='last')
        
        # TFT ไม่ต้อง set index เป็น record_date แต่ต้องมี column นี้อยู่
        return df
    except Exception as e:
        print(f"❌ Error loading BigQuery data: {e}")
        return None

def train():
    # 1. Load Data
    df = load_gold_data_from_bq()
    if df is None: return

    # --- 2. Prepare Data ---
    # เลือก Feature
    feature_cols = [
        'gold', 'oil', 'bond_yield', 'dxy', 'sp500', 'set_index', 
        'rsi', 'macd', 'pct_change',
        'volatility_5', 'volatility_20',
        'gold_oil_ratio', 'bond_dxy_ratio', 'dist_sma20',
        'lag_1', 'lag_7'
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]

    # TFT Setup
    df = df.reset_index() if 'record_date' not in df.columns else df
    df['time_idx'] = (df['record_date'] - df['record_date'].min()).dt.days
    df['group_id'] = 'THB_USD'
    
    # Convert Categories
    cat_cols = ['month', 'day_of_week', 'is_holiday_th']
    for c in cat_cols:
        if c in df.columns: df[c] = df[c].astype(str)
        
    # --- 3. Split Data ---
    val_start_idx = df[df['record_date'] >= "2023-01-01"].iloc[0]['time_idx']
    test_start_idx = df[df['record_date'] >= "2024-01-01"].iloc[0]['time_idx']
    
    training_cutoff = val_start_idx - 1
    validation_cutoff = test_start_idx - 1

    print("-" * 50)
    print(f"📌 Split Info: Train End={training_cutoff}, Val End={validation_cutoff}")
    print("-" * 50)

    # --- 4. Create Datasets ---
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
        
        time_varying_unknown_reals=["target_diff"] + feature_cols,
        time_varying_known_categoricals=cat_cols,
        
        categorical_encoders={c: NaNLabelEncoder(add_nan=True) for c in cat_cols},
        target_normalizer=GroupNormalizer(groups=["group_id"], transformation=None),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training, 
        df[lambda x: x.time_idx <= validation_cutoff], 
        predict=False, stop_randomization=True,
        min_prediction_idx=training_cutoff + 1
    )
    
    testing = TimeSeriesDataSet.from_dataset(
        training, 
        df, 
        predict=False, stop_randomization=True,
        min_prediction_idx=validation_cutoff + 1
    )
    
    train_dl = training.to_dataloader(train=True, batch_size=BATCH_SIZE, num_workers=0)
    val_dl = validation.to_dataloader(train=False, batch_size=BATCH_SIZE*10, num_workers=0)
    test_dl = testing.to_dataloader(train=False, batch_size=BATCH_SIZE*10, num_workers=0)

    # --- 5. Model Setup ---
    print("🧠 Building TFT Model...")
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

    # --- 6. Train ---
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Training TFT on {accelerator.upper()} ({EPOCHS} Epochs)...")
    
    trainer = pl.Trainer(
        max_epochs=EPOCHS,
        accelerator=accelerator, devices=1,
        enable_model_summary=True,
        gradient_clip_val=0.1,
        callbacks=[
            LearningRateMonitor(), 
            EarlyStopping(monitor="val_loss", patience=15, min_delta=1e-5) 
        ],
        logger=True
    )
    trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)

    # --- 7. Evaluate ---
    best_model_path = trainer.checkpoint_callback.best_model_path
    print(f"🏆 Loading Best Model: {best_model_path}")
    best_tft = TemporalFusionTransformer.load_from_checkpoint(best_model_path)
    
    def calculate_metrics(dataloader):
        # Predict (return_x=True เพื่อเอา time_idx)
        raw_preds = best_tft.predict(dataloader, mode="raw", return_x=True)
        # ใช้ Quantile 0.5 (Median) เป็นตัวแทนการทำนาย
        pred_diff = raw_preds.output.prediction[:, 0, 3].cpu().numpy() 
        time_idx = raw_preds.x['decoder_time_idx'][:, 0].cpu().numpy()
        
        # Merge กับข้อมูลจริง
        res = pd.DataFrame({'time_idx': time_idx, 'pred_diff': pred_diff})
        # ดึง lag_1 และ target_diff กลับมา
        final = pd.merge(res, df[['time_idx', 'lag_1', 'target_diff', 'record_date']], on='time_idx', how='left')
        
        # คำนวณ Price กลับมา
        final['pred_price'] = final['lag_1'] + final['pred_diff']
        final['actual_price'] = final['lag_1'] + final['target_diff']
        
        # Drop NaN (เผื่อมีช่วงรอยต่อข้อมูลที่หายไป)
        final = final.dropna()

        # Metrics
        mape = mean_absolute_percentage_error(final['actual_price'], final['pred_price'])
        mae = mean_absolute_error(final['actual_price'], final['pred_price'])
        
        # Accuracy (ทิศทาง)
        actual_d = final['target_diff']
        pred_d = final['pred_diff']
        nonzero = (actual_d != 0) & (pred_d != 0)
        
        if nonzero.sum() > 0:
            acc = (np.sign(actual_d[nonzero]) == np.sign(pred_d[nonzero])).mean()
        else:
            acc = 0.0
            
        return mape, mae, acc, final

    print("\n🔍 Calculating Metrics...")
    # สร้าง DataLoader สำหรับ Train แบบไม่ shuffle เพื่อวัดผล
    train_eval_dl = training.to_dataloader(train=False, batch_size=BATCH_SIZE*10, num_workers=0)
    
    train_mape, train_mae, train_acc, _ = calculate_metrics(train_eval_dl)
    val_mape, val_mae, val_acc, _ = calculate_metrics(val_dl)
    test_mape, test_mae, test_acc, test_final = calculate_metrics(test_dl)

    # --- Report Table ---
    print("\n" + "="*55)
    print("📊 TFT MODEL PERFORMANCE SUMMARY")
    print("="*55)
    print(f"{'Set':<10} | {'MAE (THB)':<10} | {'MAPE (%)':<10} | {'Accuracy (%)':<10}")
    print("-" * 55)
    print(f"{'Train':<10} | {train_mae:<10.4f} | {train_mape*100:<10.4f} | {train_acc*100:.2f}")
    print(f"{'Val':<10}   | {val_mae:<10.4f} | {val_mape*100:<10.4f} | {val_acc*100:.2f}")
    print(f"{'Test':<10}  | {test_mae:<10.4f} | {test_mape*100:<10.4f} | {test_acc*100:.2f}")
    print("-" * 55)

    # Overfitting Analysis
    gap = test_mape - train_mape
    print(f"🔍 Analysis:")
    print(f"   Gap (Test-Train): {gap*100:.4f}%")
    if gap > 0.2:
        print("   Status: ⚠️ Possible Overfitting")
    else:
        print("   Status: ✅ Good Fit")
    print("="*55)
    
    try:
        # Plot
        zoom = 150
        plt.figure(figsize=(15, 7))
        plt.plot(test_final['record_date'][-zoom:], test_final['actual_price'][-zoom:], label='Actual', color='black', alpha=0.5)
        plt.plot(test_final['record_date'][-zoom:], test_final['pred_price'][-zoom:], label='TFT Predicted', color='red', alpha=0.9, linestyle='--')
        plt.title(f"TFT Prediction (Cloud Data) | Test Acc: {test_acc*100:.2f}% | MAE: {test_mae:.4f}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        # Importance
        raw_predictions = best_tft.predict(test_dl, mode="raw", return_x=True)
        interpretation = best_tft.interpret_output(raw_predictions.output, reduction="sum")
        best_tft.plot_interpretation(interpretation)
        plt.show()
    except Exception as e:
        print(f"Plot Error: {e}")

if __name__ == "__main__":
    train()