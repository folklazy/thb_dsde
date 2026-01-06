import pandas as pd
import numpy as np
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer, QuantileLoss
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data.encoders import NaNLabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import matplotlib.pyplot as plt
import warnings
from datetime import timedelta
import pandas_gbq 
import sys
import os
from google.oauth2 import service_account 

# Import Config
sys.path.append('/opt/airflow/plugins')
from src.de.utils.gcp_connector import PROJECT_ID, DATASET_ID

warnings.filterwarnings("ignore")

# --- 🎯 REPRODUCIBILITY ---
pl.seed_everything(42)

# --- 🔑 AUTHENTICATION (The Explicit Fix) ---
KEY_PATH = '/opt/airflow/gcp_key.json' 
print(f"🔑 Loading credentials from: {KEY_PATH}")

if os.path.exists(KEY_PATH):
    credentials = service_account.Credentials.from_service_account_file(KEY_PATH)
elif os.path.exists('gcp_key.json'):
    # Fallback for Local Run
    print(f"🏠 Found local key: gcp_key.json")
    credentials = service_account.Credentials.from_service_account_file('gcp_key.json')
else:
    # Fallback (เผื่อรันในเครื่องตัวเองที่ setup gcloud แล้ว)
    print(f"⚠️ Key not found at {KEY_PATH} or ./gcp_key.json, using default auth")
    credentials = None

# --- Config ---
MAX_ENCODER_LENGTH = 120
MAX_PREDICTION_LENGTH = 1
BATCH_SIZE = 128
EPOCHS = 50 
LEARNING_RATE = 0.001

def load_gold_data_from_bq():
    print("📥 Loading data from BigQuery (Gold Layer)...")
    table_id = f"{PROJECT_ID}.{DATASET_ID}.fx_gold_model_features"
    query = f"SELECT * FROM `{table_id}` ORDER BY record_date ASC"
    
    try:
        # ใช้ Explicit Credentials
        df = pd.read_gbq(query, project_id=PROJECT_ID, credentials=credentials)
        df['record_date'] = pd.to_datetime(df['record_date'])
        return df.drop_duplicates(subset=['record_date'], keep='last')
    except Exception as e:
        print(f"❌ Error loading BigQuery data: {e}")
        raise e

def train():
    # 1. Load Data
    df = load_gold_data_from_bq()
    if df is None: return

    # --- 2. Prepare Data ---
    feature_cols = ['gold', 'oil', 'bond_yield', 'dxy', 'sp500', 'set_index', 
                    'rsi', 'macd', 'pct_change', 'volatility_5', 'volatility_20',
                    'gold_oil_ratio', 'bond_dxy_ratio', 'dist_sma20', 'lag_1', 'lag_7']
    feature_cols = [c for c in feature_cols if c in df.columns]

    df = df.reset_index(drop=True)
    df['time_idx'] = (df['record_date'] - df['record_date'].min()).dt.days
    df['group_id'] = 'THB_USD'
    
    cat_cols = ['is_holiday_th'] if 'is_holiday_th' in df.columns else []
    for c in cat_cols: df[c] = df[c].astype(str)

    # --- 3. Walk-Forward Validation (หา Best Epoch) ---
    n_splits = 3
    tscv = TimeSeriesSplit(n_splits=n_splits)
    time_indices = df['time_idx'].unique()
    time_indices.sort()
    
    best_epochs = []
    fold_metrics = []
    print(f"🚀 Starting Walk-Forward Validation ({n_splits} Splits)...")

    for fold, (train_idx, test_idx) in enumerate(tscv.split(time_indices)):
        train_times = time_indices[train_idx]
        training_cutoff = train_times.max()
        
        # Create Dataset for this Fold
        training = TimeSeriesDataSet(
            df[lambda x: x.time_idx <= training_cutoff],
            time_idx="time_idx",
            target="target_diff",
            group_ids=["group_id"],
            min_encoder_length=60,
            max_encoder_length=MAX_ENCODER_LENGTH,
            min_prediction_length=1,
            max_prediction_length=MAX_PREDICTION_LENGTH,
            allow_missing_timesteps=True, # ✅ ใส่แล้ว
            time_varying_unknown_reals=["target_diff"] + feature_cols,
            time_varying_known_categoricals=cat_cols,
            categorical_encoders={c: NaNLabelEncoder(add_nan=True) for c in cat_cols},
            target_normalizer=GroupNormalizer(groups=["group_id"], transformation=None),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
        )
        
        validation = TimeSeriesDataSet.from_dataset(training, df, predict=True, stop_randomization=True)
        train_dl = training.to_dataloader(train=True, batch_size=BATCH_SIZE, num_workers=0)
        val_dl = validation.to_dataloader(train=False, batch_size=BATCH_SIZE*10, num_workers=0)

        tft = TemporalFusionTransformer.from_dataset(
            training,
            learning_rate=LEARNING_RATE,
            hidden_size=32, attention_head_size=4, dropout=0.3, hidden_continuous_size=16,
            output_size=7, loss=QuantileLoss(),
        )

        trainer = pl.Trainer(
            max_epochs=EPOCHS,
            accelerator="auto", # ✅ Auto-detect GPU/CPU
            devices=1,
            enable_model_summary=False,
            gradient_clip_val=0.1, logger=False,
            callbacks=[EarlyStopping(monitor="val_loss", patience=5)]
        )
        trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)
        
        # --- Evaluate Best Model for this Fold ---
        best_epochs.append(trainer.current_epoch)
        
        results = trainer.model.predict(val_dl, return_y=True)
        
        # Robust Unpacking (Handle NamedTuple vs Tuple)
        if hasattr(results, 'output') and hasattr(results, 'y'):
            predictions = results.output
            actuals = results.y
        elif isinstance(results, (tuple, list)):
            predictions = results[0]
            actuals = results[-1]
        else:
             predictions = results
             actuals = torch.zeros_like(predictions)

        # Handle nested tuple in actuals
        if isinstance(actuals, (tuple, list)):
            actuals = actuals[0]

        # Convert to Numpy (with CUDA support)
        # Note: predict() often returns denormalized values by default.
        
        actuals_np = actuals.cpu().numpy().flatten()
        preds_np = predictions.cpu().numpy().flatten()
        
        mae = mean_absolute_error(actuals_np, preds_np)
        rmse = np.sqrt(mean_squared_error(actuals_np, preds_np))
        mape = mean_absolute_percentage_error(actuals_np, preds_np)
        r2 = r2_score(actuals_np, preds_np)
        da = np.mean(np.sign(actuals_np) == np.sign(preds_np))
        
        fold_metrics.append({'mae': mae, 'rmse': rmse, 'mape': mape, 'r2': r2})

        print(f"   📊 [Fold {fold+1}] Best Epoch: {trainer.current_epoch}")
        print(f"      ├── MAE : {mae:.4f}")
        print(f"      ├── RMSE: {rmse:.4f}")
        print(f"      ├── MAPE: {mape:.2%}")
        print(f"      └── R²  : {r2:.4f}")
        print("-" * 60)

    avg_best_epoch = int(np.mean(best_epochs))
    
    # --- Summary Performance ---
    avg_mae = np.mean([m['mae'] for m in fold_metrics])
    avg_rmse = np.mean([m['rmse'] for m in fold_metrics])
    avg_mape = np.mean([m['mape'] for m in fold_metrics])
    avg_r2 = np.mean([m['r2'] for m in fold_metrics])

    print("\n🏆 Cross-Validation Performance Summary:")
    print("=" * 45)
    print(f"  🔹 Avg MAE : {avg_mae:.4f}")
    print(f"  🔹 Avg RMSE: {avg_rmse:.4f}")
    print(f"  🔹 Avg MAPE: {avg_mape:.2%}")
    print(f"  🔹 Avg R²  : {avg_r2:.4f}")
    print(f"  🔹 Est. Epochs: {avg_best_epoch}")
    print("=" * 45)

    # --- 4. Final Training (All Data) ---
    print(f"\n📦 Training Final Model on ALL DATA (Epochs={avg_best_epoch})...")
    
    final_training = TimeSeriesDataSet(
        df,
        time_idx="time_idx",
        target="target_diff",
        group_ids=["group_id"],
        min_encoder_length=60,
        max_encoder_length=MAX_ENCODER_LENGTH,
        min_prediction_length=1,
        max_prediction_length=MAX_PREDICTION_LENGTH,
        allow_missing_timesteps=True, # ✅ ใส่แล้ว
        time_varying_unknown_reals=["target_diff"] + feature_cols,
        time_varying_known_categoricals=cat_cols,
        categorical_encoders={c: NaNLabelEncoder(add_nan=True) for c in cat_cols},
        target_normalizer=GroupNormalizer(groups=["group_id"], transformation=None),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )
    
    final_dl = final_training.to_dataloader(train=True, batch_size=BATCH_SIZE, num_workers=0)
    
    final_tft = TemporalFusionTransformer.from_dataset(
        final_training,
        learning_rate=LEARNING_RATE,
        hidden_size=48, attention_head_size=4, dropout=0.3, hidden_continuous_size=16,
        output_size=7, loss=QuantileLoss(),
    )
    
    final_trainer = pl.Trainer(
        max_epochs=avg_best_epoch,
        accelerator="auto", # ✅ Auto-detect
        devices=1,
        enable_model_summary=True,
        gradient_clip_val=0.1, logger=False
    )
    final_trainer.fit(final_tft, train_dataloaders=final_dl)
    print("✅ Final Training Completed!")

    # --- 5. Prediction & Upload (เพิ่มส่วนนี้ให้ครับ ไม่งั้นข้อมูลไม่ขึ้น Dashboard) ---
    print("\n🔮 Generating Forecast for Tomorrow...")
    
    # Predict วันถัดไป
    last_time_idx = df['time_idx'].max()
    encoder_data = df[df['time_idx'] > (last_time_idx - MAX_ENCODER_LENGTH * 2)]
    
    # [FIX] Use mode="prediction" to get denormalized values automatically
    # return_x=True is not compatible with mode="prediction" in some versions, 
    # but we just need the value here.
    prediction_result = final_tft.predict(encoder_data, mode="prediction", return_x=False)
    
    # Prediction result is usually a tensor of shape [batch, prediction_length]
    # We take the last one (latest data)
    predicted_diff = prediction_result[-1].item()
    
    last_price = df['thb_usd'].iloc[-1]
    predicted_price = last_price + predicted_diff
    
    print(f"💰 Last: {last_price:.2f} | 🤖 Predict (Diff): {predicted_diff:.4f} | 🏁 Final Price: {predicted_price:.2f}")

    next_date = df['record_date'].max() + timedelta(days=1)
    
    pred_df = pd.DataFrame({
        'record_date': [next_date],
        'predicted_price': [predicted_price],
        'model_version': ['TFT_WalkForward_Pro'],
        'created_at': [pd.Timestamp.now()]
    })

    print(f"📤 Uploading to {PROJECT_ID}.{DATASET_ID}.fx_predictions ...")
    pred_df.to_gbq(
        destination_table=f"{DATASET_ID}.fx_predictions",
        project_id=PROJECT_ID,
        if_exists='append',
        credentials=credentials # ✅ ใช้กุญแจที่ถูกต้อง
    )
    print("✅ Prediction Saved Successfully!")

if __name__ == "__main__":
    train()