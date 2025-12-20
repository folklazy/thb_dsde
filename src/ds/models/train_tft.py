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
    # --- 3. Walk-Forward Setup ---
    from sklearn.model_selection import TimeSeriesSplit
    n_splits = 3  # ลดเหลือ 3 Splits เพื่อไม่ให้รอนานเกินไป (ปรับเป็น 5 ได้ถ้าไหว)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    # ดึง time_idx ทั้งหมดมาเพื่อใช้ split
    time_indices = df['time_idx'].unique()
    time_indices.sort()
    
    # Store Results
    metrics_history = []
    best_epochs = []
    fold = 1
    
    print("-" * 50)
    print(f"🚀 Starting Walk-Forward Validation ({n_splits} Splits)...")
    print("-" * 50)

    for train_index_t, test_index_t in tscv.split(time_indices):
        # Map indices back to time_idx values
        train_times = time_indices[train_index_t]
        test_times = time_indices[test_index_t]
        
        # Define Cutoffs
        # Train: ใช้เกือบทั้งหมดของ Train part แต่แบ่งส่วนท้ายเป็น Valid
        # Valid: 10% ของ Train part
        # Test: ช่วง Test part
        
        train_end_time = train_times.max()
        test_end_time = test_times.max()
        
        # Split Train -> Actual Train & Validation (for Early Stopping)
        val_size = int(len(train_times) * 0.1) # 10% validation
        if val_size < 1: val_size = 1
        
        validation_cutoff = train_end_time
        training_cutoff = train_times[-val_size-1] 
        
        print(f"\n� Fold {fold}/{n_splits} | Train End: {training_cutoff} | Val End: {validation_cutoff} | Test End: {test_end_time}")

        # --- 4. Create Datasets (Per Fold) ---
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
            df[lambda x: x.time_idx <= test_end_time], 
            predict=False, stop_randomization=True,
            min_prediction_idx=validation_cutoff + 1
        )
        
        train_dl = training.to_dataloader(train=True, batch_size=BATCH_SIZE, num_workers=0)
        val_dl = validation.to_dataloader(train=False, batch_size=BATCH_SIZE*10, num_workers=0)
        test_dl = testing.to_dataloader(train=False, batch_size=BATCH_SIZE*10, num_workers=0)

        # --- 5. Model Setup ---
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
        
        trainer = pl.Trainer(
            max_epochs=EPOCHS,
            accelerator=accelerator, devices=1,
            enable_model_summary=False, # ลดรก
            gradient_clip_val=0.1,
            callbacks=[
                EarlyStopping(monitor="val_loss", patience=15, min_delta=1e-5) 
            ],
            logger=False # ปิด log ไฟล์แยก
        )
        trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)
        
        # เก็บ Best Epoch
        best_epochs.append(trainer.current_epoch)

        # --- 7. Evaluate Fold ---
        best_model_path = trainer.checkpoint_callback.best_model_path
        best_tft = TemporalFusionTransformer.load_from_checkpoint(best_model_path)
        
        # Helper function for metrics
        def get_fold_metrics(model, dataloader):
            raw_preds = model.predict(dataloader, mode="raw", return_x=True)
            pred_diff = raw_preds.output.prediction[:, 0, 3].cpu().numpy() # Median
            time_idx = raw_preds.x['decoder_time_idx'][:, 0].cpu().numpy()
            
            res = pd.DataFrame({'time_idx': time_idx, 'pred_diff': pred_diff})
            final = pd.merge(res, df[['time_idx', 'lag_1', 'target_diff']], on='time_idx', how='left').dropna()
            
            final['pred_price'] = final['lag_1'] + final['pred_diff']
            final['actual_price'] = final['lag_1'] + final['target_diff']
            
            mae = mean_absolute_error(final['actual_price'], final['pred_price'])
            
            actual_d = final['target_diff']
            pred_d = final['pred_diff']
            nonzero = (actual_d != 0) & (pred_d != 0)
            acc = (np.sign(actual_d[nonzero]) == np.sign(pred_d[nonzero])).mean() if nonzero.sum() > 0 else 0.0
            
            return mae, acc

        mae, acc = get_fold_metrics(best_tft, test_dl)
        print(f"   ✅ Fold {fold} Result | MAE: {mae:.4f} | Acc: {acc*100:.2f}% | Best Epoch: {trainer.current_epoch}")
        
        metrics_history.append({'fold': fold, 'mae': mae, 'acc': acc})
        fold += 1

    # --- 📊 Summary Report ---
    avg_mae = np.mean([m['mae'] for m in metrics_history])
    avg_acc = np.mean([m['acc'] for m in metrics_history])
    avg_best_epoch = int(np.mean(best_epochs))

    print("\n" + "="*55)
    print("📊 WALK-FORWARD VALIDATION SUMMARY (TFT)")
    print("="*55)
    print(f"Avg MAE  : {avg_mae:.4f} THB")
    print(f"Avg Acc  : {avg_acc*100:.2f} %")
    print(f"Avg Best Epoch : {avg_best_epoch}")
    print("-" * 55)
    
    # --- 🏆 Final Production Model ---
    print(f"\n📦 Training Final Model on ALL DATA (Epochs={avg_best_epoch})...")
    
    # Final Training cutoff = last available time
    final_cutoff = df['time_idx'].max()
    
    # Final Training Set (Full Data)
    final_training = TimeSeriesDataSet(
        df,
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
    
    final_dl = final_training.to_dataloader(train=True, batch_size=BATCH_SIZE, num_workers=0)
    
    final_tft = TemporalFusionTransformer.from_dataset(
        final_training,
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
    
    final_trainer = pl.Trainer(
        max_epochs=avg_best_epoch, # Use avg best epoch
        accelerator=accelerator, devices=1,
        enable_model_summary=True,
        gradient_clip_val=0.1,
        logger=False,
        # No Early Stopping for Final Model (Train Full)
    )
    
    final_trainer.fit(final_tft, train_dataloaders=final_dl)
    
    print("\n✅ Training Completed! (Model not saved)")
    
    # Plot Feature Importance (ถ้าทำได้)
    try:
        # ใช้ data บางส่วนมา predict เพื่อดึง importance
        raw_predictions = final_tft.predict(final_dl, mode="raw", return_x=True, fast_dev_run=True)
        interpretation = final_tft.interpret_output(raw_predictions.output, reduction="sum")
        best_tft.plot_interpretation(interpretation)
        plt.show()
    except:
        pass

if __name__ == "__main__":
    train()