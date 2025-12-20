import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from torch.optim.lr_scheduler import ReduceLROnPlateau
# [FIX] ใช้ Connector ของ GCP
from src.de.utils.gcp_connector import PROJECT_ID, DATASET_ID

import warnings
warnings.filterwarnings("ignore")

# --- Config ---
SEQUENCE_LENGTH = 60
HIDDEN_SIZE = 128
NUM_LAYERS = 2
EPOCHS = 300
LEARNING_RATE = 0.001
VAL_START_DATE = "2023-01-01"
TEST_START_DATE = "2024-01-01"
SEED = 42

# Set Seed
torch.manual_seed(SEED)
np.random.seed(SEED)

# --- 1. Load Data from BigQuery ---
def load_gold_data_bq():
    print("📥 Loading data from BigQuery (Gold Layer)...")
    
    table_id = f"{PROJECT_ID}.{DATASET_ID}.fx_gold_model_features"
    query = f"SELECT * FROM `{table_id}` ORDER BY record_date ASC"
    
    try:
        df = pd.read_gbq(query, project_id=PROJECT_ID)
        df['record_date'] = pd.to_datetime(df['record_date'])
        df = df.drop_duplicates(subset=['record_date'], keep='last')
        df = df.set_index('record_date')
        return df
    except Exception as e:
        print(f"❌ Error loading BigQuery data: {e}")
        return None

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(input_data, target_data, seq_length):
    xs, ys = [], []
    for i in range(len(input_data) - seq_length):
        x = input_data[i:(i + seq_length)]
        y = target_data[i + seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def prepare_set(df, start_date, end_date, feature_cols, target_col, scaler_x, scaler_y, seq_length):
    if end_date:
        mask = (df.index >= start_date) & (df.index < end_date)
    else:
        mask = (df.index >= start_date)
    
    target_indices = df[mask].index
    if len(target_indices) == 0: return None, None, None
        
    start_idx = df.index.get_loc(target_indices[0])
    lookback_idx = max(0, start_idx - seq_length)
    end_idx = df.index.get_loc(target_indices[-1]) + 1
    
    data_slice = df.iloc[lookback_idx:end_idx]
    
    X_scaled = scaler_x.transform(data_slice[feature_cols].values)
    y_scaled = scaler_y.transform(data_slice[[target_col]].values)
    
    X_seq, y_seq = create_sequences(X_scaled, y_scaled, seq_length)
    return X_seq, y_seq, target_indices

def train():
    # 1. Load Data
    df = load_gold_data_bq()
    if df is None: return

    # 2. Select Features
    feature_cols = [
        'gold', 'oil', 'bond_yield', 'dxy', 'sp500', 'set_index', 
        'rsi', 'macd', 'pct_change',
        'volatility_5', 'volatility_20',
        'gold_oil_ratio', 'bond_dxy_ratio', 'dist_sma20',
        'lag_1', 'lag_7',
        'day_of_week', 'month', 'is_holiday_th'
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]
    target_col = 'target_diff'
    
    # --- 3. Walk-Forward Setup ---
    from sklearn.model_selection import TimeSeriesSplit
    n_splits = 3
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    # ดึง record_date หรือ index สำหรับ references
    all_indices = np.arange(len(df))
    
    metrics_history = []
    best_epochs = []
    fold = 1
    
    print("-" * 50)
    print(f"🚀 Starting Walk-Forward Validation ({n_splits} Splits)...")
    print("-" * 50)
    
    # Helper to create sequences from a slice
    def get_sequences_from_slice(data_slice, scaler_x, scaler_y, seq_len):
        if len(data_slice) <= seq_len: return None, None
        
        feat_vals = scaler_x.transform(data_slice[feature_cols].values)
        target_vals = scaler_y.transform(data_slice[[target_col]].values)
        
        xs, ys = [], []
        for i in range(len(data_slice) - seq_len):
            x = feat_vals[i:(i + seq_len)]
            y = target_vals[i + seq_len]
            xs.append(x)
            ys.append(y)
        return np.array(xs), np.array(ys)

    for train_idx_full, test_idx in tscv.split(all_indices):
        # 1. Split Train -> Train / Val (10% validation)
        val_size = int(len(train_idx_full) * 0.1)
        if val_size < SEQUENCE_LENGTH: val_size = SEQUENCE_LENGTH + 1
        
        train_idx = train_idx_full[:-val_size]
        val_idx = train_idx_full[-val_size:]
        
        # 2. Fit Scaler ONLY on Train Part (Prevent Leakage)
        scaler_x = MinMaxScaler()
        scaler_y = MinMaxScaler()
        
        train_data_subset = df.iloc[train_idx]
        scaler_x.fit(train_data_subset[feature_cols].values)
        scaler_y.fit(train_data_subset[[target_col]].values)
        
        # 3. Create Sequences with Lookback Buffer
        # ต้องดึงข้อมูลย้อนหลังมา 60 วันเพื่อให้ Sequence แรกของ Val/Test สมบูรณ์
        
        def get_buffered_slice(indices, full_df):
            start = indices[0]
            end = indices[-1] + 1
            # Buffer back
            buffered_start = max(0, start - SEQUENCE_LENGTH)
            return full_df.iloc[buffered_start:end]

        train_slice = get_buffered_slice(train_idx, df) # Actually train doesn't strictly need buffer if we just take sequences from it, but consistency is good.
        val_slice = get_buffered_slice(val_idx, df)
        test_slice = get_buffered_slice(test_idx, df)
        
        X_train, y_train = get_sequences_from_slice(train_slice, scaler_x, scaler_y, SEQUENCE_LENGTH)
        X_val, y_val = get_sequences_from_slice(val_slice, scaler_x, scaler_y, SEQUENCE_LENGTH)
        X_test, y_test = get_sequences_from_slice(test_slice, scaler_x, scaler_y, SEQUENCE_LENGTH)
        
        # Check if empty
        if X_train is None or X_val is None or X_test is None:
            print(f"⚠️ Fold {fold} skipped due to insufficient data")
            continue
            
        print(f"\n🔹 Fold {fold}/{n_splits} | Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

        # 4. Prepare Tensor
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        def to_tensor(n): return torch.from_numpy(n).float().to(device)
        
        X_train_t, y_train_t = to_tensor(X_train), to_tensor(y_train)
        X_val_t, y_val_t = to_tensor(X_val), to_tensor(y_val)
        X_test_t, y_test_t = to_tensor(X_test), to_tensor(y_test)
        
        # 5. Train Model
        model = LSTMModel(X_train.shape[2], HIDDEN_SIZE, NUM_LAYERS).to(device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        # ปรับ patience ให้ไวขึ้นสำหรับ Validation loop
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=False)
        
        best_val_loss = float('inf')
        patience_counter = 0
        best_epoch = 0
        early_stop_patience = 20
        
        for epoch in range(EPOCHS):
            model.train()
            optimizer.zero_grad()
            outputs = model(X_train_t)
            loss = criterion(outputs, y_train_t)
            loss.backward()
            optimizer.step()
            
            model.eval()
            with torch.no_grad():
                val_out = model(X_val_t)
                val_loss = criterion(val_out, y_val_t)
            
            scheduler.step(val_loss)
            
            # Early Stopping Check
            if val_loss.item() < best_val_loss:
                best_val_loss = val_loss.item()
                patience_counter = 0
                best_epoch = epoch + 1
                # Save temp best state if needed, but for CV we just want the epoch
            else:
                patience_counter += 1
                
            if patience_counter >= early_stop_patience:
                break
        
        best_epochs.append(best_epoch)
        
        # 6. Evaluate on Test (using state at end of training? Or should reload best? 
        # For simplicity in this script, we accept the 'stopped' state which is usually close to optimal due to patience)
        # Or ideally, we should load best weights. Let's compute metrics.
        
        model.eval()
        with torch.no_grad():
            pred_scaled = model(X_test_t).cpu().numpy()
        
        pred_diff = scaler_y.inverse_transform(pred_scaled)
        
        # Reconstruct Actual Prices
        # We need lag_1 corresponding to the TEST sequences
        # test_slice includes buffer. The target of index i in X_test corresponds to the row at `buffer + seq_len + i` in test_slice
        # effectively, valid targets start from `seq_len` in test_slice
        
        test_lag1 = test_slice['lag_1'].values[SEQUENCE_LENGTH:].reshape(-1, 1)
        test_actual_diff = test_slice['target_diff'].values[SEQUENCE_LENGTH:].reshape(-1, 1)
        
        # Check integrity
        if len(pred_diff) != len(test_actual_diff):
            # Truncate to match
            min_len = min(len(pred_diff), len(test_actual_diff))
            pred_diff = pred_diff[:min_len]
            test_lag1 = test_lag1[:min_len]
            test_actual_diff = test_actual_diff[:min_len]

        pred_price = test_lag1 + pred_diff
        actual_price = test_lag1 + test_actual_diff
        
        mae = mean_absolute_error(actual_price, pred_price)
        mape = mean_absolute_percentage_error(actual_price, pred_price)
        
        nonzero = (test_actual_diff != 0) & (pred_diff != 0)
        acc = (np.sign(test_actual_diff[nonzero]) == np.sign(pred_diff[nonzero])).mean() if np.sum(nonzero) > 0 else 0.0
        
        print(f"   ✅ Fold {fold} Result | MAE: {mae:.4f} | Acc: {acc*100:.2f}% | Best Epoch: {best_epoch}")
        
        metrics_history.append({'fold': fold, 'mae': mae, 'acc': acc})
        fold += 1

    # --- 📊 Summary Report ---
    avg_mae = np.mean([m['mae'] for m in metrics_history])
    avg_acc = np.mean([m['acc'] for m in metrics_history])
    avg_best_epoch = int(np.mean(best_epochs))

    print("\n" + "="*55)
    print("📊 WALK-FORWARD VALIDATION SUMMARY (LSTM)")
    print("="*55)
    print(f"Avg MAE  : {avg_mae:.4f} THB")
    print(f"Avg Acc  : {avg_acc*100:.2f} %")
    print(f"Avg Best Epoch : {avg_best_epoch}")
    print("-" * 55)

    # --- 🏆 Final Production Model ---
    print(f"\n📦 Training Final Model on ALL DATA (Epochs={avg_best_epoch})...")
    
    # Fit Scaler on ALL Data
    scaler_x_final = MinMaxScaler()
    scaler_y_final = MinMaxScaler()
    scaler_x_final.fit(df[feature_cols].values)
    scaler_y_final.fit(df[[target_col]].values)
    
    # Create Full Sequence
    X_full, y_full = get_sequences_from_slice(df, scaler_x_final, scaler_y_final, SEQUENCE_LENGTH)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X_full_t = torch.from_numpy(X_full).float().to(device)
    y_full_t = torch.from_numpy(y_full).float().to(device)
    
    final_model = LSTMModel(X_full.shape[2], HIDDEN_SIZE, NUM_LAYERS).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(final_model.parameters(), lr=LEARNING_RATE)
    
    final_model.train()
    for i in range(avg_best_epoch):
        optimizer.zero_grad()
        outputs = final_model(X_full_t)
        loss = criterion(outputs, y_full_t)
        loss.backward()
        optimizer.step()
        
    print("\n✅ Training Completed! (Model not saved)")
    
    # Plot Final Fit (Optional - visualize last part)
    try:
        final_model.eval()
        with torch.no_grad():
            full_pred_scaled = final_model(X_full_t).cpu().numpy()
        full_pred_diff = scaler_y_final.inverse_transform(full_pred_scaled)
        
        # Plot last 200 days
        zoom = 200
        actual_plot = df['lag_1'].values[SEQUENCE_LENGTH:] + df['target_diff'].values[SEQUENCE_LENGTH:]
        pred_plot = df['lag_1'].values[SEQUENCE_LENGTH:] + full_pred_diff.flatten()
        
        plt.figure(figsize=(15, 7))
        plt.plot(df.index[SEQUENCE_LENGTH:][-zoom:], actual_plot[-zoom:], label='Actual', color='black', alpha=0.6)
        plt.plot(df.index[SEQUENCE_LENGTH:][-zoom:], pred_plot[-zoom:], label='LSTM Final Fit', color='green', alpha=0.8, linestyle='--')
        plt.title(f"LSTM Final Model Fit (Last {zoom} Days)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    except Exception as e:
        print(f"Plot Error: {e}")

if __name__ == "__main__":
    train()