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
    
    # 3. Scaling
    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()
    train_mask = df.index < VAL_START_DATE
    scaler_x.fit(df.loc[train_mask, feature_cols].values)
    scaler_y.fit(df.loc[train_mask, [target_col]].values)
    
    # 4. Prepare Sequences
    X_train, y_train, train_indices = prepare_set(df, df.index[SEQUENCE_LENGTH], VAL_START_DATE, feature_cols, target_col, scaler_x, scaler_y, SEQUENCE_LENGTH)
    X_val, y_val, val_indices = prepare_set(df, VAL_START_DATE, TEST_START_DATE, feature_cols, target_col, scaler_x, scaler_y, SEQUENCE_LENGTH)
    X_test, y_test, test_indices = prepare_set(df, TEST_START_DATE, None, feature_cols, target_col, scaler_x, scaler_y, SEQUENCE_LENGTH)

    print("-" * 50)
    print(f"📌 Data Split Info (Sequences):")
    print(f"   Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    print("-" * 50)

    # 5. Tensor
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Device: {device}")
    def to_tensor(n): return torch.from_numpy(n).float().to(device)
    X_train_t, y_train_t = to_tensor(X_train), to_tensor(y_train)
    X_val_t, y_val_t = to_tensor(X_val), to_tensor(y_val)
    X_test_t, y_test_t = to_tensor(X_test), to_tensor(y_test)

    # 6. Model
    model = LSTMModel(X_train.shape[2], HIDDEN_SIZE, NUM_LAYERS).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # แก้ patience จาก 20 เป็น 5 หรือ 10
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20, verbose=True)

    print(f"🚀 Training LSTM ({EPOCHS} Epochs)...")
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

        current_lr = optimizer.param_groups[0]['lr']
        # [MODIFIED] เปลี่ยนเป็นแสดงผลทุก 20 epochs
        if (epoch+1) % 20 == 0:
             print(f"   Epoch [{epoch+1}/{EPOCHS}] | Train Loss: {loss.item():.6f} | Val Loss: {val_loss.item():.6f} | LR: {current_lr:.6f}")

    # --- 7. Evaluation ---
    def evaluate(loader_X, loader_indices, set_name):
        model.eval()
        with torch.no_grad():
            pred_scaled = model(loader_X).cpu().numpy()
        pred_diff = scaler_y.inverse_transform(pred_scaled)
        
        actual_data = df.loc[loader_indices]
        lag_1 = actual_data['lag_1'].values.reshape(-1, 1)
        actual_diff = actual_data['target_diff'].values.reshape(-1, 1)
        
        pred_price = lag_1 + pred_diff
        actual_price = lag_1 + actual_diff
        
        mae = mean_absolute_error(actual_price, pred_price)
        mape = mean_absolute_percentage_error(actual_price, pred_price)
        
        nonzero = (actual_diff != 0) & (pred_diff != 0)
        acc = (np.sign(actual_diff[nonzero]) == np.sign(pred_diff[nonzero])).mean() if np.sum(nonzero) > 0 else 0.0
            
        return mae, mape, acc, pred_price, actual_price

    train_mae, train_mape, train_acc, _, _ = evaluate(X_train_t, train_indices, "Train")
    val_mae, val_mape, val_acc, _, _ = evaluate(X_val_t, val_indices, "Val")
    test_mae, test_mape, test_acc, test_pred, test_actual = evaluate(X_test_t, test_indices, "Test")

    # --- 8. Report ---
    print("\n" + "="*55)
    print("📊 LSTM MODEL PERFORMANCE SUMMARY")
    print("="*55)
    print(f"{'Set':<10} | {'MAE (THB)':<10} | {'MAPE (%)':<10} | {'Accuracy (%)':<10}")
    print("-" * 55)
    print(f"{'Train':<10} | {train_mae:<10.4f} | {train_mape*100:<10.4f} | {train_acc*100:.2f}")
    print(f"{'Val':<10}   | {val_mae:<10.4f} | {val_mape*100:<10.4f} | {val_acc*100:.2f}")
    print(f"{'Test':<10}  | {test_mae:<10.4f} | {test_mape*100:<10.4f} | {test_acc*100:.2f}")
    print("-" * 55)

    gap = test_mape - train_mape
    print(f"🔍 Analysis:")
    print(f"   Gap (Test-Train): {gap*100:.4f}%")
    if gap > 0.2:
        print("   Status: ⚠️ Possible Overfitting")
    else:
        print("   Status: ✅ Good Fit")
    print("="*55)

    try:
        plt.figure(figsize=(15, 7))
        plt.plot(test_indices, test_actual, label='Actual', color='black', alpha=0.6)
        plt.plot(test_indices, test_pred, label='LSTM Predicted', color='orange', alpha=0.8, linestyle='--')
        plt.title(f"LSTM Test Results | MAE: {test_mae:.4f} THB | Acc: {test_acc*100:.2f}%")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    except Exception as e:
        print(f"Plot Error: {e}")

if __name__ == "__main__":
    train()