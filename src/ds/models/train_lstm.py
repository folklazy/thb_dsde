import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from torch.optim.lr_scheduler import ReduceLROnPlateau
from src.de.utils.db_connector import get_engine

# --- Config ---
SEQUENCE_LENGTH = 60 # ลดลงให้ match กับโมเดลอื่น
HIDDEN_SIZE = 128
NUM_LAYERS = 2
EPOCHS = 300
LEARNING_RATE = 0.001
VAL_START_DATE = "2023-01-01"
TEST_START_DATE = "2024-01-01"

# --- Load Data ---
def load_gold_data():
    engine = get_engine()
    if not engine: return None
    print("📥 Loading data from Gold Layer (feature_data)...")
    
    query = "SELECT * FROM feature_data ORDER BY record_date ASC"
    
    df = pd.read_sql(query, engine)
    df['record_date'] = pd.to_datetime(df['record_date'])
    df = df.drop_duplicates(subset=['record_date'], keep='last')
    df = df.set_index('record_date')
    return df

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

def train():
    # 1. Load Data
    df = load_gold_data()
    if df is None: return

    # 2. Features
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
    
    scaled_x = scaler_x.fit_transform(df[feature_cols])
    scaled_y = scaler_y.fit_transform(df[[target_col]])
    
    # Split Data (3-Way like XGBoost/TFT)
    dates = df.index
    train_mask = dates < VAL_START_DATE
    # Train+Val mask for training
    train_val_mask = dates < TEST_START_DATE 
    test_mask = dates >= TEST_START_DATE
    
    X_train_val = scaled_x[train_val_mask]
    y_train_val = scaled_y[train_val_mask]
    
    X_test_raw = scaled_x[test_mask]
    y_test_raw = scaled_y[test_mask]
    
    # Split for Overfitting Check (Train Only vs Test)
    X_train_only = scaled_x[train_mask]
    y_train_only = scaled_y[train_mask]
    
    print(f"📌 Split Info: Train+Val={len(X_train_val)}, Test={len(X_test_raw)}")
    
    # 5. Create Sequences
    # สำหรับ Train (ใช้ Train+Val)
    X_train, y_train = create_sequences(X_train_val, y_train_val, SEQUENCE_LENGTH)
    # สำหรับ Test
    X_test, y_test = create_sequences(X_test_raw, y_test_raw, SEQUENCE_LENGTH)
    # สำหรับ Check Overfitting (Train Only)
    X_train_chk, _ = create_sequences(X_train_only, y_train_only, SEQUENCE_LENGTH)
    
    # Convert to Tensor
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Training on {device}")
    
    X_train_t = torch.from_numpy(X_train).float().to(device)
    y_train_t = torch.from_numpy(y_train).float().to(device)
    X_test_t = torch.from_numpy(X_test).float().to(device)
    X_train_chk_t = torch.from_numpy(X_train_chk).float().to(device) # For checking
    
    # 6. Model Setup
    model = LSTMModel(X_train.shape[2], HIDDEN_SIZE, NUM_LAYERS).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20)
    
    print(f"🚀 Training LSTM ({EPOCHS} Epochs)...")
    
    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_t)
        loss = criterion(outputs, y_train_t)
        loss.backward()
        optimizer.step()
        scheduler.step(loss)
        
        if (epoch+1) % 20 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"   Epoch [{epoch+1}/{EPOCHS}], Loss: {loss.item():.6f}, LR: {current_lr:.6f}")

    # 7. Evaluation & Reporting
    model.eval()
    with torch.no_grad():
        # --- A. Calculate Metrics for Test Set ---
        pred_diff_scaled = model(X_test_t).cpu().numpy()
        pred_diff = scaler_y.inverse_transform(pred_diff_scaled)
        
        # Reconstruct Price (Test)
        test_indices = df[test_mask].index[SEQUENCE_LENGTH:]
        base_price = df.loc[test_indices, 'lag_1'].values.reshape(-1, 1)
        actual_price = df.loc[test_indices, 'thb_usd'].values.reshape(-1, 1)
        
        pred_price = base_price + pred_diff
        
        test_mae = mean_absolute_error(actual_price, pred_price)
        test_mape = mean_absolute_percentage_error(actual_price, pred_price)
        
        # Direction Accuracy (Test)
        actual_diff = df.loc[test_indices, 'target_diff'].values.reshape(-1, 1)
        
        # Significant Move Accuracy (>0.005)
        threshold = 0.005
        meaningful_idx = (np.abs(actual_diff) > threshold) & (np.abs(pred_diff) > threshold)
        if np.sum(meaningful_idx) > 0:
            sig_acc = (np.sign(pred_diff[meaningful_idx]) == np.sign(actual_diff[meaningful_idx])).mean()
        else:
            sig_acc = 0.0
            
        raw_acc = (np.sign(pred_diff) == np.sign(actual_diff)).mean()

        # --- B. Calculate Metrics for Train Set (For Overfitting Check) ---
        train_pred_scaled = model(X_train_chk_t).cpu().numpy()
        train_pred_diff = scaler_y.inverse_transform(train_pred_scaled)
        
        # Reconstruct Train Price
        train_indices = df[train_mask].index[SEQUENCE_LENGTH:]
        train_base_price = df.loc[train_indices, 'lag_1'].values.reshape(-1, 1)
        train_actual_price = df.loc[train_indices, 'thb_usd'].values.reshape(-1, 1)
        train_pred_price = train_base_price + train_pred_diff
        
        train_mape = mean_absolute_percentage_error(train_actual_price, train_pred_price)

        # --- Print Report ---
        print("-" * 50)
        print(f"🏆 Overfitting Check Results:")
        print(f"   Train MAPE: {train_mape * 100:.4f}%")
        print(f"   Val   MAPE: N/A (Merged with Train)") # เราใช้ Train+Val เทรนเลยไม่ได้แยก
        print(f"   Test  MAPE: {test_mape * 100:.4f}%")
        
        gap = test_mape - train_mape
        print(f"   Gap       : {gap * 100:.4f}%")
        
        print("-" * 50)
        print(f"🎯 LSTM Final Performance (Gold Layer):")
        print(f"   Raw Accuracy: {raw_acc * 100:.2f}%")
        print(f"   Significant Acc: {sig_acc * 100:.2f}%")
        print(f"   Error (MAE): {test_mae:.4f} THB")
        print("-" * 50)
        
        try:
            plt.figure(figsize=(15, 7))
            plt.plot(test_indices, actual_price, label='Actual', color='black', alpha=0.6)
            plt.plot(test_indices, pred_price, label='LSTM Predicted', color='orange', alpha=0.8)
            plt.title(f"LSTM Prediction (Test MAPE: {test_mape*100:.2f}%)")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.show()
        except Exception as e:
            print(f"Plot Error: {e}")

if __name__ == "__main__":
    train()