import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from torch.optim.lr_scheduler import ReduceLROnPlateau
from src.features import load_training_data

# --- Config ---
SEQUENCE_LENGTH = 90   
HIDDEN_SIZE = 128      
NUM_LAYERS = 2         
EPOCHS = 300           
LEARNING_RATE = 0.001  
CUTOFF_DATE = "2024-01-01"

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
    print("⚙️ Loading Data for Final Tuned LSTM...")
    df = load_training_data()
    if df is None: return

    # Features
    feature_cols = [
        'gold', 'oil', 'bond_yield', 'dxy', 'sp500', 'set_index', 
        'rsi', 'macd', 'sma_50', 'pct_change',
        'lag_1', 'lag_7',
        'day_of_week', 'month', 'is_holiday_th'
    ]
    target_col = 'thb_usd'
    
    # Scaling
    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    scaled_x = scaler_x.fit_transform(df[feature_cols])
    scaled_y = scaler_y.fit_transform(df[[target_col]])
    
    train_mask = df.index < CUTOFF_DATE
    test_mask = df.index >= CUTOFF_DATE
    
    X_train_raw = scaled_x[train_mask]
    y_train_raw = scaled_y[train_mask]
    X_test_raw = scaled_x[test_mask]
    y_test_raw = scaled_y[test_mask]
    
    print(f"📌 Split Date: {CUTOFF_DATE}")
    
    # Create Sequences
    X_train, y_train = create_sequences(X_train_raw, y_train_raw, SEQUENCE_LENGTH)
    X_test, y_test = create_sequences(X_test_raw, y_test_raw, SEQUENCE_LENGTH)
    
    # Tensors
    X_train = torch.from_numpy(X_train).float()
    y_train = torch.from_numpy(y_train).float()
    X_test = torch.from_numpy(X_test).float()
    y_test = torch.from_numpy(y_test).float()
    
    # Model Init
    model = LSTMModel(X_train.shape[2], HIDDEN_SIZE, NUM_LAYERS)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # --- [FIXED] Scheduler Setup ---
    # ลบ verbose=True ออก
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20)
    
    print(f"🚀 Training with Scheduler ({EPOCHS} Epochs)...")
    
    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        
        # Scheduler Step
        scheduler.step(loss)
        
        # Print Status ทุก 10 Epoch
        if (epoch+1) % 10 == 0:
            # ดึงค่า Learning Rate ปัจจุบันมาแสดงเอง
            current_lr = optimizer.param_groups[0]['lr']
            print(f"   Epoch [{epoch+1}/{EPOCHS}], Loss: {loss.item():.6f}, LR: {current_lr:.6f}")

    # Evaluation
    model.eval()
    with torch.no_grad():
        test_predictions = model(X_test)
        test_predictions = scaler_y.inverse_transform(test_predictions.numpy())
        y_test_actual = scaler_y.inverse_transform(y_test.numpy())
        
        mae = mean_absolute_error(y_test_actual, test_predictions)
        mape = mean_absolute_percentage_error(y_test_actual, test_predictions)
        
        print("-" * 30)
        print(f"🏆 Final LSTM Results:")
        print(f"   MAE : {mae:.4f} THB")
        print(f"   MAPE: {mape * 100:.2f}%")
        print("-" * 30)
        
        try:
            test_dates = df[test_mask].index[SEQUENCE_LENGTH:]
            plt.figure(figsize=(15, 7))
            plt.plot(test_dates, y_test_actual, label='Actual', color='blue', alpha=0.6)
            plt.plot(test_dates, test_predictions, label='Predicted', color='orange', alpha=0.8)
            plt.title(f"Final LSTM Prediction (MAPE: {mape*100:.2f}%)")
            plt.legend()
            plt.show()
        except: pass

if __name__ == "__main__":
    train()


