import pandas as pd
import joblib
import numpy as np
import os

# 1. THE FIXED IMPORTS (This solves the Undefined Variable errors)
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor

def train():
    # Ensure models directory exists
    if not os.path.exists('models'):
        os.makedirs('models')

    # Load data
    if not os.path.exists('data/master_processed.csv'):
        print("Error: data/master_processed.csv not found. Run preprocessing.py first.")
        return

    df = pd.read_csv('data/master_processed.csv')
    df['date'] = pd.to_datetime(df['date'])
    
    print("Starting Training...")

    # --- 1. Prophet Model ---
    print("Training Prophet...")
    prophet_df = df[['date', 'risk_score']].rename(columns={'date': 'ds', 'risk_score': 'y'})
    m_prophet = Prophet(yearly_seasonality=True)
    m_prophet.fit(prophet_df)
    joblib.dump(m_prophet, 'models/prophet_model.pkl')

    # --- 2. Random Forest ---
    print("Training Random Forest...")
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    X_rf = df[['month', 'day']]
    y_rf = df['risk_score']
    rf = RandomForestRegressor(n_estimators=200, max_depth=20)
    rf.fit(X_rf, y_rf)
    joblib.dump(rf, 'models/rf_model.pkl')

    # --- 3. LSTM Model ---
    print("Training LSTM...")
    data = df['risk_score'].values.reshape(-1, 1)
    
    # Simple windowing (Look back 30 days)
    X_lstm, y_lstm = [], []
    if len(data) <= 30:
        print("Not enough data for LSTM. Need more than 30 days of history.")
    else:
        for i in range(30, len(data)):
            X_lstm.append(data[i-30:i, 0])
            y_lstm.append(data[i, 0])
        X_lstm, y_lstm = np.array(X_lstm), np.array(y_lstm)
        X_lstm = np.reshape(X_lstm, (X_lstm.shape[0], X_lstm.shape[1], 1))

        # Using the imported Sequential, LSTM, Dropout, and Dense
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(30, 1)),
            Dropout(0.2),
            LSTM(32),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        model.fit(X_lstm, y_lstm, epochs=10, batch_size=32, verbose=1)
        model.save('models/lstm_model.h5')
        print("All models trained and saved in /models folder.")

if __name__ == "__main__":
    train()