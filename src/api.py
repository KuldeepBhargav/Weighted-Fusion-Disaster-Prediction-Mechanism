import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from flask import Flask, request, jsonify
from flask_cors import CORS
from prophet import Prophet
import os
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Load Models
MODEL_PATH = 'models/'
lstm_model = tf.keras.models.load_model(os.path.join(MODEL_PATH, 'lstm_model.h5'), compile=False)
rf_model = joblib.load(os.path.join(MODEL_PATH, 'rf_model.pkl'))
prophet_model = joblib.load(os.path.join(MODEL_PATH, 'prophet_model.pkl'))

DATA_PATH = 'data/master_processed.csv'
df_master = pd.read_csv(DATA_PATH)
df_master['date'] = pd.to_datetime(df_master['date'])

def calculate_fusion(loc_df):
    """
    Weighted Fusion: LSTM(0.4) + Prophet(0.3) + RF(0.3)
    """
    # 1. LSTM Prediction
    # Use last 30 days of risk scores. Pad if necessary.
    scores = loc_df['risk_score'].tail(30).values
    if len(scores) < 30:
        scores = np.pad(scores, (30 - len(scores), 0), 'constant')
    lstm_p = float(lstm_model.predict(scores.reshape(1, 30, 1), verbose=0)[0][0])

    # 2. Prophet Prediction
    # We use the existing prophet model to predict the next timestamp
    future = pd.DataFrame({'ds': [datetime.now()]})
    forecast = prophet_model.predict(future)
    prophet_p = float(forecast['yhat'].values[0])

    # 3. Random Forest Prediction
    now = datetime.now()
    rf_p = float(rf_model.predict([[now.month, now.day]])[0])

    # Weight Assignment
    final_score = (0.4 * lstm_p) + (0.3 * prophet_p) + (0.3 * rf_p)
    
    # Confidence Logic (Based on model agreement)
    std_dev = np.std([lstm_p, prophet_p, rf_p])
    confidence = 1.0 - std_dev # Higher agreement = higher confidence
    
    return max(0, min(1, final_score)), confidence

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    loc = data.get('location')
    d_type = data.get('disaster_type')

    # Filter data specifically for this query
    mask = (df_master['location'] == loc)
    if d_type != "All Types":
        mask &= (df_master['disaster_type'] == d_type)
    
    filtered_df = df_master[mask]
    
    if filtered_df.empty:
        # Fallback to location-wide data if specific type data is missing
        filtered_df = df_master[df_master['location'] == loc]

    score, confidence = calculate_fusion(filtered_df)
    
    # Risk Level Mapping
    if score < 0.15: level, color = "Very Low", "#2ecc71"
    elif score < 0.35: level, color = "Low", "#3498db"
    elif score < 0.60: level, color = "Moderate", "#f1c40f"
    elif score < 0.85: level, color = "High", "#e67e22"
    else: level, color = "Very High", "#e74c3c"

    return jsonify({
        "score": round(score * 100, 1),
        "confidence": round(confidence * 100, 1),
        "risk_level": level,
        "color": color,
        "lat": float(filtered_df['latitude'].iloc[-1]),
        "lon": float(filtered_df['longitude'].iloc[-1]),
        "historical_count": len(filtered_df)
    })

@app.route('/api/metadata', methods=['GET'])
def metadata():
    return jsonify({
        "locations": sorted(df_master['location'].unique().tolist()),
        "types": sorted(df_master['disaster_type'].unique().tolist())
    })

if __name__ == '__main__':
    app.run(port=5000)