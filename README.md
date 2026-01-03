# 🛡️ DisasterShield: AI-Powered Disaster Prediction System

**DisasterShield** is a professional-grade, standalone Machine Learning platform designed to forecast **natural and human-made disasters** using advanced AI fusion techniques.  
The system analyzes over **133,000 historical disaster records** to generate **real-time risk assessments** across **410 global locations** and **43 disaster categories**.

> ⚠️ **Disclaimer:** This system is intended for research and analytical purposes only. It must **not** be used as the sole source for emergency or life-safety decisions.

---

## 🚀 Core Features

- **Weighted Fusion AI Engine**
  - Combines Deep Learning, Statistical Forecasting, and Ensemble Learning
- **Interactive Analytics Dashboard**
  - KPI cards, risk volatility charts, and model contribution breakdowns
- **Geospatial Risk Mapping**
  - Dark-mode interactive global maps highlighting disaster hotspots
- **Historical Data Explorer**
  - Searchable interface for 133k+ disaster records
- **Professional SaaS UI**
  - Multi-page navigation with a sleek, industrial dark theme

---

## 🧠 Machine Learning Methodology

DisasterShield employs a **Weighted Fusion Mechanism** to improve prediction accuracy and ensure model stability.

### 🔬 Models Used

| Model | Weight | Purpose |
|------|--------|--------|
| **LSTM (Long Short-Term Memory)** | 40% | Captures short-term temporal patterns using 30-day sequences |
| **Facebook Prophet** | 30% | Models long-term trends and seasonal disaster cycles |
| **Random Forest Classifier** | 30% | Analyzes categorical features and historical magnitudes |

### 📐 Final Risk Score Formula
Final Risk Score = (0.4 × LSTM_p) + (0.3 × Prophet_p) + (0.3 × RF_p)

---

## 📊 Dataset Statistics

- **Total Records:** 133,653
- **Geographic Coverage:** 410 global locations
- **Disaster Types:** 43 categories
- **Data Range:** Historical data through late 2025
- **Key Attributes:**
  - Date
  - Location
  - Latitude / Longitude
  - Disaster Type
  - Magnitude
  - Risk Score

---

## 🛠️ Technology Stack

### Backend
- Python (Flask REST API)

### Frontend / Dashboard
- Plotly Dash
- Dash Bootstrap Components

### Machine Learning
- TensorFlow / Keras
- Scikit-learn
- Facebook Prophet

### Data Processing
- Pandas
- NumPy
- SciPy

### Visualization
- Plotly
- Folium / Mapbox

---

## 📂 Project Structure

disaster_prediction_system/

├── data/

│   ├── master_processed.csv    # Unified 133k records

│   └── (raw_source_files.csv)

├── models/

│   ├── lstm_model.h5           # Trained LSTM

│   ├── prophet_model.pkl       # Trained Prophet

│   └── rf_model.pkl            # Trained Random Forest

├── src/

│   ├── preprocessing.py        # Data cleaning & standardization

│   ├── train_models.py         # AI training script

│   └── api.py                  # Flask Backend & Fusion Engine

├── dashboard/

│   └── app.py                  # Dash UI & Frontend

├── requirements.txt            # Library dependencies

└── README.md                   # System documentation



---

## ⚙️ Installation & Setup

### 1️⃣ Prerequisites

- **Python 3.11.9** (Recommended for TensorFlow & Prophet compatibility)
- **pip** (Python package manager)

---

### 2️⃣ Environment Setup

Clone the repository and install dependencies:

cd disaster_prediction_system

pip install -r requirements.txt

###  3️⃣ Data Preparation

Preprocess raw datasets and generate the unified master file:

python src/preprocessing.py

###  4️⃣ Train the AI Models

Train all models and build the Weighted Fusion Engine:

python src/train_models.py

###  🖥️ Running the Application

The platform requires two running services.

###   ▶️ Step 1: Start the Backend API

python src/api.py

API Endpoint: http://127.0.0.1:5000

###  ▶️ Step 2: Start the Dashboard

python dashboard/app.py

Dashboard UI: http://127.0.0.1:8050

###  🖱️ Usage Guide
###  🏠 Home

View system overview, methodology, and dataset scale

###  📊 Dashboard

Select a Location (e.g., Japan, Alaska, California)

Select a Disaster Type (e.g., Earthquake, Flood)

Click “Generate AI Prediction”

View:

Risk score

Model contribution

Volatility analysis

###  🌍 Risk Map

Explore global disaster hotspots via an interactive dark-mode map

###  📚 Historical Data

Browse and search historical disaster records used for training

###  📈 Performance Metrics

Prediction Latency: < 2 seconds

API Response Time: < 500 ms

AI Confidence Score: ~94%
(Based on agreement across LSTM, Prophet, and Random Forest models)

###  🛡️ Disclaimer

This system predicts risk probability, not certainty.
Predictions are based solely on historical patterns and statistical modeling.

Do not use this application as the sole authority for emergency response or life-critical decisions.

###  👨‍💻 Purpose

DisasterShield was developed as a professional AI/ML system showcasing:

Advanced model fusion

Real-time inference

Scalable SaaS-style architecture

Global risk intelligence analytics

###  📦 Version Information

Version: 2.0.1

Last Updated: January 2026

###  👨‍💻 Author

Kuldeep Bhargav

Machine Learning & AI Researcher

GitHub: https://github.com/KuldeepBhargav

