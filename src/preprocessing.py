import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

def preprocess_all_data():
    print("🚀 Starting Professional Data Integration...")
    
    # Load Datasets (Handling mixed types and metadata)
    eq = pd.read_csv('data/query.csv', low_memory=False)
    emdat = pd.read_csv('data/public_emdat.csv', low_memory=False)
    fema = pd.read_csv('data/DisasterDeclarationsSummaries.csv', low_memory=False)
    noaa = pd.read_csv('data/decompressed_data.csv', low_memory=False)
    gdacs = pd.read_csv('data/gdacs_rss_information.csv', low_memory=False)

    # --- 1. Standardize USGS (Earthquakes) ---
    df_eq = pd.DataFrame()
    df_eq['date'] = pd.to_datetime(eq['time'], errors='coerce').dt.date
    df_eq['location'] = eq['place'].str.split(',').str[-1].str.strip() # Extract State/Country
    df_eq['latitude'] = eq['latitude']
    df_eq['longitude'] = eq['longitude']
    df_eq['disaster_type'] = 'Earthquake'
    df_eq['severity'] = eq['mag']

    # --- 2. Standardize NOAA (Storms) ---
    df_noaa = pd.DataFrame()
    df_noaa['date'] = pd.to_datetime(noaa['BEGIN_DATE_TIME'], errors='coerce').dt.date
    df_noaa['location'] = noaa['STATE']
    df_noaa['latitude'] = noaa['BEGIN_LAT']
    df_noaa['longitude'] = noaa['BEGIN_LON']
    df_noaa['disaster_type'] = noaa['EVENT_TYPE']
    df_noaa['severity'] = 1 # Default weight

    # --- 3. Standardize FEMA (Declarations) ---
    df_fema = pd.DataFrame()
    df_fema['date'] = pd.to_datetime(fema['declarationDate'], errors='coerce').dt.date
    df_fema['location'] = fema['state']
    df_fema['latitude'] = 38.0 # FEMA usually doesn't provide Lat/Lon in this file
    df_fema['longitude'] = -95.0 # Center of US as fallback
    df_fema['disaster_type'] = fema['incidentType']
    df_fema['severity'] = 1

    # --- 4. Standardize GDACS (Alerts) ---
    df_gdacs = pd.DataFrame()
    df_gdacs['date'] = pd.to_datetime(gdacs['from_date'], errors='coerce').dt.date
    df_gdacs['location'] = gdacs['country']
    df_gdacs['latitude'] = gdacs['geo_lat']
    df_gdacs['longitude'] = gdacs['geo_long']
    df_gdacs['disaster_type'] = gdacs['event_type']
    df_gdacs['severity'] = gdacs['severity_value']

    # --- 5. Combine All Datasets ---
    master = pd.concat([df_eq, df_noaa, df_fema, df_gdacs], ignore_index=True)

    # Clean missing values and metadata rows (like #date)
    master = master.dropna(subset=['date', 'location', 'latitude', 'longitude'])
    
    # Calculate Risk Score (Total Events + Severity)
    # We group by date and location to get "Total Events" per day/area
    stats = master.groupby(['date', 'location']).size().reset_index(name='total_events')
    master = pd.merge(master, stats, on=['date', 'location'])

    # Normalize Risk Score between 0 and 1
    scaler = MinMaxScaler()
    master['risk_score'] = scaler.fit_transform(master[['total_events']])

    # Final File
    os.makedirs('data', exist_ok=True)
    master.to_csv('data/master_processed.csv', index=False)
    print(f"✅ Success! Master file created with columns: {list(master.columns)}")
    print(f"📍 Sample Locations: {master['location'].unique()[:5]}")

if __name__ == "__main__":
    preprocess_all_data()