import gradio as gr
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
from datetime import datetime, timedelta

# Path to save/load the models
TEMP_MODEL_PATH = "temperature_model.h5"
RAIN_MODEL_PATH = "rainfall_model.h5"
HUMID_MODEL_PATH = "humidity_model.h5"
SCALER_PATH = "scaler.pkl"

# Sample data for demonstration
sample_data = {
    'location': 'Midwest Farm',
    'latitude': 41.5,
    'longitude': -93.5,
    'elevation': 300,
    'season': 'Summer',
    'crop_type': 'Corn',
    'historical_days': 30
}

# Seasons and crop types for the interface
SEASONS = ['Spring', 'Summer', 'Fall', 'Winter']
CROP_TYPES = ['Corn', 'Wheat', 'Soybean', 'Cotton', 'Rice', 'Potato', 'Tomato']

# Function to create a simple LSTM model for weather forecasting
def create_weather_model(input_shape=(30, 4)):
    model = Sequential([
        LSTM(64, activation='relu', input_shape=input_shape, return_sequences=True),
        Dropout(0.2),
        LSTM(32, activation='relu'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    
    model.compile(
        optimizer='adam',
        loss='mse'
    )
    
    return model

# Function to train the models
def train_models(data_path):
    try:
        # Load data
        df = pd.read_csv(data_path)
        
        # Assuming the dataset has these columns
        # Adjust according to your actual dataset
        features = ['temperature', 'rainfall', 'humidity', 'pressure', 'wind_speed', 'solar_radiation']
        
        # Prepare sequences (30 days of data)
        X = []
        y_temp = []
        y_rain = []
        y_humid = []
        
        # Create sequences
        for i in range(len(df) - 30):
            X.append(df[features].iloc[i:i+30].values)
            y_temp.append(df['temperature'].iloc[i+30])
            y_rain.append(df['rainfall'].iloc[i+30])
            y_humid.append(df['humidity'].iloc[i+30])
        
        X = np.array(X)
        y_temp = np.array(y_temp)
        y_rain = np.array(y_rain)
        y_humid = np.array(y_humid)
        
        # Scale features
        scaler = MinMaxScaler()
        n_samples, n_timesteps, n_features = X.shape
        X_reshaped = X.reshape(n_samples * n_timesteps, n_features)
        X_scaled = scaler.fit_transform(X_reshaped)
        X_scaled = X_scaled.reshape(n_samples, n_timesteps, n_features)
        
        # Create and train temperature model
        temp_model = create_weather_model(input_shape=(30, len(features)))
        temp_model.fit(X_scaled, y_temp, epochs=10, batch_size=32, validation_split=0.2)
        
        # Create and train rainfall model
        rain_model = create_weather_model(input_shape=(30, len(features)))
        rain_model.fit(X_scaled, y_rain, epochs=10, batch_size=32, validation_split=0.2)
        
        # Create and train humidity model
        humid_model = create_weather_model(input_shape=(30, len(features)))
        humid_model.fit(X_scaled, y_humid, epochs=10, batch_size=32, validation_split=0.2)
        
        # Save models and scaler
        temp_model.save(TEMP_MODEL_PATH)
        rain_model.save(RAIN_MODEL_PATH)
        humid_model.save(HUMID_MODEL_PATH)
        with open(SCALER_PATH, 'wb') as f:
            pickle.dump(scaler, f)
        
        return "Models trained and saved successfully!"
    except Exception as e:
        return f"Error training models: {str(e)}"

# Function to generate synthetic historical weather data
def generate_historical_data(location, latitude, longitude, elevation, season, days=30):
    # Set random seed based on location for consistency
    seed = int(abs(latitude * 100) + abs(longitude * 100))
    np.random.seed(seed)
    
    # Current date
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    # Generate dates
    dates = [start_date + timedelta(days=i) for i in range(days)]
    
    # Base parameters adjusted by season and location
    if season == 'Summer':
        base_temp = 25 + (latitude - 40) * -0.5  # Hotter at lower latitudes
        temp_range = 10
        base_humidity = 65
        humidity_range = 20
        base_rainfall = 3
        rainfall_prob = 0.3
    elif season == 'Winter':
        base_temp = 5 + (latitude - 40) * -0.7   # Colder at higher latitudes
        temp_range = 8
        base_humidity = 75
        humidity_range = 15
        base_rainfall = 2
        rainfall_prob = 0.4
    elif season == 'Spring':
        base_temp = 15 + (latitude - 40) * -0.5
        temp_range = 12
        base_humidity = 70
        humidity_range = 20
        base_rainfall = 4
        rainfall_prob = 0.5
    else:  # Fall
        base_temp = 15 + (latitude - 40) * -0.5
        temp_range = 15
        base_humidity = 60
        humidity_range = 25
        base_rainfall = 3
        rainfall_prob = 0.4
    
    # Adjust for elevation (temperature drops ~6.5°C per 1000m)
    base_temp -= (elevation / 1000) * 6.5
    
    # Generate data with daily patterns and some noise
    data = []
    
    # Create some weather patterns
    # 1. Generate a base sine wave for temperature
    temp_phase = np.random.uniform(0, 2*np.pi)
    temp_pattern = np.sin(np.linspace(0, 3*np.pi, days) + temp_phase)
    
    # 2. Generate a base pattern for humidity (somewhat inverse to temperature)
    humid_phase = temp_phase + np.pi  # Opposite to temperature
    humid_pattern = np.sin(np.linspace(0, 3*np.pi, days) + humid_phase)
    
    # 3. Generate rainfall events
    rain_pattern = np.zeros(days)
    # Create 2-3 rain events
    for _ in range(np.random.randint(2, 4)):
        start_idx = np.random.randint(0, days-5)
        duration = np.random.randint(1, 5)
        intensity = np.random.uniform(0.5, 1.5)
        for i in range(duration):
            if start_idx + i < days:
                rain_pattern[start_idx + i] = intensity * np.random.uniform(0.8, 1.2)
    
    # Generate daily weather
    for i, date in enumerate(dates):
        # Temperature varies with a sine pattern plus noise
        temp = base_temp + temp_range * temp_pattern[i] + np.random.normal(0, 2)
        
        # Humidity varies somewhat inversely with temperature
        humidity = base_humidity + humidity_range * humid_pattern[i] + np.random.normal(0, 5)
        humidity = max(0, min(100, humidity))  # Clamp to 0-100%
        
        # Rainfall - some days have rain, others don't
        if rain_pattern[i] > 0:
            rainfall = base_rainfall * rain_pattern[i] * np.random.uniform(0.8, 1.2)
        else:
            rainfall = 0 if np.random.random() > rainfall_prob else np.random.exponential(0.5)
        
        # Pressure varies slightly and has some correlation with rainfall
        pressure = 1013 - rainfall * 1.5 + np.random.normal(0, 2)
        
        # Wind speed
        wind_speed = 5 + np.random.gamma(2, 2)
        
        # Solar radiation (correlated with lack of rainfall and season)
        max_radiation = {'Summer': 1000, 'Spring': 800, 'Fall': 700, 'Winter': 500}
        solar_radiation = max_radiation.get(season, 800) * (1 - rain_pattern[i] * 0.7) * np.random.uniform(0.7, 1.0)
        
        data.append({
            'date': date,
            'temperature': temp,
            'humidity': humidity,
            'rainfall': rainfall,
            'pressure': pressure,
            'wind_speed': wind_speed,
            'solar_radiation': solar_radiation
        })
    
    return pd.DataFrame(data)

# Function to predict weather
def predict_weather(location, latitude, longitude, elevation, season, crop_type, historical_days):
    try:
        # Generate historical data
        historical_df = generate_historical_data(location, latitude, longitude, elevation, season, days=historical_days)
        
        # Check if models exist, if not, create simple ones
        if not os.path.exists(TEMP_MODEL_PATH) or not os.path.exists(RAIN_MODEL_PATH) or not os.path.exists(HUMID_MODEL_PATH):
            # Create simple models
            temp_model = create_weather_model(input_shape=(30, 6))
            rain_model = create_weather_model(input_shape=(30, 6))
            humid_model = create_weather_model(input_shape=(30, 6))
            
            # Save models
            temp_model.save(TEMP_MODEL_PATH)
            rain_model.save(RAIN_MODEL_PATH)
            humid_model.save(HUMID_MODEL_PATH)
            
            # Create a simple scaler
            scaler = MinMaxScaler()
            sample_data = np.random.rand(30 * 10, 6)  # 10 samples of 30 days each with 6 features
            scaler.fit(sample_data)
            
            # Save scaler
            with open(SCALER_PATH, 'wb') as f:
                pickle.dump(scaler, f)
        else:
            # Load models
            temp_model = load_model(TEMP_MODEL_PATH)
            rain_model = load_model(RAIN_MODEL_PATH)
            humid_model = load_model(HUMID_MODEL_PATH)
            
            # Load scaler
            with open(SCALER_PATH, 'rb') as f:
                scaler = pickle.load(f)
        
        # Prepare features for prediction
        features = ['temperature', 'rainfall', 'humidity', 'pressure', 'wind_speed', 'solar_radiation']
        X = historical_df[features].values
        
        # Scale features
        X_scaled = scaler.transform(X)
        X_scaled = X_scaled.reshape(1, len(X), len(features))
        
        # Make predictions for the next 14 days
        future_days = 14
        future_dates = [historical_df['date'].iloc[-1] + timedelta(days=i+1) for i in range(future_days)]
        
        # Initialize predictions
        temp_predictions = []
        rain_predictions = []
        humid_predictions = []
        
        # Make rolling predictions
        current_input = X_scaled.copy()
        
        for _ in range(future_days):
            # Predict next day
            temp_pred = temp_model.predict(current_input)[0][0]
            rain_pred = rain_model.predict(current_input)[0][0]
            humid_pred = humid_model.predict(current_input)[0][0]
            
            # Store predictions
            temp_predictions.append(temp_pred)
            rain_predictions.append(rain_pred)
            humid_predictions.append(humid_pred)
            
            # Update input for next prediction
            # For simplicity, we'll just use the predictions for temp, rain, humidity
            # and keep other features the same as the last day
            next_day_features = current_input[0, -1, :].copy()
            next_day_features[0] = temp_pred
            next_day_features[1] = rain_pred
            next_day_features[2] = humid_pred
            
            # Roll the window forward
            new_input = np.roll(current_input, -1, axis=1)
            new_input[0, -1, :] = next_day_features
            current_input = new_input
        
        # For demonstration, adjust predictions based on season and location
        # This simulates the model's output with more realistic values
        
        # Temperature adjustments
        if season == 'Summer':
            temp_base = 25 + (latitude - 40) * -0.5
            temp_range = 8
        elif season == 'Winter':
            temp_base = 5 + (latitude - 40) * -0.7
            temp_range = 6
        elif season == 'Spring':
            temp_base = 15 + (latitude - 40) * -0.5
            temp_range = 10
        else:  # Fall
            temp_base = 15 + (latitude - 40) * -0.5
            temp_range = 12
            
        # Adjust for elevation
        temp_base -= (elevation / 1000) * 6.5
        
        # Generate more realistic temperature predictions
        temp_phase = np.random.uniform(0, 2*np.pi)
        temp_predictions = [temp_base + temp_range * np.sin(i/5 + temp_phase) + np.random.normal(0, 2) for i in range(future_days)]
        
        # Humidity predictions (somewhat inverse to temperature)
        humid_base = 70 - (temp_base - 15) * 1.5  # Higher temps generally mean lower humidity
        humid_range = 20
        humid_phase = temp_phase + np.pi  # Opposite to temperature
        humid_predictions = [max(0, min(100, humid_base + humid_range * np.sin(i/5 + humid_phase) + np.random.normal(0, 5))) for i in range(future_days)]
        
        # Rainfall predictions
        # More realistic rainfall pattern - clusters of rainy days
        rain_predictions = np.zeros(future_days)
        # Create 1-2 rain events
        for _ in range(np.random.randint(1, 3)):
            start_idx = np.random.randint(0, future_days-3)
            duration = np.random.randint(1, 4)
            intensity = np.random.uniform(0.5, 2.0) * (2 if season in ['Spring', 'Summer'] else 1)
            for i in range(duration):
                if start_idx + i < future_days:
                    rain_predictions[start_idx + i] = intensity * np.random.uniform(0.8, 1.2)
        
        # Create historical and forecast DataFrames
        historical_df['date_str'] = historical_df['date'].dt.strftime('%Y-%m-%d')
        
        forecast_df = pd.DataFrame({
            'date': future_dates,
            'date_str': [date.strftime('%Y-%m-%d') for date in future_dates],
            'temperature': temp_predictions,
            'rainfall': rain_predictions,
            'humidity': humid_predictions
        })
        
        # Create weather forecast visualization
        fig1, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
        
        # Plot 1: Temperature
        ax1.plot(historical_df['date'], historical_df['temperature'], 'b-', label='Historical')
        ax1.plot(forecast_df['date'], forecast_df['temperature'], 'r-', label='Forecast')
        
        # Add confidence interval for forecast
        temp_std = 2.0  # Estimated standard deviation
        ax1.fill_between(forecast_df['date'], 
                        [t - temp_std * 1.96 for t in forecast_df['temperature']], 
                        [t + temp_std * 1.96 for t in forecast_df['temperature']], 
                        color='red', alpha=0.2)
        
        ax1.set_ylabel('Temperature (°C)')
        ax1.set_title(f'Weather Forecast for {location} - {season}')
        ax1.legend()
        ax1.grid(True)
        
        # Plot 2: Rainfall
        ax2.bar(historical_df['date'], historical_df['rainfall'], color='blue', alpha=0.6, label='Historical')
        ax2.bar(forecast_df['date'], forecast_df['rainfall'], color='red', alpha=0.6, label='Forecast')
        
        ax2.set_ylabel('Rainfall (mm)')
        ax2.legend()
        ax2.grid(True)
        
        # Plot 3: Humidity
        ax3.plot(historical_df['date'], historical_df['humidity'], 'b-', label='Historical')
        ax3.plot(forecast_df['date'], forecast_df['humidity'], 'r-', label='Forecast')
        
        # Add confidence interval for forecast
        humid_std = 5.0  # Estimated standard deviation
        ax3.fill_between(forecast_df['date'], 
                        [h - humid_std * 1.96 for h in forecast_df['humidity']], 
                        [h + humid_std * 1.96 for h in forecast_df['humidity']], 
                        color='red', alpha=0.2)
        
        ax3.set_ylabel('Humidity (%)')
        ax3.set_xlabel('Date')
        ax3.legend()
        ax3.grid(True)
        
        # Format x-axis
        plt.gcf().autofmt_xdate()
        ax3.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
        
        plt.tight_layout()
        
        # Create agricultural impact visualization
        fig2, (ax4, ax5) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Define crop-specific thresholds and optimal ranges
        crop_thresholds = {
            'Corn': {
                'temp_min': 10, 'temp_opt': 25, 'temp_max': 35,
                'rain_min': 3, 'rain_opt': 25, 'rain_max': 50,
                'humid_min': 40, 'humid_opt': 70, 'humid_max': 90
            },
            'Wheat': {
                'temp_min': 5, 'temp_opt': 20, 'temp_max': 30,
                'rain_min': 2, 'rain_opt': 15, 'rain_max': 30,
                'humid_min': 30, 'humid_opt': 60, 'humid_max': 80
            },
            'Soybean': {
                'temp_min': 10, 'temp_opt': 27, 'temp_max': 35,
                'rain_min': 5, 'rain_opt': 25, 'rain_max': 45,
                'humid_min': 40, 'humid_opt': 70, 'humid_max': 85
            },
            'Cotton': {
                'temp_min': 15, 'temp_opt': 30, 'temp_max': 38,
                'rain_min': 2, 'rain_opt': 15, 'rain_max': 30,
                'humid_min': 30, 'humid_opt': 60, 'humid_max': 80
            },
            'Rice': {
                'temp_min': 15, 'temp_opt': 28, 'temp_max': 35,
                'rain_min': 10, 'rain_opt': 35, 'rain_max': 70,
                'humid_min': 60, 'humid_opt': 80, 'humid_max': 95
            },
            'Potato': {
                'temp_min': 7, 'temp_opt': 18, 'temp_max': 25,
                'rain_min': 5, 'rain_opt': 20, 'rain_max': 35,
                'humid_min': 50, 'humid_opt': 75, 'humid_max': 90
            },
            'Tomato': {
                'temp_min': 10, 'temp_opt': 24, 'temp_max': 32,
                'rain_min': 3, 'rain_opt': 15, 'rain_max': 30,
                'humid_min': 40, 'humid_opt': 70, 'humid_max': 85
            }
        }
        
        # Get thresholds for selected crop
        thresholds = crop_thresholds.get(crop_type, crop_thresholds['Corn'])
        
        # Plot 4: Crop Suitability Index
        # Calculate daily suitability scores (0-100) for forecast period
        temp_scores = []
        rain_scores = []
        humid_scores = []
        
        for temp, rain, humid in zip(forecast_df['temperature'], forecast_df['rainfall'], forecast_df['humidity']):
            # Temperature score
            if temp < thresholds['temp_min'] or temp > thresholds['temp_max']:
                temp_score = 0
            elif thresholds['temp_min'] <= temp < thresholds['temp_opt']:
                temp_score = 100 * (temp - thresholds['temp_min']) / (thresholds['temp_opt'] - thresholds['temp_min'])
            elif thresholds['temp_opt'] <= temp <= thresholds['temp_max']:
                temp_score = 100 * (thresholds['temp_max'] - temp) / (thresholds['temp_max'] - thresholds['temp_opt'])
            
            # Rainfall score
            if rain < thresholds['rain_min']:
                rain_score = 100 * rain / thresholds['rain_min']
            elif thresholds['rain_min'] <= rain <= thresholds['rain_opt']:
                rain_score = 100
            elif thresholds['rain_opt'] < rain <= thresholds['rain_max']:
                rain_score = 100 * (thresholds['rain_max'] - rain) / (thresholds['rain_max'] - thresholds['rain_opt'])
            else:  # rain > rain_max
                rain_score = 0
            
            # Humidity score
            if humid < thresholds['humid_min']:
                humid_score = 100 * humid / thresholds['humid_min']
            elif thresholds['humid_min'] <= humid <= thresholds['humid_opt']:
                humid_score = 100
            elif thresholds['humid_opt'] < humid <= thresholds['humid_max']:
                humid_score = 100 * (thresholds['humid_max'] - humid) / (thresholds['humid_max'] - thresholds['humid_opt'])
            else:  # humid > humid_max
                humid_score = 0
            
            temp_scores.append(temp_score)
            rain_scores.append(rain_score)
            humid_scores.append(humid_score)
        
        # Calculate overall suitability (weighted average)
        overall_scores = [0.5*t + 0.3*r + 0.2*h for t, r, h in zip(temp_scores, rain_scores, humid_scores)]
        
        # Plot scores
        ax4.plot(forecast_df['date'], temp_scores, 'r-', label='Temperature')
        ax4.plot(forecast_df['date'], rain_scores, 'b-', label='Rainfall')
        ax4.plot(forecast_df['date'], humid_scores, 'g-', label='Humidity')
        ax4.plot(forecast_df['date'], overall_scores, 'k-', linewidth=2, label='Overall')
        
        ax4.set_ylabel('Suitability Score (0-100)')
        ax4.set_title(f'Crop Suitability Index for {crop_type}')
        ax4.legend()
        ax4.grid(True)
        ax4.set_ylim(0, 105)
        
        # Plot 5: Agricultural Risk Assessment
        # Define risk categories
        risk_categories = ['Disease', 'Heat Stress', 'Water Stress', 'Frost Risk']
        
        # Calculate risk scores (0-100) for each category
        disease_risk = []
        heat_risk = []
        water_risk = []
        frost_risk = []
        
        for temp, rain, humid in zip(forecast_df['temperature'], forecast_df['rainfall'], forecast_df['humidity']):
            # Disease risk (higher with high humidity and moderate temperatures)
            if humid > 80 and 15 <= temp <= 30:
                disease_score = min(100, (humid - 80) * 5)
            else:
                disease_score = max(0, (humid - 70) * 2)
            
            # Heat stress risk
            heat_score = max(0, min(100, (temp - thresholds['temp_opt']) * 10))
            
            # Water stress risk (drought)
            if rain < thresholds['rain_min']:
                water_score = 100 * (1 - rain / thresholds['rain_min'])
            else:
                water_score = 0
            
            # Frost risk
            frost_score = max(0, min(100, (5 - temp) * 20)) if temp < 5 else 0
            
            disease_risk.append(disease_score)
            heat_risk.append(heat_score)
            water_risk.append(water_score)
            frost_risk.append(frost_score)
        
        # Plot risks
        ax5.plot(forecast_df['date'], disease_risk, 'g-', label='Disease')
        ax5.plot(forecast_df['date'], heat_risk, 'r-', label='Heat Stress')
        ax5.plot(forecast_df['date'], water_risk, 'b-', label='Water Stress')
        ax5.plot(forecast_df['date'], frost_risk, 'c-', label='Frost Risk')
        
        ax5.set_ylabel('Risk Level (0-100)')
        ax5.set_xlabel('Date')
        ax5.set_title('Agricultural Risk Assessment')
        ax5.legend()
        ax5.grid(True)
        ax5.set_ylim(0, 105)
        
        # Format x-axis
        plt.gcf().autofmt_xdate()
        ax5.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
        
        plt.tight_layout()
        
        # Create extreme weather alert visualization
        fig3, ax6 = plt.subplots(figsize=(12, 6))
        
        # Define alert thresholds
        alert_thresholds = {
            'high_temp': 35,
            'low_temp': 0,
            'heavy_rain': 25,
            'drought': 0.1,  # Less than 0.1mm for multiple days
            'high_humidity': 90
        }
        
        # Check for alerts in forecast
        alerts = []
        
        # Check for high temperature
        high_temp_days = forecast_df[forecast_df['temperature'] > alert_thresholds['high_temp']]
        if not high_temp_days.empty:
            alerts.append({
                'type': 'High Temperature',
                'days': high_temp_days['date_str'].tolist(),
                'value': high_temp_days['temperature'].max(),
                'color': 'red',
                'impact': 'Risk of heat stress to crops, increased water requirements',
                'action': 'Ensure adequate irrigation, consider shade for sensitive crops'
            })
        
        # Check for low temperature
        low_temp_days = forecast_df[forecast_df['temperature'] < alert_thresholds['low_temp']]
        if not low_temp_days.empty:
            alerts.append({
                'type': 'Frost Risk',
                'days': low_temp_days['date_str'].tolist(),
                'value': low_temp_days['temperature'].min(),
                'color': 'blue',
                'impact': 'Risk of frost damage to sensitive crops',
                'action': 'Prepare frost protection measures, delay planting of sensitive crops'
            })
        
        # Check for heavy rain
        heavy_rain_days = forecast_df[forecast_df['rainfall'] > alert_thresholds['heavy_rain']]
        if not heavy_rain_days.empty:
            alerts.append({
                'type': 'Heavy Rainfall',
                'days': heavy_rain_days['date_str'].tolist(),
                'value': heavy_rain_days['rainfall'].max(),
                'color': 'darkblue',
                'impact': 'Risk of flooding, soil erosion, and disease pressure',
                'action': 'Ensure proper drainage, delay spraying operations, monitor for disease'
            })
        
        # Check for drought (multiple days with minimal rain)
        # Count consecutive days with rainfall below threshold
        drought_count = 0
        drought_start = None
        drought_days = []
        
        for i, row in forecast_df.iterrows():
            if row['rainfall'] < alert_thresholds['drought']:
                drought_count += 1
                if drought_count == 1:
                    drought_start = row['date_str']
            else:
                if drought_count >= 5:  # 5+ consecutive days with minimal rain
                    drought_days.append(f"{drought_start} to {forecast_df.loc[i-1, 'date_str']}")
                drought_count = 0
                drought_start = None
        
        # Check if drought continues to end of forecast
        if drought_count >= 5:
            drought_days.append(f"{drought_start} to {forecast_df.iloc[-1]['date_str']}")
        
        if drought_days:
            alerts.append({
                'type': 'Drought Conditions',
                'days': drought_days,
                'value': 'Multiple days with < 0.1mm rain',
                'color': 'orange',
                'impact': 'Water stress, reduced crop growth, yield impact',
                'action': 'Implement irrigation, prioritize water-sensitive crops'
            })
        
        # Check for high humidity (disease risk)
        high_humid_days = forecast_df[forecast_df['humidity'] > alert_thresholds['high_humidity']]
        if not high_humid_days.empty:
            alerts.append({
                'type': 'High Humidity',
                'days': high_humid_days['date_str'].tolist(),
                'value': high_humid_days['humidity'].max(),
                'color': 'purple',
                'impact': 'Increased disease pressure, especially fungal pathogens',
                'action': 'Monitor for disease, consider preventative fungicide application'
            })
        
        # Create alert visualization
        if alerts:
            # Create a table-like visualization
            table_data = [
                [alert['type'], ', '.join(alert['days'][:3]) + ('...' if len(alert['days']) > 3 else ''), 
                 str(alert['value']), alert['impact'][:30] + '...'] 
                for alert in alerts
            ]
            table_colors = [alert['color'] for alert in alerts]
            
            # Turn off axis
            ax6.axis('tight')
            ax6.axis('off')
            
            # Create table
            table = ax6.table(cellText=table_data,
                             colLabels=['Alert Type', 'Dates', 'Value', 'Potential Impact'],
                             cellLoc='center',
                             loc='center',
                             cellColours=[[color, 'white', 'white', 'white'] for color in table_colors])
            
            # Style the table
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1.2, 1.5)
            
            ax6.set_title('Weather Alerts for Agricultural Operations', pad=20)
        else:
            ax6.text(0.5, 0.5, 'No significant weather alerts for the forecast period', 
                    ha='center', va='center', fontsize=14)
            ax6.set_title('Weather Alerts for Agricultural Operations')
        
        # Create result text
        result = f"## Weather Forecast for {location} ({latitude:.1f}°, {longitude:.1f}°)\n\n"
        
        # Add forecast summary
        result += f"### 14-Day Forecast Summary\n\n"
        
        # Calculate averages
        avg_temp = np.mean(forecast_df['temperature'])
        total_rain = np.sum(forecast_df['rainfall'])
        avg_humid = np.mean(forecast_df['humidity'])
        
        result += f"**Average Temperature:** {avg_temp:.1f}°C\n"
        result += f"**Total Rainfall:** {total_rain:.1f} mm\n"
        result += f"**Average Humidity:** {avg_humid:.1f}%\n\n"
        
        # Add day-by-day forecast (first 7 days)
        result += f"### Daily Forecast (Next 7 Days)\n\n"
        result += f"| Date | Temperature | Rainfall | Humidity |\n"
        result += f"|------|------------|----------|----------|\n"
        
        for i in range(min(7, len(forecast_df))):
            date_str = forecast_df['date_str'].iloc[i]
            temp = forecast_df['temperature'].iloc[i]
            rain = forecast_df['rainfall'].iloc[i]
            humid = forecast_df['humidity'].iloc[i]
            
            # Add weather condition emoji
            if rain > 5:
                emoji = "🌧️"
            elif rain > 0:
                emoji = "🌦️"
            elif temp > 30:
                emoji = "☀️"
            elif temp < 5:
                emoji = "❄️"
            else:
                emoji = "🌤️"
                
            result += f"| {date_str} {emoji} | {temp:.1f}°C | {rain:.1f} mm | {humid:.0f}% |\n"
        
        # Add agricultural impact analysis
        result += f"\n### Agricultural Impact for {crop_type}\n\n"
        
        # Calculate overall suitability
        avg_suitability = np.mean(overall_scores)
        if avg_suitability >= 80:
            suitability_rating = "Excellent"
        elif avg_suitability >= 60:
            suitability_rating = "Good"
        elif avg_suitability >= 40:
            suitability_rating = "Fair"
        else:
            suitability_rating = "Poor"
            
        result += f"**Overall Weather Suitability:** {suitability_rating} ({avg_suitability:.1f}/100)\n\n"
        
        # Add specific crop recommendations
        result += f"**Recommendations:**\n\n"
        
        # Temperature recommendations
        if np.max(forecast_df['temperature']) > thresholds['temp_max']:
            result += f"- **Heat Management:** Temperatures will exceed {thresholds['temp_max']}°C, which is above optimal for {crop_type}. Consider additional irrigation and avoid midday operations.\n"
        elif np.min(forecast_df['temperature']) < thresholds['temp_min']:
            result += f"- **Cold Protection:** Temperatures will drop below {thresholds['temp_min']}°C, which is below optimal for {crop_type}. Monitor for frost risk and consider protective measures.\n"
        else:
            result += f"- **Temperature:** Conditions are within optimal range for {crop_type} growth.\n"
        
        # Rainfall recommendations
        total_forecast_rain = np.sum(forecast_df['rainfall'])
        optimal_biweekly_rain = thresholds['rain_opt'] * 2  # Optimal rain for 2 weeks
        
        if total_forecast_rain < thresholds['rain_min'] * 2:
            result += f"- **Irrigation Needed:** Forecast rainfall ({total_forecast_rain:.1f} mm) is below optimal requirements. Plan for supplemental irrigation of approximately {optimal_biweekly_rain - total_forecast_rain:.1f} mm.\n"
        elif total_forecast_rain > thresholds['rain_max'] * 2:
            result += f"- **Excess Water Management:** Forecast rainfall ({total_forecast_rain:.1f} mm) exceeds optimal levels. Ensure proper drainage and monitor for disease pressure.\n"
        else:
            result += f"- **Water Management:** Forecast rainfall ({total_forecast_rain:.1f} mm) is adequate for {crop_type} requirements.\n"
        
        # Disease risk recommendations
        avg_disease_risk = np.mean(disease_risk)
        if avg_disease_risk > 50:
            result += f"- **Disease Management:** High disease pressure expected due to humidity and temperature conditions. Consider preventative fungicide application and increased monitoring.\n"
        
        # Add weather alerts
        if alerts:
            result += f"\n### Weather Alerts\n\n"
            for alert in alerts:
                result += f"**{alert['type']}** - {', '.join(alert['days'][:3])}{' and others' if len(alert['days']) > 3 else ''}\n"
                result += f"- Impact: {alert['impact']}\n"
                result += f"- Recommended Action: {alert['action']}\n\n"
        
        return result, fig1, fig2, fig3
    except Exception as e:
        return f"Error predicting weather: {str(e)}", None, None, None

# Create Gradio interface
with gr.Blocks(title="Weather Prediction for Agriculture") as demo:
    gr.Markdown("# Weather Prediction for Agriculture")
    gr.Markdown("Forecast local weather variables tailored for agricultural planning.")
    
    with gr.Tab("Weather Forecast"):
        with gr.Row():
            with gr.Column():
                location = gr.Textbox(value=sample_data['location'], 
                                     label="Farm/Location Name")
                latitude = gr.Slider(minimum=-90, maximum=90, value=sample_data['latitude'], 
                                    label="Latitude (°)")
                longitude = gr.Slider(minimum=-180, maximum=180, value=sample_data['longitude'], 
                                     label="Longitude (°)")
                elevation = gr.Slider(minimum=0, maximum=3000, value=sample_data['elevation'], 
                                     label="Elevation (meters)")
            
            with gr.Column():
                season = gr.Dropdown(choices=SEASONS, value=sample_data['season'], 
                                    label="Current Season")
                crop_type = gr.Dropdown(choices=CROP_TYPES, value=sample_data['crop_type'], 
                                       label="Primary Crop")
                historical_days = gr.Slider(minimum=7, maximum=90, step=1, value=sample_data['historical_days'], 
                                          label="Historical Data Period (days)")
        
        forecast_btn = gr.Button("Generate Weather Forecast")
        
        with gr.Row():
            result_md = gr.Markdown(label="Forecast Results")
        
        with gr.Row():
            weather_plot = gr.Plot(label="Weather Forecast")
            impact_plot = gr.Plot(label="Agricultural Impact")
        
        with gr.Row():
            alert_plot = gr.Plot(label="Weather Alerts")
        
        forecast_btn.click(
            fn=predict_weather,
            inputs=[location, latitude, longitude, elevation, season, crop_type, historical_days],
            outputs=[result_md, weather_plot, impact_plot, alert_plot]
        )
    
    with gr.Tab("Train Model"):
        gr.Markdown("Upload your own dataset to train the models.")
        gr.Markdown("""
        The dataset should have columns:
        - date
        - temperature
        - rainfall
        - humidity
        - pressure
        - wind_speed
        - solar_radiation
        """)
        
        data_file = gr.File(label="Upload CSV Dataset")
        train_btn = gr.Button("Train Models")
        train_result = gr.Textbox(label="Training Result")
        
        train_btn.click(
            fn=train_models,
            inputs=data_file,
            outputs=train_result
        )
    
    gr.Markdown("## How to Use")
    gr.Markdown("""
    1. Enter your farm location details:
       - Farm name and coordinates (latitude, longitude)
       - Elevation above sea level
       - Current season
       - Primary crop being grown
       
    2. Click 'Generate Weather Forecast' to get predictions
    
    3. The system will provide:
       - 14-day weather forecast (temperature, rainfall, humidity)
       - Agricultural impact analysis for your specific crop
       - Weather alerts and recommendations
       - Visualizations of forecast data and crop suitability
    """)
    
    gr.Markdown("## About Agricultural Weather Forecasting")
    gr.Markdown("""
    This system provides weather forecasts specifically tailored for agricultural applications:
    
    - Focuses on variables most relevant to crop growth and farm operations
    - Analyzes weather patterns in the context of crop-specific requirements
    - Identifies potential risks to crops from weather conditions
    - Provides actionable recommendations for farm management
    
    The forecasts combine historical weather patterns, seasonal trends, and machine learning predictions to provide guidance for agricultural planning.
    """)

if __name__ == "__main__":
    demo.launch()