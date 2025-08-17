import gradio as gr
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta

# Path to save/load the model
MODEL_PATH = "irrigation_model.pkl"
SCALER_PATH = "scaler.pkl"

# Sample data for demonstration
sample_data = {
    'soil_moisture': 25,
    'temperature': 28,
    'humidity': 65,
    'wind_speed': 5,
    'solar_radiation': 700,
    'crop_type': 'Corn',
    'growth_stage': 'Vegetative',
    'last_irrigation': 3,
    'rainfall_forecast': 0
}

# Crop types and growth stages for the interface
CROP_TYPES = ['Corn', 'Wheat', 'Soybean', 'Cotton', 'Rice', 'Potato', 'Tomato']
GROWTH_STAGES = ['Germination', 'Vegetative', 'Flowering', 'Fruiting', 'Maturity']

# Function to train the model
def train_model(data_path):
    try:
        # Load data
        df = pd.read_csv(data_path)
        
        # Assuming the dataset has these columns
        # Adjust according to your actual dataset
        X = df[['soil_moisture', 'temperature', 'humidity', 'wind_speed', 
                'solar_radiation', 'crop_type_encoded', 'growth_stage_encoded', 
                'last_irrigation', 'rainfall_forecast']]
        y = df[['irrigation_amount', 'days_to_next']]
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train model
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_scaled, y)
        
        # Save model and scaler
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(model, f)
        with open(SCALER_PATH, 'wb') as f:
            pickle.dump(scaler, f)
        
        return "Model trained and saved successfully!"
    except Exception as e:
        return f"Error training model: {str(e)}"

# Function to encode categorical variables
def encode_categorical(crop_type, growth_stage):
    # Simple encoding for demonstration
    crop_encoding = {crop: i for i, crop in enumerate(CROP_TYPES)}
    stage_encoding = {stage: i for i, stage in enumerate(GROWTH_STAGES)}
    
    return crop_encoding.get(crop_type, 0), stage_encoding.get(growth_stage, 0)

# Function to make predictions
def predict_irrigation(soil_moisture, temperature, humidity, wind_speed, 
                      solar_radiation, crop_type, growth_stage, 
                      last_irrigation, rainfall_forecast):
    try:
        # Check if model exists, if not, create a simple one
        if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
            # Create a simple model for demonstration
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            scaler = StandardScaler()
            
            # Sample training data (simplified for demonstration)
            # Features: soil_moisture, temperature, humidity, wind_speed, solar_radiation, 
            #           crop_type_encoded, growth_stage_encoded, last_irrigation, rainfall_forecast
            X_train = np.array([
                [25, 28, 65, 5, 700, 0, 1, 3, 0],  # Corn, Vegetative
                [30, 25, 70, 3, 650, 0, 2, 4, 5],  # Corn, Flowering
                [20, 30, 60, 7, 750, 1, 1, 2, 0],  # Wheat, Vegetative
                [35, 22, 75, 4, 600, 2, 3, 5, 10], # Soybean, Fruiting
                [15, 32, 55, 8, 800, 3, 0, 1, 0],  # Cotton, Germination
            ])
            # Target: irrigation_amount (mm), days_to_next
            y_train = np.array([
                [15, 2],  # 15mm, irrigate again in 2 days
                [10, 3],  # 10mm, irrigate again in 3 days
                [20, 1],  # 20mm, irrigate again in 1 day
                [5, 4],   # 5mm, irrigate again in 4 days
                [25, 1],  # 25mm, irrigate again in 1 day
            ])
            
            # Fit the model
            model.fit(X_train, y_train)
            
            # Save model and scaler
            with open(MODEL_PATH, 'wb') as f:
                pickle.dump(model, f)
            with open(SCALER_PATH, 'wb') as f:
                pickle.dump(scaler, f)
                
            # Initialize scaler with the training data
            scaler.fit(X_train)
        else:
            # Load model and scaler
            with open(MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
            with open(SCALER_PATH, 'rb') as f:
                scaler = pickle.load(f)
        
        # Encode categorical variables
        crop_encoded, stage_encoded = encode_categorical(crop_type, growth_stage)
        
        # Prepare input data
        input_data = np.array([[
            soil_moisture, temperature, humidity, wind_speed, 
            solar_radiation, crop_encoded, stage_encoded, 
            last_irrigation, rainfall_forecast
        ]])
        
        # Scale input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        
        # Extract predictions
        irrigation_amount = prediction[0]
        days_to_next = int(round(prediction[1]))
        
        # Calculate water savings
        # Assume traditional irrigation would use a fixed amount based on crop type
        traditional_amount = {
            'Corn': 25,
            'Wheat': 20,
            'Soybean': 22,
            'Cotton': 30,
            'Rice': 35,
            'Potato': 28,
            'Tomato': 26
        }.get(crop_type, 25)  # Default to 25mm if crop not found
        
        water_saved = traditional_amount - irrigation_amount
        percent_saved = (water_saved / traditional_amount) * 100 if traditional_amount > 0 else 0
        
        # Calculate next irrigation date
        next_date = datetime.now() + timedelta(days=days_to_next)
        next_date_str = next_date.strftime("%A, %B %d")
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Irrigation recommendation
        ax1.bar(['Traditional', 'Precision'], [traditional_amount, irrigation_amount], 
                color=['lightgray', 'green'])
        ax1.set_ylabel('Water Amount (mm)')
        ax1.set_title('Irrigation Recommendation')
        
        # Add water savings annotation
        if water_saved > 0:
            ax1.annotate(f'Save {water_saved:.1f}mm ({percent_saved:.1f}%)', 
                        xy=(1, irrigation_amount), 
                        xytext=(1.2, irrigation_amount + 5),
                        arrowprops=dict(facecolor='green', shrink=0.05))
        
        # Plot 2: Soil moisture forecast
        days = list(range(days_to_next + 1))
        
        # Simulate soil moisture depletion
        depletion_rate = 5  # mm per day
        moisture_levels = [soil_moisture]
        for i in range(1, days_to_next + 1):
            # Account for rainfall
            rain_effect = rainfall_forecast if i == 1 else 0
            new_moisture = max(0, moisture_levels[-1] - depletion_rate + rain_effect)
            moisture_levels.append(new_moisture)
        
        # Add critical threshold line
        critical_threshold = {
            'Corn': 15,
            'Wheat': 12,
            'Soybean': 14,
            'Cotton': 18,
            'Rice': 20,
            'Potato': 16,
            'Tomato': 15
        }.get(crop_type, 15)
        
        ax2.plot(days, moisture_levels, 'b-', marker='o')
        ax2.axhline(y=critical_threshold, color='r', linestyle='--', label='Critical Threshold')
        
        # Add next irrigation marker
        ax2.axvline(x=days_to_next, color='g', linestyle='--', label='Next Irrigation')
        
        ax2.set_xlabel('Days')
        ax2.set_ylabel('Soil Moisture (%)')
        ax2.set_title('Soil Moisture Forecast')
        ax2.legend()
        
        plt.tight_layout()
        
        # Create result text
        result = f"## Irrigation Recommendation\n\n"
        result += f"**Recommended irrigation amount:** {irrigation_amount:.1f} mm\n\n"
        result += f"**Next irrigation:** {days_to_next} days from now ({next_date_str})\n\n"
        result += f"**Water savings:** {water_saved:.1f} mm ({percent_saved:.1f}% less than traditional)\n\n"
        
        result += f"## Field Conditions\n\n"
        result += f"**Current soil moisture:** {soil_moisture}%\n"
        result += f"**Critical threshold for {crop_type}:** {critical_threshold}%\n"
        result += f"**Crop:** {crop_type} ({growth_stage} stage)\n"
        
        if rainfall_forecast > 0:
            result += f"\n**Note:** Forecast includes {rainfall_forecast} mm of rainfall in the next 24 hours."
        
        return result, fig
    except Exception as e:
        return f"Error making prediction: {str(e)}", None

# Create Gradio interface
with gr.Blocks(title="Precision Irrigation Management") as demo:
    gr.Markdown("# Precision Irrigation Management")
    gr.Markdown("Predict optimal irrigation schedules using soil moisture data, weather forecasts, and crop information.")
    
    with gr.Tab("Irrigation Planner"):
        with gr.Row():
            with gr.Column():
                soil_moisture = gr.Slider(minimum=0, maximum=100, value=sample_data['soil_moisture'], 
                                         label="Current Soil Moisture (%)")
                temperature = gr.Slider(minimum=0, maximum=50, value=sample_data['temperature'], 
                                       label="Temperature (°C)")
                humidity = gr.Slider(minimum=0, maximum=100, value=sample_data['humidity'], 
                                    label="Humidity (%)")
                wind_speed = gr.Slider(minimum=0, maximum=30, value=sample_data['wind_speed'], 
                                      label="Wind Speed (km/h)")
                solar_radiation = gr.Slider(minimum=0, maximum=1200, value=sample_data['solar_radiation'], 
                                          label="Solar Radiation (W/m²)")
            
            with gr.Column():
                crop_type = gr.Dropdown(choices=CROP_TYPES, value=sample_data['crop_type'], 
                                       label="Crop Type")
                growth_stage = gr.Dropdown(choices=GROWTH_STAGES, value=sample_data['growth_stage'], 
                                          label="Growth Stage")
                last_irrigation = gr.Slider(minimum=0, maximum=14, step=1, value=sample_data['last_irrigation'], 
                                           label="Days Since Last Irrigation")
                rainfall_forecast = gr.Slider(minimum=0, maximum=50, value=sample_data['rainfall_forecast'], 
                                             label="Rainfall Forecast (mm in next 24h)")
        
        predict_btn = gr.Button("Generate Irrigation Plan")
        
        with gr.Row():
            result_md = gr.Markdown(label="Irrigation Plan")
            result_plot = gr.Plot(label="Visualization")
        
        predict_btn.click(
            fn=predict_irrigation,
            inputs=[soil_moisture, temperature, humidity, wind_speed, 
                   solar_radiation, crop_type, growth_stage, 
                   last_irrigation, rainfall_forecast],
            outputs=[result_md, result_plot]
        )
    
    with gr.Tab("Train Model"):
        gr.Markdown("Upload your own dataset to train the model.")
        gr.Markdown("""
        The dataset should have columns:
        - soil_moisture
        - temperature
        - humidity
        - wind_speed
        - solar_radiation
        - crop_type_encoded (numeric encoding of crop type)
        - growth_stage_encoded (numeric encoding of growth stage)
        - last_irrigation (days since last irrigation)
        - rainfall_forecast
        - irrigation_amount (target variable in mm)
        - days_to_next (target variable - days until next irrigation)
        """)
        
        data_file = gr.File(label="Upload CSV Dataset")
        train_btn = gr.Button("Train Model")
        train_result = gr.Textbox(label="Training Result")
        
        train_btn.click(
            fn=train_model,
            inputs=data_file,
            outputs=train_result
        )
    
    gr.Markdown("## How to Use")
    gr.Markdown("""
    1. Enter your current field conditions:
       - Soil moisture level
       - Weather parameters (temperature, humidity, wind, solar radiation)
       - Crop information (type and growth stage)
       - Irrigation history and rainfall forecast
       
    2. Click 'Generate Irrigation Plan' to get personalized recommendations
    
    3. The system will provide:
       - Recommended irrigation amount in millimeters
       - Optimal timing for the next irrigation
       - Water savings compared to traditional irrigation
       - Visual representation of soil moisture forecast
    """)

if __name__ == "__main__":
    demo.launch()