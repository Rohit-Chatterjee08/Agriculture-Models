import gradio as gr
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

# Path to save/load the model
MODEL_PATH = "crop_yield_model.pkl"
SCALER_PATH = "scaler.pkl"

# Sample data for demonstration
sample_data = {
    'soil_nitrogen': 90,
    'soil_phosphorus': 42,
    'soil_potassium': 43,
    'temperature': 20.87,
    'humidity': 82.00,
    'ph': 6.5,
    'rainfall': 202.93,
}

# Function to train the model
def train_model(data_path):
    try:
        # Load data
        df = pd.read_csv(data_path)
        
        # Assuming the dataset has these columns
        # Adjust according to your actual dataset
        X = df[['soil_nitrogen', 'soil_phosphorus', 'soil_potassium', 
                'temperature', 'humidity', 'ph', 'rainfall']]
        y = df['yield']
        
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

# Function to make predictions
def predict_yield(soil_nitrogen, soil_phosphorus, soil_potassium, 
                 temperature, humidity, ph, rainfall):
    try:
        # Check if model exists, if not, create a simple one
        if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
            # Create a simple model for demonstration
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            scaler = StandardScaler()
            
            # Sample training data
            X_train = np.array([
                [90, 42, 43, 20.87, 82.00, 6.5, 202.93],
                [85, 45, 40, 21.77, 80.31, 7.0, 226.66],
                [92, 38, 45, 23.56, 70.41, 7.2, 177.45],
                [88, 40, 42, 18.97, 90.21, 6.8, 160.12],
                [95, 36, 39, 24.37, 65.28, 6.0, 155.93]
            ])
            y_train = np.array([35.2, 29.8, 40.1, 27.5, 32.9])
            
            # Scale and fit
            X_scaled = scaler.fit_transform(X_train)
            model.fit(X_scaled, y_train)
            
            # Save model and scaler
            with open(MODEL_PATH, 'wb') as f:
                pickle.dump(model, f)
            with open(SCALER_PATH, 'wb') as f:
                pickle.dump(scaler, f)
        else:
            # Load model and scaler
            with open(MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
            with open(SCALER_PATH, 'rb') as f:
                scaler = pickle.load(f)
        
        # Prepare input data
        input_data = np.array([[
            soil_nitrogen, soil_phosphorus, soil_potassium, 
            temperature, humidity, ph, rainfall
        ]])
        
        # Scale input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        
        return f"Predicted crop yield: {prediction:.2f} tons/hectare"
    except Exception as e:
        return f"Error making prediction: {str(e)}"

# Create Gradio interface
with gr.Blocks(title="Crop Yield Prediction") as demo:
    gr.Markdown("# Crop Yield Prediction")
    gr.Markdown("Predict crop yield based on soil characteristics and weather data.")
    
    with gr.Tab("Predict"):
        with gr.Row():
            with gr.Column():
                soil_nitrogen = gr.Slider(minimum=0, maximum=150, value=sample_data['soil_nitrogen'], 
                                         label="Soil Nitrogen (kg/ha)")
                soil_phosphorus = gr.Slider(minimum=0, maximum=150, value=sample_data['soil_phosphorus'], 
                                           label="Soil Phosphorus (kg/ha)")
                soil_potassium = gr.Slider(minimum=0, maximum=150, value=sample_data['soil_potassium'], 
                                          label="Soil Potassium (kg/ha)")
                temperature = gr.Slider(minimum=0, maximum=45, value=sample_data['temperature'], 
                                       label="Temperature (°C)")
            
            with gr.Column():
                humidity = gr.Slider(minimum=0, maximum=100, value=sample_data['humidity'], 
                                    label="Humidity (%)")
                ph = gr.Slider(minimum=0, maximum=14, value=sample_data['ph'], 
                              label="pH")
                rainfall = gr.Slider(minimum=0, maximum=500, value=sample_data['rainfall'], 
                                    label="Rainfall (mm)")
        
        predict_btn = gr.Button("Predict Yield")
        result = gr.Textbox(label="Prediction Result")
        
        predict_btn.click(
            fn=predict_yield,
            inputs=[soil_nitrogen, soil_phosphorus, soil_potassium, 
                   temperature, humidity, ph, rainfall],
            outputs=result
        )
    
    with gr.Tab("Train Model"):
        gr.Markdown("Upload your own dataset to train the model.")
        gr.Markdown("The dataset should have columns: soil_nitrogen, soil_phosphorus, soil_potassium, temperature, humidity, ph, rainfall, yield")
        
        data_file = gr.File(label="Upload CSV Dataset")
        train_btn = gr.Button("Train Model")
        train_result = gr.Textbox(label="Training Result")
        
        train_btn.click(
            fn=train_model,
            inputs=data_file,
            outputs=train_result
        )

if __name__ == "__main__":
    demo.launch()