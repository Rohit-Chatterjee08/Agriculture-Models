import gradio as gr
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Path to save/load the model
MODEL_PATH = "crop_recommendation_model.pkl"
SCALER_PATH = "scaler.pkl"

# Sample data for demonstration
sample_data = {
    'nitrogen': 90,
    'phosphorus': 42,
    'potassium': 43,
    'temperature': 20.87,
    'humidity': 82.00,
    'ph': 6.5,
    'rainfall': 202.93,
}

# Common crops for the model
CROPS = [
    'rice', 'maize', 'chickpea', 'kidneybeans', 'pigeonpeas',
    'mothbeans', 'mungbean', 'blackgram', 'lentil', 'pomegranate',
    'banana', 'mango', 'grapes', 'watermelon', 'muskmelon', 'apple',
    'orange', 'papaya', 'coconut', 'cotton', 'jute', 'coffee'
]

# Function to train the model
def train_model(data_path):
    try:
        # Load data
        df = pd.read_csv(data_path)
        
        # Assuming the dataset has these columns
        # Adjust according to your actual dataset
        X = df[['nitrogen', 'phosphorus', 'potassium', 
                'temperature', 'humidity', 'ph', 'rainfall']]
        y = df['crop']
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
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
def predict_crop(nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall):
    try:
        # Check if model exists, if not, create a simple one
        if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
            # Create a simple model for demonstration
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            scaler = StandardScaler()
            
            # Sample training data (simplified for demonstration)
            X_train = np.array([
                [90, 42, 43, 20.87, 82.00, 6.5, 202.93],  # rice
                [85, 45, 40, 21.77, 80.31, 7.0, 226.66],  # maize
                [60, 18, 20, 23.56, 70.41, 7.2, 177.45],  # chickpea
                [75, 55, 38, 18.97, 90.21, 6.8, 160.12],  # kidneybeans
                [78, 22, 35, 24.37, 65.28, 6.0, 155.93],  # pigeonpeas
                [45, 30, 36, 26.42, 72.13, 7.5, 100.56],  # mothbeans
                [58, 28, 30, 27.89, 68.54, 6.7, 145.67],  # mungbean
                [35, 25, 32, 22.34, 78.65, 6.9, 188.43],  # blackgram
                [40, 35, 25, 19.56, 82.32, 7.1, 210.87],  # lentil
                [22, 15, 18, 28.76, 58.43, 7.0, 90.45],   # pomegranate
            ])
            y_train = np.array(['rice', 'maize', 'chickpea', 'kidneybeans', 'pigeonpeas',
                               'mothbeans', 'mungbean', 'blackgram', 'lentil', 'pomegranate'])
            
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
            nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall
        ]])
        
        # Scale input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        
        # Get probabilities for all classes
        probabilities = model.predict_proba(input_scaled)[0]
        
        # Get top 3 crop recommendations with probabilities
        if hasattr(model, 'classes_'):
            classes = model.classes_
        else:
            classes = np.array(CROPS[:len(probabilities)])
            
        top_indices = np.argsort(probabilities)[::-1][:3]
        top_crops = [classes[i] for i in top_indices]
        top_probs = [probabilities[i] for i in top_indices]
        
        recommendations = [f"{crop.capitalize()} ({prob*100:.1f}%)" for crop, prob in zip(top_crops, top_probs)]
        
        result = f"Top recommendation: {top_crops[0].capitalize()}\n\n"
        result += "Alternative crops:\n"
        for i, rec in enumerate(recommendations[1:], 1):
            result += f"{i}. {rec}\n"
            
        return result
    except Exception as e:
        return f"Error making prediction: {str(e)}"

# Create Gradio interface
with gr.Blocks(title="Crop Recommendation System") as demo:
    gr.Markdown("# Crop Recommendation System")
    gr.Markdown("Recommend the most suitable crop based on soil characteristics and weather data.")
    
    with gr.Tab("Recommend Crop"):
        with gr.Row():
            with gr.Column():
                nitrogen = gr.Slider(minimum=0, maximum=150, value=sample_data['nitrogen'], 
                                    label="Nitrogen (kg/ha)")
                phosphorus = gr.Slider(minimum=0, maximum=150, value=sample_data['phosphorus'], 
                                      label="Phosphorus (kg/ha)")
                potassium = gr.Slider(minimum=0, maximum=150, value=sample_data['potassium'], 
                                     label="Potassium (kg/ha)")
                temperature = gr.Slider(minimum=0, maximum=45, value=sample_data['temperature'], 
                                       label="Temperature (°C)")
            
            with gr.Column():
                humidity = gr.Slider(minimum=0, maximum=100, value=sample_data['humidity'], 
                                    label="Humidity (%)")
                ph = gr.Slider(minimum=0, maximum=14, value=sample_data['ph'], 
                              label="pH")
                rainfall = gr.Slider(minimum=0, maximum=500, value=sample_data['rainfall'], 
                                    label="Rainfall (mm)")
        
        predict_btn = gr.Button("Recommend Crop")
        result = gr.Textbox(label="Recommendation Result", lines=5)
        
        predict_btn.click(
            fn=predict_crop,
            inputs=[nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall],
            outputs=result
        )
    
    with gr.Tab("Train Model"):
        gr.Markdown("Upload your own dataset to train the model.")
        gr.Markdown("The dataset should have columns: nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall, crop")
        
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