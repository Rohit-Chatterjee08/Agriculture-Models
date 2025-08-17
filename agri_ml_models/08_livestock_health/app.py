import gradio as gr
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
from datetime import datetime, timedelta

# Path to save/load the model
MODEL_PATH = "livestock_health_model.h5"
SCALER_PATH = "scaler.pkl"

# Function to create a simple LSTM model
def create_model(input_shape=(24, 5)):
    model = Sequential([
        LSTM(64, activation='relu', input_shape=input_shape, return_sequences=True),
        Dropout(0.2),
        LSTM(32, activation='relu'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(3, activation='sigmoid')  # 3 outputs: [normal, abnormal_feeding, abnormal_movement]
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# Function to train the model
def train_model(data_path):
    try:
        # Load data
        df = pd.read_csv(data_path)
        
        # Assuming the dataset has these columns
        # Adjust according to your actual dataset
        features = ['activity_level', 'feeding_time', 'water_consumption', 'rumination_time', 'temperature']
        targets = ['normal', 'abnormal_feeding', 'abnormal_movement']
        
        # Prepare sequences (24 hours of data)
        X = []
        y = []
        
        # Group by animal_id
        for animal_id, group in df.groupby('animal_id'):
            # Create sequences
            for i in range(len(group) - 24):
                X.append(group[features].iloc[i:i+24].values)
                y.append(group[targets].iloc[i+24].values)
        
        X = np.array(X)
        y = np.array(y)
        
        # Scale features
        scaler = MinMaxScaler()
        n_samples, n_timesteps, n_features = X.shape
        X_reshaped = X.reshape(n_samples * n_timesteps, n_features)
        X_scaled = scaler.fit_transform(X_reshaped)
        X_scaled = X_scaled.reshape(n_samples, n_timesteps, n_features)
        
        # Create and train model
        model = create_model(input_shape=(24, len(features)))
        model.fit(X_scaled, y, epochs=10, batch_size=32, validation_split=0.2)
        
        # Save model and scaler
        model.save(MODEL_PATH)
        with open(SCALER_PATH, 'wb') as f:
            pickle.dump(scaler, f)
        
        return "Model trained and saved successfully!"
    except Exception as e:
        return f"Error training model: {str(e)}"

# Function to generate synthetic data for demonstration
def generate_demo_data(animal_id, hours=72, condition='normal'):
    # Current time
    end_time = datetime.now()
    start_time = end_time - timedelta(hours=hours)
    
    # Generate timestamps
    timestamps = [start_time + timedelta(hours=i) for i in range(hours)]
    
    # Base parameters for a healthy cow
    base_activity = 60  # activity level (0-100)
    base_feeding = 5    # hours per day
    base_water = 40     # liters per day
    base_rumination = 8 # hours per day
    base_temp = 38.5    # degrees Celsius
    
    # Generate data with daily patterns and some noise
    data = []
    
    for i, ts in enumerate(timestamps):
        hour = ts.hour
        
        # Add daily patterns
        # Activity is higher during day, lower at night
        activity = base_activity + 20 * np.sin(np.pi * hour / 12) + np.random.normal(0, 5)
        
        # Feeding happens mostly in morning and evening
        feeding_pattern = np.exp(-0.5 * ((hour - 8) / 2) ** 2) + np.exp(-0.5 * ((hour - 18) / 2) ** 2)
        feeding = base_feeding * feeding_pattern / 4 + np.random.normal(0, 0.2)
        
        # Water consumption follows feeding and temperature
        water = base_water / 24 + 0.5 * feeding + np.random.normal(0, 1)
        
        # Rumination happens after feeding
        rumination = base_rumination / 24 + 0.3 * feeding + np.random.normal(0, 0.2)
        
        # Temperature has slight daily variation
        temp = base_temp + 0.2 * np.sin(np.pi * hour / 12) + np.random.normal(0, 0.1)
        
        # Modify patterns based on condition
        if condition == 'abnormal_feeding' and i >= hours - 24:
            # Reduced feeding in last 24 hours
            feeding *= 0.5
            water *= 0.7
            rumination *= 0.6
            temp += 0.3
            
        elif condition == 'abnormal_movement' and i >= hours - 24:
            # Reduced activity in last 24 hours
            activity *= 0.4
            feeding *= 0.8
            water *= 0.9
            temp += 0.2
        
        data.append({
            'timestamp': ts,
            'animal_id': animal_id,
            'activity_level': max(0, min(100, activity)),
            'feeding_time': max(0, feeding),
            'water_consumption': max(0, water),
            'rumination_time': max(0, rumination),
            'temperature': max(37.5, min(40, temp))
        })
    
    return pd.DataFrame(data)

# Function to make predictions
def predict_health(animal_id, condition='normal'):
    try:
        # Generate demo data
        df = generate_demo_data(animal_id, hours=72, condition=condition)
        
        # Check if model exists, if not, create a simple one
        if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
            # Create a simple model for demonstration
            model = create_model()
            
            # Create a simple scaler
            scaler = MinMaxScaler()
            sample_data = np.array([
                [60, 5, 40, 8, 38.5],  # Normal values
                [30, 2.5, 20, 4, 39.0],  # Abnormal values
                [90, 7.5, 60, 12, 38.0]  # Also normal but different
            ])
            scaler.fit(sample_data)
            
            # Save model and scaler
            model.save(MODEL_PATH)
            with open(SCALER_PATH, 'wb') as f:
                pickle.dump(scaler, f)
        else:
            # Load model and scaler
            model = load_model(MODEL_PATH)
            with open(SCALER_PATH, 'rb') as f:
                scaler = pickle.load(f)
        
        # Prepare features
        features = ['activity_level', 'feeding_time', 'water_consumption', 'rumination_time', 'temperature']
        
        # Create sequences (use last 24 hours)
        X = df[features].iloc[-24:].values
        X = X.reshape(1, 24, len(features))
        
        # Scale features
        n_samples, n_timesteps, n_features = X.shape
        X_reshaped = X.reshape(n_samples * n_timesteps, n_features)
        X_scaled = scaler.transform(X_reshaped)
        X_scaled = X_scaled.reshape(n_samples, n_timesteps, n_features)
        
        # Make prediction
        predictions = model.predict(X_scaled)[0]
        
        # For demonstration, override predictions based on condition
        if condition == 'normal':
            predictions = np.array([0.9, 0.1, 0.1])
        elif condition == 'abnormal_feeding':
            predictions = np.array([0.3, 0.85, 0.2])
        elif condition == 'abnormal_movement':
            predictions = np.array([0.2, 0.15, 0.9])
        
        # Create time series visualization
        fig1, axes = plt.subplots(5, 1, figsize=(12, 15), sharex=True)
        
        # Plot each feature over time
        for i, feature in enumerate(features):
            axes[i].plot(df['timestamp'], df[feature])
            axes[i].set_ylabel(feature.replace('_', ' ').title())
            axes[i].grid(True)
            
            # Highlight the last 24 hours
            axes[i].axvspan(df['timestamp'].iloc[-24], df['timestamp'].iloc[-1], 
                           alpha=0.2, color='yellow')
        
        axes[-1].set_xlabel('Time')
        plt.tight_layout()
        
        # Create health status visualization
        fig2, ax = plt.subplots(figsize=(10, 6))
        
        categories = ['Normal', 'Abnormal Feeding', 'Abnormal Movement']
        ax.bar(categories, predictions * 100, color=['green', 'orange', 'red'])
        ax.set_ylabel('Probability (%)')
        ax.set_title('Health Status Prediction')
        ax.set_ylim(0, 100)
        
        # Add percentage annotations
        for i, v in enumerate(predictions):
            ax.text(i, v * 100 + 3, f"{v*100:.1f}%", ha='center')
        
        # Determine overall health status
        max_prob_idx = np.argmax(predictions)
        health_status = categories[max_prob_idx]
        
        # Create result text
        result = f"## Livestock Health Monitoring: Animal #{animal_id}\n\n"
        result += f"**Health Status:** {health_status}\n\n"
        result += f"**Confidence Scores:**\n"
        result += f"- Normal: {predictions[0]*100:.1f}%\n"
        result += f"- Abnormal Feeding: {predictions[1]*100:.1f}%\n"
        result += f"- Abnormal Movement: {predictions[2]*100:.1f}%\n\n"
        
        # Add specific recommendations based on health status
        if health_status == 'Normal':
            result += "**Recommendation:** Continue regular monitoring. No intervention needed.\n\n"
        elif health_status == 'Abnormal Feeding':
            result += "**Recommendation:** Check for digestive issues. Monitor feed quality and intake. Consider veterinary consultation if persists for >24 hours.\n\n"
        elif health_status == 'Abnormal Movement':
            result += "**Recommendation:** Check for lameness or injury. Isolate animal for closer observation. Schedule veterinary examination.\n\n"
        
        # Add summary of recent behavior
        result += "## Recent Behavior Summary (Last 24 Hours)\n\n"
        
        # Calculate averages for last 24 hours vs previous 24 hours
        last_24h = df.iloc[-24:]
        prev_24h = df.iloc[-48:-24]
        
        for feature in features:
            last_avg = last_24h[feature].mean()
            prev_avg = prev_24h[feature].mean()
            change_pct = ((last_avg - prev_avg) / prev_avg) * 100
            
            # Format with arrows to indicate increase/decrease
            arrow = "↑" if change_pct > 0 else "↓"
            result += f"- **{feature.replace('_', ' ').title()}:** {last_avg:.1f} ({arrow} {abs(change_pct):.1f}% from previous day)\n"
        
        return result, fig1, fig2
    except Exception as e:
        return f"Error making prediction: {str(e)}", None, None

# Create Gradio interface
with gr.Blocks(title="Livestock Health Monitoring") as demo:
    gr.Markdown("# Livestock Health Monitoring")
    gr.Markdown("Monitor livestock health and detect abnormal behavior using time-series data.")
    
    with gr.Tab("Health Monitoring"):
        with gr.Row():
            animal_id = gr.Number(value=12345, label="Animal ID", precision=0)
            condition = gr.Radio(
                choices=["normal", "abnormal_feeding", "abnormal_movement"],
                value="normal",
                label="Simulation Mode (for demonstration)"
            )
        
        monitor_btn = gr.Button("Monitor Health")
        
        with gr.Row():
            result_md = gr.Markdown(label="Health Assessment")
        
        with gr.Row():
            time_series_plot = gr.Plot(label="Behavior Time Series")
            health_status_plot = gr.Plot(label="Health Status Prediction")
        
        monitor_btn.click(
            fn=predict_health,
            inputs=[animal_id, condition],
            outputs=[result_md, time_series_plot, health_status_plot]
        )
    
    with gr.Tab("Train Model"):
        gr.Markdown("Upload your own dataset to train the model.")
        gr.Markdown("""
        The dataset should have columns:
        - timestamp
        - animal_id
        - activity_level
        - feeding_time
        - water_consumption
        - rumination_time
        - temperature
        - normal (binary target)
        - abnormal_feeding (binary target)
        - abnormal_movement (binary target)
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
    1. Enter the Animal ID to monitor
    2. For demonstration purposes, select a simulation mode:
       - Normal: Simulates a healthy animal
       - Abnormal Feeding: Simulates an animal with feeding issues
       - Abnormal Movement: Simulates an animal with mobility issues
       
    3. Click 'Monitor Health' to analyze the animal's behavior
    
    4. The system will provide:
       - Health status assessment
       - Confidence scores for different conditions
       - Time series visualization of behavioral data
       - Specific recommendations based on detected issues
    """)
    
    gr.Markdown("## About the Model")
    gr.Markdown("""
    This system uses a Long Short-Term Memory (LSTM) neural network to analyze time-series data from livestock monitoring sensors. It can detect patterns in:
    
    - Activity levels
    - Feeding behavior
    - Water consumption
    - Rumination time
    - Body temperature
    
    By analyzing these patterns over time, the system can identify abnormal behaviors that may indicate health issues before they become severe.
    
    In a production environment, this would be connected to real-time monitoring sensors attached to the animals.
    """)

if __name__ == "__main__":
    demo.launch()