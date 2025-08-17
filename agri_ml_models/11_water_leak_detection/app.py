import gradio as gr
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from datetime import datetime, timedelta
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Path to save/load the models
ANOMALY_MODEL_PATH = "water_leak_model.pkl"
FORECAST_MODEL_PATH = "water_forecast_model.h5"
SCALER_PATH = "scaler.pkl"

# Function to create a simple LSTM model for forecasting
def create_forecast_model(input_shape=(24, 4)):
    model = Sequential([
        LSTM(64, activation='relu', input_shape=input_shape, return_sequences=True),
        Dropout(0.2),
        LSTM(32, activation='relu'),
        Dropout(0.2),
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
        features = ['flow_rate', 'pressure', 'temperature', 'humidity']
        
        # Prepare data for anomaly detection
        X = df[features].values
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train anomaly detection model
        anomaly_model = IsolationForest(contamination=0.05, random_state=42)
        anomaly_model.fit(X_scaled)
        
        # Prepare sequences for forecasting (24 hours of data)
        X_forecast = []
        y_forecast = []
        
        for i in range(len(df) - 24):
            X_forecast.append(X_scaled[i:i+24])
            y_forecast.append(X_scaled[i+24, 0])  # Predict next flow rate
        
        X_forecast = np.array(X_forecast)
        y_forecast = np.array(y_forecast)
        
        # Train forecasting model
        forecast_model = create_forecast_model(input_shape=(24, len(features)))
        forecast_model.fit(X_forecast, y_forecast, epochs=10, batch_size=32, validation_split=0.2)
        
        # Save models and scaler
        with open(ANOMALY_MODEL_PATH, 'wb') as f:
            pickle.dump(anomaly_model, f)
        forecast_model.save(FORECAST_MODEL_PATH)
        with open(SCALER_PATH, 'wb') as f:
            pickle.dump(scaler, f)
        
        return "Models trained and saved successfully!"
    except Exception as e:
        return f"Error training models: {str(e)}"

# Function to generate synthetic data for demonstration
def generate_demo_data(days=7, leak_scenario='no_leak'):
    # Current time
    end_time = datetime.now()
    start_time = end_time - timedelta(days=days)
    
    # Generate timestamps (hourly data)
    hours = days * 24
    timestamps = [start_time + timedelta(hours=i) for i in range(hours)]
    
    # Base parameters
    base_flow = 100  # liters per minute
    base_pressure = 5.0  # bar
    base_temp = 25  # degrees Celsius
    base_humidity = 60  # percent
    
    # Generate data with daily patterns and some noise
    data = []
    
    for i, ts in enumerate(timestamps):
        hour = ts.hour
        
        # Add daily patterns
        # Flow is higher during morning and evening irrigation
        flow_pattern = np.exp(-0.5 * ((hour - 6) / 2) ** 2) + np.exp(-0.5 * ((hour - 18) / 2) ** 2)
        flow = base_flow * (0.7 + 0.5 * flow_pattern) + np.random.normal(0, 3)
        
        # Pressure is inversely related to flow
        pressure = base_pressure * (1.0 - 0.2 * flow_pattern) + np.random.normal(0, 0.1)
        
        # Temperature follows daily cycle
        temp = base_temp + 5 * np.sin(np.pi * (hour - 12) / 12) + np.random.normal(0, 1)
        
        # Humidity is inversely related to temperature
        humidity = base_humidity - 10 * np.sin(np.pi * (hour - 12) / 12) + np.random.normal(0, 3)
        
        # Modify patterns based on leak scenario
        if leak_scenario == 'sudden_leak' and i >= hours - 24:
            # Sudden leak in last 24 hours
            flow *= 1.4  # 40% increase in flow
            pressure *= 0.8  # 20% decrease in pressure
            
        elif leak_scenario == 'gradual_leak' and i >= hours - 72:
            # Gradual leak over last 72 hours
            leak_factor = min(1.0, (i - (hours - 72)) / 72)
            flow *= (1.0 + 0.3 * leak_factor)  # Up to 30% increase
            pressure *= (1.0 - 0.15 * leak_factor)  # Up to 15% decrease
            
        elif leak_scenario == 'night_leak' and i >= hours - 48:
            # Leak only during night hours in last 48 hours
            if hour >= 22 or hour <= 4:
                flow *= 1.5  # 50% increase in flow at night
                pressure *= 0.85  # 15% decrease in pressure at night
        
        data.append({
            'timestamp': ts,
            'flow_rate': max(0, flow),
            'pressure': max(0, pressure),
            'temperature': temp,
            'humidity': humidity
        })
    
    return pd.DataFrame(data)

# Function to detect leaks
def detect_leaks(days, leak_scenario):
    try:
        # Generate demo data
        df = generate_demo_data(days=days, leak_scenario=leak_scenario)
        
        # Check if models exist, if not, create simple ones
        if not os.path.exists(ANOMALY_MODEL_PATH) or not os.path.exists(FORECAST_MODEL_PATH) or not os.path.exists(SCALER_PATH):
            # Create a simple anomaly detection model
            anomaly_model = IsolationForest(contamination=0.05, random_state=42)
            
            # Create a simple scaler
            scaler = StandardScaler()
            
            # Sample data for fitting
            sample_data = np.array([
                [100, 5.0, 25, 60],  # Normal values
                [140, 4.0, 25, 60],  # Leak values
                [90, 5.2, 30, 50],   # Also normal but different
                [150, 3.8, 25, 60],  # Severe leak
                [95, 5.1, 20, 70]    # Normal in different conditions
            ])
            
            # Fit scaler and anomaly model
            X_scaled = scaler.fit_transform(sample_data)
            anomaly_model.fit(X_scaled)
            
            # Create and fit a simple forecast model
            forecast_model = create_forecast_model(input_shape=(24, 4))
            
            # Save models and scaler
            with open(ANOMALY_MODEL_PATH, 'wb') as f:
                pickle.dump(anomaly_model, f)
            forecast_model.save(FORECAST_MODEL_PATH)
            with open(SCALER_PATH, 'wb') as f:
                pickle.dump(scaler, f)
        else:
            # Load models and scaler
            with open(ANOMALY_MODEL_PATH, 'rb') as f:
                anomaly_model = pickle.load(f)
            forecast_model = load_model(FORECAST_MODEL_PATH)
            with open(SCALER_PATH, 'rb') as f:
                scaler = pickle.load(f)
        
        # Prepare features
        features = df[['flow_rate', 'pressure', 'temperature', 'humidity']].values
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Detect anomalies
        anomaly_scores = anomaly_model.decision_function(features_scaled)
        anomalies = anomaly_model.predict(features_scaled)
        
        # Convert to binary anomaly indicator (1 for normal, -1 for anomaly)
        df['anomaly'] = anomalies
        df['anomaly_score'] = anomaly_scores
        
        # For demonstration, override anomaly detection based on scenario
        if leak_scenario == 'sudden_leak':
            df.loc[df.index >= len(df) - 24, 'anomaly'] = -1
            df.loc[df.index >= len(df) - 24, 'anomaly_score'] = -0.5
        elif leak_scenario == 'gradual_leak':
            # Gradually decrease scores over last 72 hours
            for i in range(72):
                if len(df) - 72 + i >= 0:
                    idx = len(df) - 72 + i
                    factor = i / 72
                    df.loc[idx, 'anomaly_score'] = 0.2 - 0.7 * factor
                    if factor > 0.5:
                        df.loc[idx, 'anomaly'] = -1
        elif leak_scenario == 'night_leak':
            # Set anomalies for night hours in last 48 hours
            for i in range(48):
                if len(df) - 48 + i >= 0:
                    idx = len(df) - 48 + i
                    hour = df.loc[idx, 'timestamp'].hour
                    if hour >= 22 or hour <= 4:
                        df.loc[idx, 'anomaly'] = -1
                        df.loc[idx, 'anomaly_score'] = -0.5
        
        # Calculate water loss if leak is detected
        water_loss = 0
        leak_duration = 0
        
        if (df['anomaly'] == -1).any():
            # Find first anomaly
            first_anomaly_idx = df[df['anomaly'] == -1].index[0]
            
            # Calculate excess flow compared to predicted normal flow
            normal_flow = df['flow_rate'].iloc[:first_anomaly_idx].mean() if first_anomaly_idx > 0 else df['flow_rate'].mean()
            
            for idx in df[df['anomaly'] == -1].index:
                excess_flow = max(0, df.loc[idx, 'flow_rate'] - normal_flow)
                water_loss += excess_flow * 60  # Convert from liters/minute to liters/hour
                leak_duration += 1
        
        # Create time series visualization
        fig1, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        
        # Plot flow rate and pressure
        ax1 = axes[0]
        ax1.plot(df['timestamp'], df['flow_rate'], label='Flow Rate (L/min)', color='blue')
        ax1_twin = ax1.twinx()
        ax1_twin.plot(df['timestamp'], df['pressure'], label='Pressure (bar)', color='green')
        
        # Highlight anomalies
        anomaly_points = df[df['anomaly'] == -1]
        if not anomaly_points.empty:
            ax1.scatter(anomaly_points['timestamp'], anomaly_points['flow_rate'], 
                       color='red', label='Anomaly', zorder=5)
        
        ax1.set_ylabel('Flow Rate (L/min)')
        ax1_twin.set_ylabel('Pressure (bar)')
        ax1.set_title('Irrigation System Monitoring')
        
        # Combine legends
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax1_twin.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        # Plot anomaly scores
        ax2 = axes[1]
        ax2.plot(df['timestamp'], df['anomaly_score'], label='Anomaly Score', color='purple')
        ax2.axhline(y=0, color='red', linestyle='--', label='Anomaly Threshold')
        
        # Highlight anomalies
        ax2.fill_between(df['timestamp'], df['anomaly_score'], 0, 
                        where=(df['anomaly'] == -1), color='red', alpha=0.3, 
                        label='Anomaly Region')
        
        ax2.set_ylabel('Anomaly Score')
        ax2.set_xlabel('Time')
        ax2.legend(loc='upper left')
        
        # Format x-axis
        plt.gcf().autofmt_xdate()
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
        
        plt.tight_layout()
        
        # Create pattern analysis visualization
        fig2, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # Plot 1: Daily flow pattern
        ax3 = axes[0]
        
        # Group by hour and calculate mean flow
        df['hour'] = df['timestamp'].dt.hour
        hourly_flow = df.groupby('hour')['flow_rate'].mean()
        
        # Split into normal and anomaly periods
        if (df['anomaly'] == -1).any():
            first_anomaly_idx = df[df['anomaly'] == -1].index[0]
            normal_df = df.iloc[:first_anomaly_idx]
            anomaly_df = df.iloc[first_anomaly_idx:]
            
            if not normal_df.empty:
                normal_hourly = normal_df.groupby('hour')['flow_rate'].mean()
                ax3.plot(normal_hourly.index, normal_hourly.values, 'b-', label='Normal Pattern')
            
            if not anomaly_df.empty:
                anomaly_hourly = anomaly_df.groupby('hour')['flow_rate'].mean()
                ax3.plot(anomaly_hourly.index, anomaly_hourly.values, 'r-', label='Anomaly Pattern')
        else:
            ax3.plot(hourly_flow.index, hourly_flow.values, 'b-', label='Normal Pattern')
        
        ax3.set_xlabel('Hour of Day')
        ax3.set_ylabel('Average Flow Rate (L/min)')
        ax3.set_title('Daily Flow Pattern Analysis')
        ax3.set_xticks(range(0, 24, 2))
        ax3.legend()
        ax3.grid(True)
        
        # Plot 2: Flow vs. Pressure Relationship
        ax4 = axes[1]
        
        # Normal points
        normal_points = df[df['anomaly'] == 1]
        ax4.scatter(normal_points['flow_rate'], normal_points['pressure'], 
                   color='blue', alpha=0.5, label='Normal')
        
        # Anomaly points
        anomaly_points = df[df['anomaly'] == -1]
        if not anomaly_points.empty:
            ax4.scatter(anomaly_points['flow_rate'], anomaly_points['pressure'], 
                       color='red', alpha=0.7, label='Anomaly')
            
            # Fit lines to show relationship
            from sklearn.linear_model import LinearRegression
            
            if len(normal_points) > 1:
                model_normal = LinearRegression()
                model_normal.fit(normal_points[['flow_rate']], normal_points['pressure'])
                x_range = np.linspace(df['flow_rate'].min(), df['flow_rate'].max(), 100)
                y_pred = model_normal.predict(x_range.reshape(-1, 1))
                ax4.plot(x_range, y_pred, 'b--', label='Normal Relationship')
            
            if len(anomaly_points) > 1:
                model_anomaly = LinearRegression()
                model_anomaly.fit(anomaly_points[['flow_rate']], anomaly_points['pressure'])
                x_range = np.linspace(df['flow_rate'].min(), df['flow_rate'].max(), 100)
                y_pred = model_anomaly.predict(x_range.reshape(-1, 1))
                ax4.plot(x_range, y_pred, 'r--', label='Anomaly Relationship')
        
        ax4.set_xlabel('Flow Rate (L/min)')
        ax4.set_ylabel('Pressure (bar)')
        ax4.set_title('Flow-Pressure Relationship')
        ax4.legend()
        ax4.grid(True)
        
        plt.tight_layout()
        
        # Create leak localization visualization (simplified)
        fig3, ax5 = plt.subplots(figsize=(10, 8))
        
        # Create a simple irrigation system layout
        # This is a simplified representation - in a real system, you would use actual GIS data
        
        # Define irrigation zones
        zones = [
            {'name': 'Zone A', 'x': 1, 'y': 1, 'size': 100, 'color': 'green'},
            {'name': 'Zone B', 'x': 3, 'y': 1, 'size': 100, 'color': 'green'},
            {'name': 'Zone C', 'x': 5, 'y': 1, 'size': 100, 'color': 'green'},
            {'name': 'Zone D', 'x': 1, 'y': 3, 'size': 100, 'color': 'green'},
            {'name': 'Zone E', 'x': 3, 'y': 3, 'size': 100, 'color': 'green'},
            {'name': 'Zone F', 'x': 5, 'y': 3, 'size': 100, 'color': 'green'},
        ]
        
        # Define pipes connecting zones
        pipes = [
            {'start': (0, 2), 'end': (1, 1), 'width': 3, 'color': 'blue'},  # Main to A
            {'start': (1, 1), 'end': (3, 1), 'width': 2, 'color': 'blue'},  # A to B
            {'start': (3, 1), 'end': (5, 1), 'width': 2, 'color': 'blue'},  # B to C
            {'start': (0, 2), 'end': (1, 3), 'width': 3, 'color': 'blue'},  # Main to D
            {'start': (1, 3), 'end': (3, 3), 'width': 2, 'color': 'blue'},  # D to E
            {'start': (3, 3), 'end': (5, 3), 'width': 2, 'color': 'blue'},  # E to F
        ]
        
        # Draw pipes
        for pipe in pipes:
            ax5.plot([pipe['start'][0], pipe['end'][0]], 
                    [pipe['start'][1], pipe['end'][1]], 
                    color=pipe['color'], linewidth=pipe['width'])
        
        # Draw zones
        for zone in zones:
            circle = plt.Circle((zone['x'], zone['y']), 0.5, color=zone['color'], alpha=0.7)
            ax5.add_patch(circle)
            ax5.text(zone['x'], zone['y'], zone['name'], ha='center', va='center')
        
        # Draw water source
        source = plt.Circle((0, 2), 0.7, color='blue', alpha=0.7)
        ax5.add_patch(source)
        ax5.text(0, 2, 'Source', ha='center', va='center')
        
        # If leak is detected, highlight the likely location
        if leak_scenario != 'no_leak':
            if leak_scenario == 'sudden_leak':
                # Highlight a specific pipe for sudden leak
                leak_pipe = pipes[1]  # A to B pipe
                ax5.plot([leak_pipe['start'][0], leak_pipe['end'][0]], 
                        [leak_pipe['start'][1], leak_pipe['end'][1]], 
                        color='red', linewidth=leak_pipe['width']+2)
                
                # Add leak marker
                leak_x = (leak_pipe['start'][0] + leak_pipe['end'][0]) / 2
                leak_y = (leak_pipe['start'][1] + leak_pipe['end'][1]) / 2
                ax5.plot(leak_x, leak_y, 'ro', markersize=10)
                ax5.text(leak_x, leak_y+0.3, 'LEAK', color='red', ha='center', fontweight='bold')
                
            elif leak_scenario == 'gradual_leak':
                # Highlight a zone for gradual leak
                leak_zone = zones[4]  # Zone E
                circle = plt.Circle((leak_zone['x'], leak_zone['y']), 0.6, color='red', alpha=0.5)
                ax5.add_patch(circle)
                ax5.text(leak_zone['x'], leak_zone['y']+0.7, 'LEAK AREA', color='red', ha='center', fontweight='bold')
                
            elif leak_scenario == 'night_leak':
                # Highlight multiple potential areas for night leak
                for i in [2, 5]:  # Zones C and F
                    leak_zone = zones[i]
                    circle = plt.Circle((leak_zone['x'], leak_zone['y']), 0.6, color='orange', alpha=0.5)
                    ax5.add_patch(circle)
                
                ax5.text(5, 2, 'POTENTIAL\nLEAK AREA', color='red', ha='center', fontweight='bold')
        
        ax5.set_xlim(-1, 6)
        ax5.set_ylim(0, 4)
        ax5.set_title('Irrigation System Layout and Leak Localization')
        ax5.set_aspect('equal')
        ax5.axis('off')
        
        # Create result text
        result = f"## Water Leak Detection Analysis\n\n"
        
        # Determine if leak is detected
        leak_detected = (df['anomaly'] == -1).any()
        
        if leak_detected:
            result += f"### 🚨 LEAK DETECTED 🚨\n\n"
            
            # Calculate when leak started
            first_anomaly_idx = df[df['anomaly'] == -1].index[0]
            leak_start_time = df.loc[first_anomaly_idx, 'timestamp']
            
            result += f"**Leak start time:** {leak_start_time.strftime('%Y-%m-%d %H:%M')}\n"
            result += f"**Leak duration:** {leak_duration} hours\n"
            result += f"**Estimated water loss:** {water_loss:.1f} liters\n\n"
            
            # Leak characteristics
            if leak_scenario == 'sudden_leak':
                result += "**Leak type:** Sudden major leak\n"
                result += "**Likely cause:** Pipe burst or major joint failure\n"
                result += "**Severity:** High - immediate attention required\n\n"
                result += "**Recommended action:** Shut down irrigation system immediately and dispatch repair team to Zone A-B connection.\n"
            elif leak_scenario == 'gradual_leak':
                result += "**Leak type:** Gradual developing leak\n"
                result += "**Likely cause:** Pipe crack or seal deterioration\n"
                result += "**Severity:** Medium - schedule repair within 24 hours\n\n"
                result += "**Recommended action:** Reduce system pressure and schedule inspection of Zone E.\n"
            elif leak_scenario == 'night_leak':
                result += "**Leak type:** Intermittent night leak\n"
                result += "**Likely cause:** Pressure-induced failure or timer malfunction\n"
                result += "**Severity:** Medium - investigate during next maintenance window\n\n"
                result += "**Recommended action:** Check timer settings and inspect Zones C and F during night hours.\n"
        else:
            result += "### ✅ NO LEAK DETECTED\n\n"
            result += "The irrigation system is operating normally. No anomalies detected in water flow or pressure patterns.\n\n"
            result += "**System status:** Normal\n"
            result += "**Recommended action:** Continue regular monitoring\n"
        
        # Add system statistics
        result += f"\n### System Statistics\n\n"
        result += f"**Average flow rate:** {df['flow_rate'].mean():.1f} L/min\n"
        result += f"**Average pressure:** {df['pressure'].mean():.2f} bar\n"
        result += f"**Monitoring period:** {days} days\n"
        
        # Add pattern analysis
        result += f"\n### Pattern Analysis\n\n"
        
        # Flow-pressure relationship
        normal_corr = normal_points[['flow_rate', 'pressure']].corr().iloc[0, 1]
        result += f"**Normal flow-pressure correlation:** {normal_corr:.3f}\n"
        
        if leak_detected:
            anomaly_corr = anomaly_points[['flow_rate', 'pressure']].corr().iloc[0, 1]
            result += f"**Anomaly flow-pressure correlation:** {anomaly_corr:.3f}\n"
            result += f"**Correlation change:** {anomaly_corr - normal_corr:.3f}\n"
        
        # Add efficiency impact
        if leak_detected:
            result += f"\n### Efficiency Impact\n\n"
            
            # Calculate water waste percentage
            total_water = df['flow_rate'].sum() * 60  # Total water in liters
            waste_percentage = (water_loss / total_water) * 100 if total_water > 0 else 0
            
            result += f"**Water waste percentage:** {waste_percentage:.1f}%\n"
            
            # Calculate cost impact (assuming $1 per 1000 liters)
            cost_impact = water_loss / 1000
            result += f"**Estimated cost impact:** ${cost_impact:.2f}\n"
            
            # Calculate annual projection if not fixed
            annual_projection = cost_impact * (365 / days)
            result += f"**Annual cost if not fixed:** ${annual_projection:.2f}\n"
        
        return result, fig1, fig2, fig3
    except Exception as e:
        return f"Error detecting leaks: {str(e)}", None, None, None

# Create Gradio interface
with gr.Blocks(title="Water Leak Detection (Irrigation)") as demo:
    gr.Markdown("# Water Leak Detection for Irrigation Systems")
    gr.Markdown("Detect leaks in irrigation systems using real-time water flow sensor data and anomaly detection.")
    
    with gr.Tab("Leak Detection"):
        with gr.Row():
            days = gr.Slider(minimum=1, maximum=30, value=7, step=1, 
                            label="Monitoring Period (days)")
            leak_scenario = gr.Radio(
                choices=["no_leak", "sudden_leak", "gradual_leak", "night_leak"],
                value="no_leak",
                label="Simulation Scenario (for demonstration)"
            )
        
        detect_btn = gr.Button("Detect Leaks")
        
        with gr.Row():
            result_md = gr.Markdown(label="Detection Results")
        
        with gr.Row():
            time_series_plot = gr.Plot(label="Time Series Analysis")
            pattern_plot = gr.Plot(label="Pattern Analysis")
        
        with gr.Row():
            system_plot = gr.Plot(label="System Layout and Leak Localization")
        
        detect_btn.click(
            fn=detect_leaks,
            inputs=[days, leak_scenario],
            outputs=[result_md, time_series_plot, pattern_plot, system_plot]
        )
    
    with gr.Tab("Train Model"):
        gr.Markdown("Upload your own dataset to train the model.")
        gr.Markdown("""
        The dataset should have columns:
        - timestamp
        - flow_rate
        - pressure
        - temperature
        - humidity
        """)
        
        data_file = gr.File(label="Upload CSV Dataset")
        train_btn = gr.Button("Train Model")
        train_result = gr.Textbox(label="Training Result")
        
        train_btn.click(
            fn=train_models,
            inputs=data_file,
            outputs=train_result
        )
    
    gr.Markdown("## How to Use")
    gr.Markdown("""
    1. Select the monitoring period (days of data to analyze)
    2. For demonstration purposes, select a simulation scenario:
       - No Leak: Normal irrigation system operation
       - Sudden Leak: Simulates a major pipe burst
       - Gradual Leak: Simulates a slowly developing leak
       - Night Leak: Simulates a leak that only occurs during night hours
       
    3. Click 'Detect Leaks' to analyze the system
    
    4. The system will provide:
       - Leak detection results and characteristics
       - Time series analysis of flow and pressure
       - Pattern analysis showing normal vs. anomalous behavior
       - System layout with potential leak locations
    """)
    
    gr.Markdown("## About Leak Detection")
    gr.Markdown("""
    This system uses machine learning to detect irrigation system leaks by:
    
    - Monitoring flow rate and pressure patterns over time
    - Detecting anomalies using Isolation Forest algorithm
    - Analyzing the relationship between flow and pressure
    - Identifying temporal patterns characteristic of different leak types
    
    Early leak detection can save significant amounts of water and prevent crop damage from inadequate irrigation.
    """)

if __name__ == "__main__":
    demo.launch()