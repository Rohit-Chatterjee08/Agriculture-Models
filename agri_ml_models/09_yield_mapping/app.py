import gradio as gr
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from datetime import datetime, timedelta

# Path to save/load the model
MODEL_PATH = "yield_forecast_model.pkl"
SCALER_PATH = "scaler.pkl"

# Sample data for demonstration
sample_data = {
    'crop_type': 'Corn',
    'planting_date': '2025-04-15',
    'soil_type': 'Loam',
    'nitrogen_applied': 180,
    'phosphorus_applied': 60,
    'potassium_applied': 80,
    'previous_yield': 9.5,
    'rainfall_spring': 200,
    'rainfall_summer': 300,
    'gdd_accumulated': 2800,
    'irrigation_applied': 100
}

# Crop types and soil types for the interface
CROP_TYPES = ['Corn', 'Wheat', 'Soybean', 'Cotton', 'Rice']
SOIL_TYPES = ['Sandy', 'Loamy', 'Clay', 'Silt', 'Peat']

# Function to train the model
def train_model(data_path):
    try:
        # Load data
        df = pd.read_csv(data_path)
        
        # Assuming the dataset has these columns
        # Adjust according to your actual dataset
        features = [
            'crop_type_encoded', 'planting_date_doy', 'soil_type_encoded',
            'nitrogen_applied', 'phosphorus_applied', 'potassium_applied',
            'previous_yield', 'rainfall_spring', 'rainfall_summer',
            'gdd_accumulated', 'irrigation_applied'
        ]
        
        target = 'yield'
        
        # Extract features and target
        X = df[features]
        y = df[target]
        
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
def encode_categorical(crop_type, soil_type):
    # Simple encoding for demonstration
    crop_encoding = {crop: i for i, crop in enumerate(CROP_TYPES)}
    soil_encoding = {soil: i for i, soil in enumerate(SOIL_TYPES)}
    
    return crop_encoding.get(crop_type, 0), soil_encoding.get(soil_type, 0)

# Function to convert date to day of year
def date_to_doy(date_str):
    try:
        date_obj = datetime.strptime(date_str, '%Y-%m-%d')
        return date_obj.timetuple().tm_yday
    except:
        # Default to mid-spring if date is invalid
        return 105  # April 15th

# Function to generate a yield map
def generate_yield_map(crop_type, soil_type, nitrogen_applied, previous_yield):
    # Create a grid for the field (50x50)
    grid_size = 50
    field = np.zeros((grid_size, grid_size))
    
    # Base yield based on inputs
    base_yield = previous_yield * (0.8 + 0.4 * (nitrogen_applied / 200))
    
    # Adjust based on crop and soil type
    crop_factor = {
        'Corn': 1.0,
        'Wheat': 0.7,
        'Soybean': 0.8,
        'Cotton': 0.9,
        'Rice': 1.1
    }.get(crop_type, 1.0)
    
    soil_factor = {
        'Sandy': 0.8,
        'Loamy': 1.1,
        'Clay': 0.9,
        'Silt': 1.0,
        'Peat': 0.95
    }.get(soil_type, 1.0)
    
    base_yield *= crop_factor * soil_factor
    
    # Create spatial patterns
    x = np.linspace(0, 1, grid_size)
    y = np.linspace(0, 1, grid_size)
    X, Y = np.meshgrid(x, y)
    
    # Add some spatial variation
    # Higher yields in the center, lower at edges
    center_pattern = 1 - 0.3 * np.sqrt((X - 0.5)**2 + (Y - 0.5)**2)
    
    # Add a diagonal gradient
    diagonal_pattern = 0.2 * (X + Y)
    
    # Add some random soil variation
    np.random.seed(42)  # For reproducibility
    soil_variation = 0.15 * np.random.rand(grid_size, grid_size)
    
    # Combine patterns
    pattern = center_pattern + diagonal_pattern + soil_variation
    
    # Scale pattern to create yield map
    min_yield = base_yield * 0.7
    max_yield = base_yield * 1.3
    yield_map = min_yield + pattern * (max_yield - min_yield)
    
    # Add some "problem areas" with lower yield
    # Circular area in top left
    for i in range(grid_size):
        for j in range(grid_size):
            dist = np.sqrt((i/grid_size - 0.2)**2 + (j/grid_size - 0.2)**2)
            if dist < 0.15:
                yield_map[i, j] *= 0.6
    
    # Rectangular area in bottom right
    yield_map[35:45, 30:40] *= 0.7
    
    return yield_map

# Function to make predictions
def predict_yield(crop_type, planting_date, soil_type, nitrogen_applied, 
                 phosphorus_applied, potassium_applied, previous_yield,
                 rainfall_spring, rainfall_summer, gdd_accumulated, irrigation_applied):
    try:
        # Check if model exists, if not, create a simple one
        if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
            # Create a simple model for demonstration
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            scaler = StandardScaler()
            
            # Sample training data (simplified for demonstration)
            X_train = np.array([
                # crop, doy, soil, N,   P,  K,  prev, rain_sp, rain_su, gdd,  irrig
                [0,    105,  1,    180, 60, 80, 9.5,  200,     300,    2800, 100],  # Corn, Loam
                [0,    110,  0,    160, 50, 70, 8.0,  180,     250,    2700, 150],  # Corn, Sandy
                [1,    90,   1,    120, 40, 60, 4.0,  220,     280,    1800, 80],   # Wheat, Loam
                [2,    135,  2,    100, 45, 90, 3.5,  150,     320,    2200, 120],  # Soybean, Clay
                [3,    120,  3,    140, 55, 75, 2.0,  190,     270,    2500, 200],  # Cotton, Silt
            ])
            
            # Target: yield (tons/ha)
            y_train = np.array([10.2, 8.5, 4.2, 3.8, 2.2])
            
            # Fit the model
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
        
        # Encode categorical variables
        crop_encoded, soil_encoded = encode_categorical(crop_type, soil_type)
        
        # Convert planting date to day of year
        planting_doy = date_to_doy(planting_date)
        
        # Prepare input data
        input_data = np.array([[
            crop_encoded, planting_doy, soil_encoded,
            nitrogen_applied, phosphorus_applied, potassium_applied,
            previous_yield, rainfall_spring, rainfall_summer,
            gdd_accumulated, irrigation_applied
        ]])
        
        # Scale input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        
        # Generate yield map
        yield_map = generate_yield_map(crop_type, soil_type, nitrogen_applied, previous_yield)
        
        # Calculate field statistics
        avg_yield = np.mean(yield_map)
        min_yield = np.min(yield_map)
        max_yield = np.max(yield_map)
        std_yield = np.std(yield_map)
        
        # Calculate total production
        field_size_ha = 25  # Assume 25 hectares
        total_production = avg_yield * field_size_ha
        
        # Create yield map visualization
        fig1, ax1 = plt.subplots(figsize=(10, 8))
        
        # Create a custom colormap from red to green
        cmap = mcolors.LinearSegmentedColormap.from_list("yield_cmap", ["red", "yellow", "green"])
        
        # Plot the yield map
        im = ax1.imshow(yield_map, cmap=cmap, interpolation='nearest')
        ax1.set_title(f'Yield Map for {crop_type} ({soil_type} Soil)')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax1)
        cbar.set_label('Yield (tons/ha)')
        
        # Add annotations for problem areas
        ax1.annotate('Low yield area\n(drainage issue)', 
                    xy=(10, 10), xytext=(15, 15),
                    arrowprops=dict(facecolor='black', shrink=0.05),
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1))
        
        ax1.annotate('Compaction\nzone', 
                    xy=(35, 35), xytext=(40, 25),
                    arrowprops=dict(facecolor='black', shrink=0.05),
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1))
        
        # Create yield forecast visualization
        fig2, (ax2, ax3) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Yield forecast with confidence interval
        # Create some historical data for context
        years = np.arange(2020, 2026)
        historical_yields = [
            previous_yield * 0.85,
            previous_yield * 0.92,
            previous_yield * 0.88,
            previous_yield * 1.05,
            previous_yield,
            prediction  # Current year forecast
        ]
        
        # Calculate confidence interval (simplified)
        ci_lower = prediction * 0.9
        ci_upper = prediction * 1.1
        
        ax2.plot(years, historical_yields, 'o-', color='blue')
        ax2.axhline(y=previous_yield, color='gray', linestyle='--', label='Previous Year')
        
        # Highlight the forecast
        ax2.plot(years[-1], prediction, 'o', color='green', markersize=10)
        ax2.fill_between([years[-1]-0.2, years[-1]+0.2], [ci_lower, ci_lower], 
                        [ci_upper, ci_upper], color='green', alpha=0.3)
        
        ax2.set_xlabel('Year')
        ax2.set_ylabel('Yield (tons/ha)')
        ax2.set_title('Historical and Forecasted Yield')
        ax2.grid(True)
        
        # Plot 2: Feature importance
        # For demonstration, use some reasonable feature importances
        features = [
            'Nitrogen', 'GDD', 'Rainfall (Summer)', 
            'Previous Yield', 'Planting Date', 
            'Rainfall (Spring)', 'Irrigation', 
            'Potassium', 'Phosphorus', 'Soil Type', 'Crop Type'
        ]
        
        importances = [0.25, 0.18, 0.15, 0.12, 0.08, 0.07, 0.05, 0.04, 0.03, 0.02, 0.01]
        
        # Sort by importance
        sorted_idx = np.argsort(importances)
        ax3.barh(np.array(features)[sorted_idx], np.array(importances)[sorted_idx], color='green')
        ax3.set_xlabel('Importance')
        ax3.set_title('Feature Importance for Yield Prediction')
        
        plt.tight_layout()
        
        # Create result text
        result = f"## Yield Forecast for {crop_type}\n\n"
        result += f"**Forecasted yield:** {prediction:.2f} tons/ha\n"
        result += f"**Confidence interval:** {ci_lower:.2f} - {ci_upper:.2f} tons/ha\n\n"
        
        result += f"**Field statistics:**\n"
        result += f"- Average yield: {avg_yield:.2f} tons/ha\n"
        result += f"- Minimum yield: {min_yield:.2f} tons/ha\n"
        result += f"- Maximum yield: {max_yield:.2f} tons/ha\n"
        result += f"- Yield variability: {std_yield:.2f} tons/ha (standard deviation)\n\n"
        
        result += f"**Total production estimate:** {total_production:.1f} tons (assuming 25 ha field)\n\n"
        
        # Add comparison to previous year
        change = ((prediction - previous_yield) / previous_yield) * 100
        result += f"**Comparison to previous year:** "
        if change > 0:
            result += f"{change:.1f}% increase\n\n"
        else:
            result += f"{abs(change):.1f}% decrease\n\n"
        
        # Add key factors affecting yield
        result += f"**Key factors affecting yield:**\n"
        result += f"1. Nitrogen application ({nitrogen_applied} kg/ha)\n"
        result += f"2. Growing degree days ({gdd_accumulated})\n"
        result += f"3. Summer rainfall ({rainfall_summer} mm)\n\n"
        
        # Add recommendations
        result += f"## Recommendations\n\n"
        
        # Nitrogen recommendation
        if nitrogen_applied < 150:
            result += "- Consider increasing nitrogen application for higher yield potential\n"
        elif nitrogen_applied > 200:
            result += "- Current nitrogen application is high; consider reducing to optimize cost and environmental impact\n"
        
        # Irrigation recommendation
        if irrigation_applied < 80:
            result += "- Irrigation appears insufficient; consider increasing irrigation during key growth stages\n"
        
        # Spatial variability recommendation
        if std_yield / avg_yield > 0.15:  # If coefficient of variation > 15%
            result += "- High spatial variability detected; consider variable rate application for inputs\n"
            result += "- Investigate low-yielding areas for drainage or compaction issues\n"
        
        return result, fig1, fig2
    except Exception as e:
        return f"Error making prediction: {str(e)}", None, None

# Create Gradio interface
with gr.Blocks(title="Yield Mapping and Forecasting") as demo:
    gr.Markdown("# Yield Mapping and Forecasting")
    gr.Markdown("Forecast crop yields for upcoming seasons using historical yield maps and sensor data.")
    
    with gr.Tab("Yield Forecast"):
        with gr.Row():
            with gr.Column():
                crop_type = gr.Dropdown(choices=CROP_TYPES, value=sample_data['crop_type'], 
                                       label="Crop Type")
                planting_date = gr.Textbox(value=sample_data['planting_date'], 
                                          label="Planting Date (YYYY-MM-DD)")
                soil_type = gr.Dropdown(choices=SOIL_TYPES, value=sample_data['soil_type'], 
                                       label="Soil Type")
                nitrogen_applied = gr.Slider(minimum=0, maximum=300, value=sample_data['nitrogen_applied'], 
                                           label="Nitrogen Applied (kg/ha)")
                phosphorus_applied = gr.Slider(minimum=0, maximum=150, value=sample_data['phosphorus_applied'], 
                                             label="Phosphorus Applied (kg/ha)")
                potassium_applied = gr.Slider(minimum=0, maximum=200, value=sample_data['potassium_applied'], 
                                            label="Potassium Applied (kg/ha)")
            
            with gr.Column():
                previous_yield = gr.Slider(minimum=0, maximum=15, value=sample_data['previous_yield'], 
                                          label="Previous Year's Yield (tons/ha)")
                rainfall_spring = gr.Slider(minimum=0, maximum=500, value=sample_data['rainfall_spring'], 
                                          label="Spring Rainfall (mm)")
                rainfall_summer = gr.Slider(minimum=0, maximum=500, value=sample_data['rainfall_summer'], 
                                          label="Summer Rainfall (mm)")
                gdd_accumulated = gr.Slider(minimum=0, maximum=4000, value=sample_data['gdd_accumulated'], 
                                          label="Growing Degree Days Accumulated")
                irrigation_applied = gr.Slider(minimum=0, maximum=500, value=sample_data['irrigation_applied'], 
                                             label="Irrigation Applied (mm)")
        
        forecast_btn = gr.Button("Generate Forecast")
        
        with gr.Row():
            result_md = gr.Markdown(label="Forecast Results")
        
        with gr.Row():
            yield_map = gr.Plot(label="Yield Map")
            forecast_plot = gr.Plot(label="Yield Forecast and Feature Importance")
        
        forecast_btn.click(
            fn=predict_yield,
            inputs=[
                crop_type, planting_date, soil_type, nitrogen_applied, 
                phosphorus_applied, potassium_applied, previous_yield,
                rainfall_spring, rainfall_summer, gdd_accumulated, irrigation_applied
            ],
            outputs=[result_md, yield_map, forecast_plot]
        )
    
    with gr.Tab("Train Model"):
        gr.Markdown("Upload your own dataset to train the model.")
        gr.Markdown("""
        The dataset should have columns:
        - crop_type_encoded
        - planting_date_doy (day of year)
        - soil_type_encoded
        - nitrogen_applied
        - phosphorus_applied
        - potassium_applied
        - previous_yield
        - rainfall_spring
        - rainfall_summer
        - gdd_accumulated
        - irrigation_applied
        - yield (target variable)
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
    1. Enter your field and crop information:
       - Crop type and planting date
       - Soil type
       - Fertilizer application rates
       - Previous year's yield
       - Weather conditions (rainfall, growing degree days)
       - Irrigation amount
       
    2. Click 'Generate Forecast' to get yield predictions
    
    3. The system will provide:
       - Yield forecast with confidence interval
       - Spatial yield map showing field variability
       - Comparison to previous years
       - Key factors affecting yield
       - Recommendations for yield improvement
    """)
    
    gr.Markdown("## About Yield Mapping")
    gr.Markdown("""
    Yield mapping combines historical yield data, soil characteristics, weather patterns, and management practices to:
    
    - Forecast expected yields for the upcoming season
    - Identify spatial patterns and problem areas in fields
    - Understand the impact of different factors on yield
    - Guide precision agriculture decisions
    
    This tool helps farmers make data-driven decisions about input application, field management, and harvest planning.
    """)

if __name__ == "__main__":
    demo.launch()