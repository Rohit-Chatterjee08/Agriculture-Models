import gradio as gr
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from datetime import datetime, timedelta
import networkx as nx
from pulp import LpMaximize, LpProblem, LpStatus, lpSum, LpVariable

# Path to save/load the models
MATURITY_MODEL_PATH = "maturity_model.pkl"
PRICE_MODEL_PATH = "price_model.pkl"
SCALER_PATH = "scaler.pkl"

# Sample data for demonstration
sample_data = {
    'crop_type': 'Wheat',
    'planting_date': '2025-03-15',
    'field_size': 100,
    'current_moisture': 18,
    'current_maturity_index': 85,
    'expected_yield': 8.5,
    'weather_forecast': 'Clear',
    'market_trend': 'Stable',
    'storage_capacity': 800,
    'equipment_capacity': 20,
    'labor_availability': 5
}

# Crop types and weather conditions for the interface
CROP_TYPES = ['Wheat', 'Corn', 'Soybean', 'Rice', 'Barley']
WEATHER_FORECASTS = ['Clear', 'Scattered Showers', 'Rain', 'Heavy Rain', 'Storm']
MARKET_TRENDS = ['Rising', 'Stable', 'Declining']

# Function to train the models
def train_models(data_path):
    try:
        # Load data
        df = pd.read_csv(data_path)
        
        # Assuming the dataset has these columns
        # Adjust according to your actual dataset
        maturity_features = [
            'crop_type_encoded', 'days_since_planting', 'gdd_accumulated',
            'rainfall_accumulated', 'temperature_avg', 'moisture_content'
        ]
        
        price_features = [
            'crop_type_encoded', 'month', 'year', 'local_supply',
            'global_supply', 'demand_index', 'previous_price'
        ]
        
        maturity_target = 'maturity_index'
        price_target = 'market_price'
        
        # Extract features and targets
        X_maturity = df[maturity_features]
        y_maturity = df[maturity_target]
        
        X_price = df[price_features]
        y_price = df[price_target]
        
        # Scale features
        scaler = StandardScaler()
        X_maturity_scaled = scaler.fit_transform(X_maturity)
        X_price_scaled = scaler.fit_transform(X_price)
        
        # Train models
        maturity_model = RandomForestRegressor(n_estimators=100, random_state=42)
        maturity_model.fit(X_maturity_scaled, y_maturity)
        
        price_model = RandomForestRegressor(n_estimators=100, random_state=42)
        price_model.fit(X_price_scaled, y_price)
        
        # Save models and scaler
        with open(MATURITY_MODEL_PATH, 'wb') as f:
            pickle.dump(maturity_model, f)
        with open(PRICE_MODEL_PATH, 'wb') as f:
            pickle.dump(price_model, f)
        with open(SCALER_PATH, 'wb') as f:
            pickle.dump(scaler, f)
        
        return "Models trained and saved successfully!"
    except Exception as e:
        return f"Error training models: {str(e)}"

# Function to encode categorical variables
def encode_categorical(crop_type, weather_forecast, market_trend):
    # Simple encoding for demonstration
    crop_encoding = {crop: i for i, crop in enumerate(CROP_TYPES)}
    weather_encoding = {weather: i for i, weather in enumerate(WEATHER_FORECASTS)}
    market_encoding = {trend: i for i, trend in enumerate(MARKET_TRENDS)}
    
    return (crop_encoding.get(crop_type, 0), 
            weather_encoding.get(weather_forecast, 0),
            market_encoding.get(market_trend, 0))

# Function to calculate days since planting
def days_since_planting(planting_date):
    try:
        planting_date_obj = datetime.strptime(planting_date, '%Y-%m-%d')
        current_date = datetime.now()
        return (current_date - planting_date_obj).days
    except:
        # Default to 100 days if date is invalid
        return 100

# Function to predict maturity progression
def predict_maturity(crop_type, current_maturity, days_since_planting, weather_forecast):
    # Maturity progression rates based on weather
    weather_factors = {
        'Clear': 1.0,
        'Scattered Showers': 0.9,
        'Rain': 0.7,
        'Heavy Rain': 0.5,
        'Storm': 0.3
    }
    
    # Base daily maturity increase by crop type
    crop_rates = {
        'Wheat': 1.2,
        'Corn': 1.0,
        'Soybean': 0.9,
        'Rice': 0.8,
        'Barley': 1.1
    }
    
    # Calculate base rate
    base_rate = crop_rates.get(crop_type, 1.0)
    
    # Adjust for weather
    weather_factor = weather_factors.get(weather_forecast, 1.0)
    
    # Adjust for current maturity (slows down as approaches 100)
    maturity_factor = 1.0 - (current_maturity / 150)  # Diminishing returns
    
    # Calculate daily increase
    daily_increase = base_rate * weather_factor * maturity_factor
    
    # Project for next 14 days
    days = list(range(15))
    maturity_progression = [min(100, current_maturity + daily_increase * day) for day in days]
    
    return days, maturity_progression

# Function to predict price trends
def predict_prices(crop_type, market_trend, days):
    # Base price by crop type ($/ton)
    base_prices = {
        'Wheat': 250,
        'Corn': 180,
        'Soybean': 450,
        'Rice': 350,
        'Barley': 220
    }
    
    # Price trend factors
    trend_factors = {
        'Rising': 0.005,  # 0.5% increase per day
        'Stable': 0.0,    # No change
        'Declining': -0.004  # 0.4% decrease per day
    }
    
    # Get base price
    base_price = base_prices.get(crop_type, 200)
    
    # Get trend factor
    trend_factor = trend_factors.get(market_trend, 0.0)
    
    # Calculate price progression
    price_progression = [base_price * (1 + trend_factor * day) for day in days]
    
    # Add some noise to make it realistic
    noise = np.random.normal(0, base_price * 0.01, len(days))
    price_progression = [max(0, p + n) for p, n in zip(price_progression, noise)]
    
    return price_progression

# Function to calculate moisture reduction
def predict_moisture(current_moisture, weather_forecast, days):
    # Moisture reduction rates based on weather (percentage points per day)
    weather_factors = {
        'Clear': 0.8,
        'Scattered Showers': 0.4,
        'Rain': -0.2,  # Moisture increases
        'Heavy Rain': -0.5,  # Moisture increases more
        'Storm': -1.0   # Moisture increases significantly
    }
    
    # Get weather factor
    weather_factor = weather_factors.get(weather_forecast, 0.0)
    
    # Calculate moisture progression
    moisture_progression = [max(10, min(30, current_moisture - weather_factor * day)) for day in days]
    
    return moisture_progression

# Function to calculate optimal harvest date
def calculate_optimal_date(maturity_progression, moisture_progression, price_progression, 
                          yield_estimate, field_size, equipment_capacity, labor_availability):
    # Calculate quality factor based on maturity and moisture
    # Optimal maturity: 95-100%, Optimal moisture: 13-15%
    quality_factors = []
    
    for maturity, moisture in zip(maturity_progression, moisture_progression):
        # Maturity quality factor (peaks at 100%)
        if maturity >= 95:
            maturity_factor = 1.0
        else:
            maturity_factor = maturity / 95
        
        # Moisture quality factor (peaks at 14%)
        if 13 <= moisture <= 15:
            moisture_factor = 1.0
        elif moisture < 13:
            moisture_factor = 0.9 + (moisture - 10) / 30  # Penalty for too dry
        else:  # moisture > 15
            moisture_factor = 1.0 - (moisture - 15) / 30  # Penalty for too wet
            
        # Combined quality factor
        quality_factor = (maturity_factor * 0.6) + (moisture_factor * 0.4)
        quality_factors.append(quality_factor)
    
    # Calculate effective yield (tons) based on quality
    effective_yields = [yield_estimate * field_size * quality for quality in quality_factors]
    
    # Calculate revenue potential for each day
    revenues = [yield_val * price for yield_val, price in zip(effective_yields, price_progression)]
    
    # Calculate harvest duration (days) based on equipment and labor
    harvest_capacity = min(equipment_capacity, labor_availability * 4)  # Assume 4 hectares per labor unit
    harvest_duration = field_size / harvest_capacity
    harvest_duration = max(1, round(harvest_duration))
    
    # Calculate weather risk factor (higher for longer harvest duration)
    weather_risk_factors = []
    for i in range(len(maturity_progression)):
        # Base risk increases with days in future
        base_risk = i * 0.02
        
        # Additional risk for longer harvest operations
        duration_risk = harvest_duration * 0.01
        
        # Combined risk (capped at 0.5 or 50%)
        risk_factor = min(0.5, base_risk + duration_risk)
        weather_risk_factors.append(risk_factor)
    
    # Calculate risk-adjusted revenue
    risk_adjusted_revenues = [rev * (1 - risk) for rev, risk in zip(revenues, weather_risk_factors)]
    
    # Find optimal harvest date (day with maximum risk-adjusted revenue)
    optimal_day = np.argmax(risk_adjusted_revenues)
    
    # Calculate start and end dates
    current_date = datetime.now()
    optimal_date = current_date + timedelta(days=optimal_day)
    harvest_end_date = optimal_date + timedelta(days=harvest_duration)
    
    return (optimal_day, optimal_date, harvest_duration, harvest_end_date, 
            quality_factors, effective_yields, revenues, risk_adjusted_revenues, weather_risk_factors)

# Function to optimize harvest schedule
def optimize_harvest(crop_type, planting_date, field_size, current_moisture, 
                    current_maturity_index, expected_yield, weather_forecast, 
                    market_trend, storage_capacity, equipment_capacity, labor_availability):
    try:
        # Calculate days since planting
        days_planted = days_since_planting(planting_date)
        
        # Generate day range for predictions (0 to 14 days in future)
        days = list(range(15))
        
        # Predict maturity progression
        _, maturity_progression = predict_maturity(crop_type, current_maturity_index, days_planted, weather_forecast)
        
        # Predict moisture progression
        moisture_progression = predict_moisture(current_moisture, weather_forecast, days)
        
        # Predict price progression
        price_progression = predict_prices(crop_type, market_trend, days)
        
        # Calculate optimal harvest date
        (optimal_day, optimal_date, harvest_duration, harvest_end_date, 
         quality_factors, effective_yields, revenues, risk_adjusted_revenues, 
         weather_risk_factors) = calculate_optimal_date(
            maturity_progression, moisture_progression, price_progression, 
            expected_yield, field_size, equipment_capacity, labor_availability)
        
        # Create harvest timing visualization
        fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        
        # Plot 1: Maturity and Moisture
        ax1.plot(days, maturity_progression, 'g-', label='Maturity Index (%)')
        ax1_twin = ax1.twinx()
        ax1_twin.plot(days, moisture_progression, 'b-', label='Moisture Content (%)')
        
        # Highlight optimal harvest window
        ax1.axvspan(optimal_day, optimal_day + harvest_duration, alpha=0.2, color='green')
        ax1.axvline(x=optimal_day, color='red', linestyle='--', label=f'Optimal Start (Day {optimal_day})')
        
        # Add labels and legend
        ax1.set_ylabel('Maturity Index (%)')
        ax1_twin.set_ylabel('Moisture Content (%)')
        ax1.set_title(f'Crop Maturity and Moisture Progression - {crop_type}')
        
        # Combine legends
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax1_twin.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        # Plot 2: Price and Revenue
        ax2.plot(days, price_progression, 'm-', label='Market Price ($/ton)')
        ax2_twin = ax2.twinx()
        ax2_twin.plot(days, risk_adjusted_revenues, 'c-', label='Risk-Adjusted Revenue ($)')
        
        # Highlight optimal harvest window
        ax2.axvspan(optimal_day, optimal_day + harvest_duration, alpha=0.2, color='green')
        ax2.axvline(x=optimal_day, color='red', linestyle='--')
        
        # Add labels and legend
        ax2.set_xlabel('Days from Today')
        ax2.set_ylabel('Market Price ($/ton)')
        ax2_twin.set_ylabel('Risk-Adjusted Revenue ($)')
        
        # Combine legends
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        plt.tight_layout()
        
        # Create quality and risk visualization
        fig2, (ax3, ax4) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        
        # Plot 3: Quality Factors
        ax3.plot(days, quality_factors, 'g-', label='Quality Factor')
        ax3.plot(days, [y / (expected_yield * field_size) for y in effective_yields], 'b-', label='Effective Yield Factor')
        
        # Highlight optimal harvest window
        ax3.axvspan(optimal_day, optimal_day + harvest_duration, alpha=0.2, color='green')
        ax3.axvline(x=optimal_day, color='red', linestyle='--')
        
        # Add labels and legend
        ax3.set_ylabel('Factor Value (0-1)')
        ax3.set_title('Crop Quality and Yield Factors')
        ax3.legend(loc='upper left')
        ax3.grid(True)
        
        # Plot 4: Weather Risk
        ax4.plot(days, weather_risk_factors, 'r-', label='Weather Risk Factor')
        ax4.plot(days, [1 - risk for risk in weather_risk_factors], 'g-', label='Weather Confidence')
        
        # Highlight optimal harvest window
        ax4.axvspan(optimal_day, optimal_day + harvest_duration, alpha=0.2, color='green')
        ax4.axvline(x=optimal_day, color='red', linestyle='--')
        
        # Add labels and legend
        ax4.set_xlabel('Days from Today')
        ax4.set_ylabel('Risk/Confidence Factor (0-1)')
        ax4.set_title('Weather Risk Assessment')
        ax4.legend(loc='upper left')
        ax4.grid(True)
        
        plt.tight_layout()
        
        # Create harvest logistics visualization
        fig3, ax5 = plt.subplots(figsize=(12, 8))
        
        # Create a Gantt chart for harvest operations
        
        # Define operations
        operations = [
            {'name': 'Equipment Preparation', 'start': -2, 'duration': 2},
            {'name': 'Harvesting', 'start': optimal_day, 'duration': harvest_duration},
            {'name': 'Transport to Storage', 'start': optimal_day, 'duration': harvest_duration + 1},
            {'name': 'Quality Testing', 'start': optimal_day + 1, 'duration': harvest_duration},
            {'name': 'Drying (if needed)', 'start': optimal_day + 1, 'duration': harvest_duration + 2},
            {'name': 'Storage', 'start': optimal_day + 2, 'duration': 10}
        ]
        
        # Plot operations
        for i, op in enumerate(operations):
            ax5.barh(i, op['duration'], left=op['start'], height=0.5, 
                    color=plt.cm.tab10(i % 10), alpha=0.8)
            ax5.text(op['start'] + op['duration']/2, i, op['name'], 
                    ha='center', va='center', color='black', fontweight='bold')
        
        # Add today and optimal day markers
        ax5.axvline(x=0, color='blue', linestyle='-', linewidth=2, label='Today')
        ax5.axvline(x=optimal_day, color='red', linestyle='--', linewidth=2, label='Optimal Harvest Start')
        
        # Set labels and title
        ax5.set_yticks([])
        ax5.set_xlabel('Days from Today')
        ax5.set_title('Harvest Operations Schedule')
        ax5.legend(loc='upper right')
        ax5.grid(True, axis='x')
        
        # Set x-axis limits
        ax5.set_xlim(-3, 15)
        
        plt.tight_layout()
        
        # Create result text
        result = f"## Crop Harvesting Optimization: {crop_type}\n\n"
        
        # Format optimal date
        optimal_date_str = optimal_date.strftime('%A, %B %d, %Y')
        harvest_end_str = harvest_end_date.strftime('%A, %B %d, %Y')
        
        result += f"### Optimal Harvest Schedule\n\n"
        result += f"**Optimal harvest start date:** {optimal_date_str} ({optimal_day} days from today)\n"
        result += f"**Estimated harvest duration:** {harvest_duration} days\n"
        result += f"**Harvest completion date:** {harvest_end_str}\n\n"
        
        # Add crop condition information
        result += f"### Crop Condition at Optimal Harvest\n\n"
        result += f"**Maturity index:** {maturity_progression[optimal_day]:.1f}%\n"
        result += f"**Moisture content:** {moisture_progression[optimal_day]:.1f}%\n"
        result += f"**Quality factor:** {quality_factors[optimal_day]:.2f} (1.00 is ideal)\n\n"
        
        # Add economic analysis
        result += f"### Economic Analysis\n\n"
        result += f"**Expected yield:** {expected_yield:.2f} tons/ha\n"
        result += f"**Field size:** {field_size} hectares\n"
        result += f"**Total production:** {effective_yields[optimal_day]:.1f} tons\n"
        result += f"**Estimated market price:** ${price_progression[optimal_day]:.2f}/ton\n"
        result += f"**Gross revenue:** ${revenues[optimal_day]:.2f}\n"
        result += f"**Weather risk factor:** {weather_risk_factors[optimal_day]:.2f} ({weather_risk_factors[optimal_day]*100:.0f}% risk)\n"
        result += f"**Risk-adjusted revenue:** ${risk_adjusted_revenues[optimal_day]:.2f}\n\n"
        
        # Add resource requirements
        result += f"### Resource Requirements\n\n"
        result += f"**Equipment needed:** {min(equipment_capacity, field_size)} ha/day capacity\n"
        result += f"**Labor needed:** {min(labor_availability, field_size/4)} workers\n"
        
        # Check if storage is sufficient
        total_production = effective_yields[optimal_day]
        if total_production > storage_capacity:
            result += f"**Storage alert:** Insufficient storage capacity. Need {total_production:.1f} tons but only have {storage_capacity} tons capacity.\n"
            result += f"**Recommendation:** Arrange for additional {total_production - storage_capacity:.1f} tons of storage or plan for immediate sale.\n\n"
        else:
            result += f"**Storage utilization:** {total_production/storage_capacity*100:.1f}% ({total_production:.1f} tons out of {storage_capacity} tons capacity)\n\n"
        
        # Add weather considerations
        result += f"### Weather Considerations\n\n"
        result += f"**Current forecast:** {weather_forecast}\n"
        
        if weather_forecast in ['Rain', 'Heavy Rain', 'Storm']:
            result += f"**Weather alert:** Challenging harvest conditions expected. Consider:\n"
            result += f"- Monitoring forecast updates closely\n"
            result += f"- Preparing additional drying capacity\n"
            result += f"- Having contingency equipment ready\n\n"
        else:
            result += f"**Weather outlook:** Favorable conditions for harvest operations.\n\n"
        
        # Add recommendations
        result += f"### Recommendations\n\n"
        
        # Maturity-based recommendations
        if maturity_progression[optimal_day] < 90:
            result += f"- Consider delaying harvest if weather permits, as crop is not fully mature.\n"
        
        # Moisture-based recommendations
        if moisture_progression[optimal_day] > 18:
            result += f"- Plan for additional drying capacity as moisture content is high.\n"
        
        # Market-based recommendations
        if market_trend == 'Rising':
            result += f"- Consider slight delay if storage is available, as prices are trending upward.\n"
        elif market_trend == 'Declining':
            result += f"- Consider harvesting at earliest acceptable maturity to maximize price.\n"
        
        # Equipment recommendations
        if field_size / equipment_capacity > 7:
            result += f"- Consider additional equipment rental to reduce harvest duration.\n"
        
        # Storage recommendations
        if total_production > 0.9 * storage_capacity:
            result += f"- Monitor storage capacity closely as production will utilize most available space.\n"
        
        return result, fig1, fig2, fig3
    except Exception as e:
        return f"Error optimizing harvest: {str(e)}", None, None, None

# Create Gradio interface
with gr.Blocks(title="Crop Harvesting Optimization") as demo:
    gr.Markdown("# Crop Harvesting Optimization")
    gr.Markdown("Determine optimal harvesting times based on weather predictions, crop maturity indices, and market demand.")
    
    with gr.Tab("Harvest Optimizer"):
        with gr.Row():
            with gr.Column():
                crop_type = gr.Dropdown(choices=CROP_TYPES, value=sample_data['crop_type'], 
                                       label="Crop Type")
                planting_date = gr.Textbox(value=sample_data['planting_date'], 
                                          label="Planting Date (YYYY-MM-DD)")
                field_size = gr.Slider(minimum=1, maximum=500, value=sample_data['field_size'], 
                                      label="Field Size (hectares)")
                current_moisture = gr.Slider(minimum=10, maximum=30, value=sample_data['current_moisture'], 
                                           label="Current Moisture Content (%)")
                current_maturity_index = gr.Slider(minimum=50, maximum=100, value=sample_data['current_maturity_index'], 
                                                 label="Current Maturity Index (%)")
                expected_yield = gr.Slider(minimum=1, maximum=15, value=sample_data['expected_yield'], 
                                         label="Expected Yield (tons/ha)")
            
            with gr.Column():
                weather_forecast = gr.Dropdown(choices=WEATHER_FORECASTS, value=sample_data['weather_forecast'], 
                                             label="Weather Forecast (Next 7 Days)")
                market_trend = gr.Dropdown(choices=MARKET_TRENDS, value=sample_data['market_trend'], 
                                          label="Market Price Trend")
                storage_capacity = gr.Slider(minimum=100, maximum=2000, value=sample_data['storage_capacity'], 
                                           label="Available Storage Capacity (tons)")
                equipment_capacity = gr.Slider(minimum=5, maximum=50, value=sample_data['equipment_capacity'], 
                                             label="Harvesting Equipment Capacity (ha/day)")
                labor_availability = gr.Slider(minimum=1, maximum=20, value=sample_data['labor_availability'], 
                                             label="Available Labor (workers)")
        
        optimize_btn = gr.Button("Optimize Harvest Schedule")
        
        with gr.Row():
            result_md = gr.Markdown(label="Optimization Results")
        
        with gr.Row():
            timing_plot = gr.Plot(label="Harvest Timing Analysis")
            quality_plot = gr.Plot(label="Quality and Risk Analysis")
        
        with gr.Row():
            logistics_plot = gr.Plot(label="Harvest Logistics Schedule")
        
        optimize_btn.click(
            fn=optimize_harvest,
            inputs=[
                crop_type, planting_date, field_size, current_moisture, 
                current_maturity_index, expected_yield, weather_forecast, 
                market_trend, storage_capacity, equipment_capacity, labor_availability
            ],
            outputs=[result_md, timing_plot, quality_plot, logistics_plot]
        )
    
    with gr.Tab("Train Model"):
        gr.Markdown("Upload your own dataset to train the models.")
        gr.Markdown("""
        The dataset should have columns for:
        
        **Maturity Model:**
        - crop_type_encoded
        - days_since_planting
        - gdd_accumulated
        - rainfall_accumulated
        - temperature_avg
        - moisture_content
        - maturity_index (target)
        
        **Price Model:**
        - crop_type_encoded
        - month
        - year
        - local_supply
        - global_supply
        - demand_index
        - previous_price
        - market_price (target)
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
    1. Enter your crop and field information:
       - Crop type and planting date
       - Field size and expected yield
       - Current moisture content and maturity index
       
    2. Enter external factors:
       - Weather forecast for the coming week
       - Market price trend
       - Available resources (storage, equipment, labor)
       
    3. Click 'Optimize Harvest Schedule' to get recommendations
    
    4. The system will provide:
       - Optimal harvest start date and duration
       - Economic analysis and resource requirements
       - Visualizations of crop maturity, quality factors, and logistics
       - Specific recommendations based on your situation
    """)
    
    gr.Markdown("## About Harvest Optimization")
    gr.Markdown("""
    This system balances multiple factors to determine the optimal harvest timing:
    
    - Crop maturity and moisture content
    - Weather conditions and forecast
    - Market prices and trends
    - Available resources and constraints
    - Quality and yield optimization
    
    The goal is to maximize revenue while managing risks from weather, quality degradation, and market fluctuations.
    """)

if __name__ == "__main__":
    demo.launch()