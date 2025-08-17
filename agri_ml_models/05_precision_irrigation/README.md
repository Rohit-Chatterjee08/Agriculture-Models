# Precision Irrigation Management

This application uses machine learning to optimize irrigation schedules based on soil moisture data, weather forecasts, and crop-specific requirements.

## Features

- Recommends optimal irrigation amounts and timing
- Forecasts soil moisture levels over time
- Calculates water savings compared to traditional irrigation
- Adapts to different crop types and growth stages
- Uses Random Forest Regression model
- Interactive Gradio UI for easy use

## How to Use

### Installation

1. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Run the application:
   ```
   python app.py
   ```

3. Open the provided URL in your web browser to access the Gradio interface.

### Generating Irrigation Plans

1. Enter your current field conditions:
   - Soil moisture level (%)
   - Temperature (°C)
   - Humidity (%)
   - Wind speed (km/h)
   - Solar radiation (W/m²)
   - Crop type (select from dropdown)
   - Growth stage (select from dropdown)
   - Days since last irrigation
   - Rainfall forecast (mm in next 24 hours)

2. Click the "Generate Irrigation Plan" button to get personalized recommendations.

3. The system will provide:
   - Recommended irrigation amount in millimeters
   - Optimal timing for the next irrigation
   - Water savings compared to traditional irrigation
   - Visual representation of soil moisture forecast

### Training Your Own Model

1. Prepare a CSV dataset with the following columns:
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

2. Go to the "Train Model" tab in the interface.

3. Upload your CSV file and click "Train Model".

4. The application will train a new model based on your data and save it for future predictions.

## Model Details

The application uses a Random Forest Regressor model, which is well-suited for this type of prediction task because:

- It can capture complex non-linear relationships between environmental factors and irrigation needs
- It handles multiple output variables (irrigation amount and timing)
- It's robust to outliers and noisy sensor data
- It can provide feature importance information to understand key drivers of irrigation decisions

The model predicts two key outputs:
1. The optimal amount of water to apply (in mm)
2. The number of days until the next irrigation is needed

## Supported Crops

The system supports irrigation planning for various crops including:
- Corn
- Wheat
- Soybean
- Cotton
- Rice
- Potato
- Tomato

Each crop has specific moisture requirements that vary by growth stage.

## Water Conservation

The precision irrigation system typically saves 15-40% of water compared to traditional irrigation methods by:

- Applying only the amount of water needed based on current soil conditions
- Accounting for upcoming rainfall in irrigation decisions
- Adjusting water application based on crop growth stage
- Considering evapotranspiration factors (temperature, humidity, wind, solar radiation)

## Integration Possibilities

This irrigation management system can be integrated with:

- Soil moisture sensors for real-time data
- Weather APIs for improved forecast accuracy
- Automated irrigation systems for direct control
- Farm management software for comprehensive planning

## Sample Data

The application comes with sample values to demonstrate its functionality. For real-world use, replace these with actual measurements from your agricultural setting.