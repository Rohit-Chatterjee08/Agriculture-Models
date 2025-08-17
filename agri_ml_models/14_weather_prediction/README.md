# Weather Prediction for Agriculture

This application uses machine learning to forecast local weather variables specifically tailored for agricultural planning and decision-making.

## Features

- Provides 14-day weather forecasts (temperature, rainfall, humidity)
- Analyzes weather patterns in the context of crop-specific requirements
- Calculates crop suitability scores based on forecast conditions
- Identifies agricultural risks (disease pressure, heat/water stress, frost)
- Issues weather alerts with recommended actions
- Uses LSTM neural networks for time-series forecasting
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

### Weather Forecasting

1. Enter your farm location details:
   - **Location information:** Farm name, coordinates (latitude, longitude), elevation
   - **Agricultural context:** Current season, primary crop being grown
   - **Data parameters:** Historical data period to consider

2. Click the "Generate Weather Forecast" button to get predictions.

3. The system will provide:
   - 14-day weather forecast (temperature, rainfall, humidity)
   - Agricultural impact analysis for your specific crop
   - Weather alerts and recommendations
   - Visualizations of forecast data and crop suitability

### Training Your Own Models

1. Prepare a CSV dataset with the following columns:
   - date
   - temperature
   - rainfall
   - humidity
   - pressure
   - wind_speed
   - solar_radiation

2. Go to the "Train Model" tab in the interface.

3. Upload your CSV file and click "Train Models".

4. The application will train new models based on your data and save them for future forecasts.

## Model Details

The application uses three LSTM (Long Short-Term Memory) neural networks:

1. **Temperature Model:**
   - Predicts daily temperature based on historical weather patterns
   - Accounts for seasonal trends and location-specific factors
   - Provides confidence intervals for temperature forecasts

2. **Rainfall Model:**
   - Predicts precipitation patterns and amounts
   - Identifies potential dry spells or heavy rainfall events
   - Helps plan irrigation and field operations

3. **Humidity Model:**
   - Forecasts relative humidity levels
   - Important for disease risk assessment and spray operations
   - Contributes to overall growing conditions analysis

These models use time-series analysis to capture temporal patterns and dependencies in weather data.

## Agricultural Impact Analysis

The system analyzes weather forecasts in the context of crop-specific requirements:

- **Crop Suitability Index:** Scores daily conditions (0-100) based on how well they match the optimal growing conditions for your crop
- **Temperature Analysis:** Compares forecast temperatures with crop-specific optimal ranges
- **Rainfall Assessment:** Evaluates if predicted precipitation will meet crop water requirements
- **Humidity Evaluation:** Assesses disease risk based on humidity levels

## Supported Crops

The system provides crop-specific analysis for seven major crops:
- Corn
- Wheat
- Soybean
- Cotton
- Rice
- Potato
- Tomato

Each crop has defined optimal ranges for temperature, rainfall, and humidity that are used to calculate suitability scores and recommendations.

## Weather Alerts

The system identifies potential weather risks and issues alerts for:
- High temperatures (heat stress)
- Low temperatures (frost risk)
- Heavy rainfall (flooding, field access issues)
- Drought conditions (water stress)
- High humidity (disease pressure)

Each alert includes:
- The specific dates affected
- Potential impact on crops and operations
- Recommended actions to mitigate risks

## Recommendations

Based on the forecast and crop requirements, the system provides actionable recommendations for:
- Irrigation scheduling
- Disease management
- Heat/cold protection
- Field operation planning
- Resource allocation

## Integration Possibilities

This agricultural weather forecasting system can be integrated with:
- Irrigation controllers
- Farm management software
- Spray scheduling tools
- Crop growth models
- Decision support systems

## Location-Specific Forecasting

The system adjusts forecasts based on:
- Latitude (affects temperature patterns)
- Elevation (affects temperature and precipitation)
- Season (accounts for seasonal weather patterns)
- Historical weather trends

## Sample Data

The application generates synthetic historical weather data to demonstrate its functionality. For real-world use, you can train the models with actual weather data from your location.