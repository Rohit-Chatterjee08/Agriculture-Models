# Yield Mapping and Forecasting

This application uses machine learning to forecast crop yields and generate spatial yield maps based on field conditions, management practices, and environmental factors.

## Features

- Forecasts expected crop yields for the upcoming season
- Generates spatial yield maps showing field variability
- Identifies high and low-yielding areas within fields
- Analyzes key factors affecting yield
- Provides recommendations for yield improvement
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

### Yield Forecasting

1. Enter your field and crop information:
   - **Crop information:** Crop type and planting date
   - **Soil information:** Soil type
   - **Management practices:** Fertilizer application rates (N, P, K), irrigation amount
   - **Historical data:** Previous year's yield
   - **Environmental conditions:** Spring and summer rainfall, growing degree days

2. Click the "Generate Forecast" button to get yield predictions.

3. The system will provide:
   - Yield forecast with confidence interval
   - Spatial yield map showing field variability
   - Comparison to previous years
   - Key factors affecting yield
   - Recommendations for yield improvement

### Training Your Own Model

1. Prepare a CSV dataset with the following columns:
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

2. Go to the "Train Model" tab in the interface.

3. Upload your CSV file and click "Train Model".

4. The application will train a new model based on your data and save it for future forecasts.

## Model Details

The application uses a Random Forest Regressor model, which is well-suited for yield prediction because:

- It captures complex non-linear relationships between field conditions and yield
- It handles a mix of continuous and categorical features
- It provides feature importance information to understand key yield factors
- It's robust to outliers and noisy data
- It can model spatial variability within fields

## Yield Map Generation

The yield map visualization shows the spatial variability of expected yields across a field, highlighting:

- High-yielding areas (green)
- Average-yielding areas (yellow)
- Low-yielding areas (red)
- Problem zones that may require investigation or remediation

This spatial information helps farmers implement precision agriculture practices such as variable rate application of inputs.

## Supported Crops

The system provides yield forecasts for five major crops:
- Corn
- Wheat
- Soybean
- Cotton
- Rice

## Key Factors Analyzed

The model analyzes the impact of various factors on yield:

- **Crop management:** Planting date, fertilizer application rates, irrigation
- **Soil characteristics:** Soil type, previous yield (as a proxy for soil fertility)
- **Weather conditions:** Spring and summer rainfall, growing degree days

The feature importance visualization shows which factors have the greatest influence on yield for your specific conditions.

## Recommendations

Based on the analysis, the system provides recommendations for:

- Optimizing fertilizer application rates
- Adjusting irrigation practices
- Addressing spatial variability through precision agriculture
- Investigating low-yielding areas for potential issues

## Integration Possibilities

This yield mapping and forecasting system can be integrated with:

- Precision agriculture equipment for variable rate application
- Farm management software for record-keeping and planning
- Weather data services for improved forecasts
- Satellite or drone imagery for enhanced spatial analysis

## Sample Data

The application comes with sample values to demonstrate its functionality. For real-world use, replace these with actual field data from your agricultural operation.