# Crop Yield Prediction

This application uses machine learning to predict crop yield based on soil characteristics and weather data.

## Features

- Predicts crop yield in tons per hectare
- Uses Random Forest Regression model
- Allows training with custom datasets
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

### Prediction

1. Adjust the sliders to input your soil and weather parameters:
   - Soil Nitrogen (kg/ha)
   - Soil Phosphorus (kg/ha)
   - Soil Potassium (kg/ha)
   - Temperature (°C)
   - Humidity (%)
   - pH
   - Rainfall (mm)

2. Click the "Predict Yield" button to get the estimated crop yield.

### Training Your Own Model

1. Prepare a CSV dataset with the following columns:
   - soil_nitrogen
   - soil_phosphorus
   - soil_potassium
   - temperature
   - humidity
   - ph
   - rainfall
   - yield (target variable)

2. Go to the "Train Model" tab in the interface.

3. Upload your CSV file and click "Train Model".

4. The application will train a new model based on your data and save it for future predictions.

## Model Details

The application uses a Random Forest Regressor model, which is well-suited for this type of prediction task because:

- It can capture non-linear relationships between features
- It's robust to outliers
- It provides feature importance information
- It handles a mix of numerical features well

The model is trained on historical data correlating soil characteristics and weather conditions with crop yields.

## Sample Data

The application comes with sample values to demonstrate its functionality. For real-world use, replace these with actual measurements from your agricultural setting.