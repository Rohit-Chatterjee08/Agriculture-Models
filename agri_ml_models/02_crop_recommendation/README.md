# Crop Recommendation System

This application uses machine learning to recommend the most suitable crop based on soil characteristics and weather data.

## Features

- Recommends the best crop for given conditions
- Provides alternative crop suggestions with confidence scores
- Uses Random Forest Classification model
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

### Getting Crop Recommendations

1. Adjust the sliders to input your soil and weather parameters:
   - Nitrogen (kg/ha)
   - Phosphorus (kg/ha)
   - Potassium (kg/ha)
   - Temperature (°C)
   - Humidity (%)
   - pH
   - Rainfall (mm)

2. Click the "Recommend Crop" button to get the top crop recommendation and alternatives.

### Training Your Own Model

1. Prepare a CSV dataset with the following columns:
   - nitrogen
   - phosphorus
   - potassium
   - temperature
   - humidity
   - ph
   - rainfall
   - crop (target variable)

2. Go to the "Train Model" tab in the interface.

3. Upload your CSV file and click "Train Model".

4. The application will train a new model based on your data and save it for future recommendations.

## Model Details

The application uses a Random Forest Classifier model, which is well-suited for this type of recommendation task because:

- It can handle multiple classes (different crop types)
- It provides probability estimates for each class
- It's robust to outliers and noisy data
- It can capture complex relationships between soil/weather features and suitable crops

The model is trained on historical data correlating soil characteristics and weather conditions with successful crop cultivation.

## Supported Crops

The model can recommend various crops including:
- Rice
- Maize
- Chickpea
- Kidney beans
- Pigeon peas
- Moth beans
- Mung bean
- Black gram
- Lentil
- Pomegranate
- Banana
- Mango
- Grapes
- Watermelon
- Muskmelon
- Apple
- Orange
- Papaya
- Coconut
- Cotton
- Jute
- Coffee

Note: The actual recommendations depend on the training data used. The default model includes a simplified dataset for demonstration purposes.

## Sample Data

The application comes with sample values to demonstrate its functionality. For real-world use, replace these with actual measurements from your agricultural setting.