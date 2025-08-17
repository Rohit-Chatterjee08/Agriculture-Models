# Agricultural Machine Learning & Deep Learning Models

This repository contains 15 machine learning and deep learning models for various agricultural applications, each with its own interactive Gradio UI.

## Overview

These models address a wide range of agricultural challenges, from crop yield prediction and disease detection to supply chain optimization and weather forecasting. Each model is contained in its own directory with a consistent structure including:

- `app.py`: The main application with Gradio UI
- `requirements.txt`: Dependencies for the specific model
- `README.md`: Documentation for the model

## Models Included

### 1. [Crop Yield Prediction](./01_crop_yield_prediction/)
Predicts crop yield based on soil characteristics, weather data, and previous yield records using Random Forest Regression.

### 2. [Crop Recommendation System](./02_crop_recommendation/)
Recommends the most suitable crop for a given soil type, rainfall, and temperature using classification models.

### 3. [Disease and Pest Detection](./03_disease_pest_detection/)
Classifies plant images to identify diseases or pest infestations using Convolutional Neural Networks.

### 4. [Weed Detection](./04_weed_detection/)
Detects and classifies weeds in crop field images to assist automated weeding robots using object detection.

### 5. [Precision Irrigation Management](./05_precision_irrigation/)
Predicts optimal irrigation schedules using soil moisture data, weather forecasts, and crop type.

### 6. [Fertilizer Recommendation](./06_fertilizer_recommendation/)
Recommends fertilizer type and quantity based on soil nutrient levels, crop type, and growth stage.

### 7. [Soil Quality and Sensitivity Prediction](./07_soil_quality_prediction/)
Assesses soil fertility and predicts sensitivity to different crops using chemical composition and environmental data.

### 8. [Livestock Health Monitoring](./08_livestock_health/)
Monitors livestock health and detects abnormal behavior using time-series data from animal monitoring sensors.

### 9. [Yield Mapping and Forecasting](./09_yield_mapping/)
Forecasts crop yields for upcoming seasons using historical yield maps and sensor data.

### 10. [Supply Chain Optimization](./10_supply_chain/)
Optimizes supply chain routes and schedules for agricultural produce based on predicted demand and logistics data.

### 11. [Water Leak Detection (Irrigation)](./11_water_leak_detection/)
Detects leaks in irrigation systems using real-time water flow sensor data and anomaly detection.

### 12. [Quality Grading by Vision](./12_quality_grading/)
Grades agricultural produce by quality using computer vision and image classification.

### 13. [Crop Harvesting Optimization](./13_crop_harvesting/)
Determines optimal harvesting times based on weather predictions, crop maturity indices, and market demand.

### 14. [Weather Prediction for Agriculture](./14_weather_prediction/)
Forecasts local weather variables tailored for agricultural planning using time series forecasting.

### 15. [Insect Detection and Management](./15_insect_detection/)
Detects and classifies insect species affecting crops using computer vision and provides management recommendations.

## Installation and Usage

Each model has its own requirements and can be run independently. To use a specific model:

1. Navigate to the model's directory:
   ```
   cd XX_model_name
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Run the application:
   ```
   python app.py
   ```

4. Open the provided URL in your web browser to access the Gradio interface.

## Model Architecture

The models use a variety of machine learning and deep learning techniques:

- **Regression Models**: Random Forest, Neural Networks
- **Classification Models**: Random Forest, KNN, Decision Trees
- **Deep Learning**: CNNs for image classification, LSTMs for time series
- **Computer Vision**: Object detection, image classification
- **Time Series Analysis**: LSTM networks, forecasting models
- **Anomaly Detection**: Isolation Forest, statistical methods
- **Optimization**: Linear programming, scheduling algorithms

## Data Requirements

Each model specifies its data requirements in its respective README.md file. Most models include:

- Sample data for demonstration purposes
- The ability to train on custom datasets
- Documentation on required data formats

## Contributing

Contributions to improve these models are welcome. Please feel free to submit pull requests or open issues to suggest improvements or report bugs.

## License

This project is licensed under the MIT License - see the LICENSE file for details.