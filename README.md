# Agricultural Machine Learning & Deep Learning Models

This repository contains 15 machine learning and deep learning models for various agricultural applications, each with its own interactive Gradio UI.

## Project Structure

All models are organized in the `agri_ml_models` directory, with each model having its own subdirectory following a consistent structure:

```
agri_ml_models/
├── 01_crop_yield_prediction/
│   ├── app.py
│   ├── requirements.txt
│   └── README.md
├── 02_crop_recommendation/
│   ├── app.py
│   ├── requirements.txt
│   └── README.md
└── ...
```

## Models Overview

### 1. Crop Yield Prediction
Predicts crop yield based on soil characteristics, weather data, and previous yield records using Random Forest Regression.

### 2. Crop Recommendation System
Recommends the most suitable crop for a given soil type, rainfall, and temperature using classification models.

### 3. Disease and Pest Detection
Classifies plant images to identify diseases or pest infestations using Convolutional Neural Networks.

### 4. Weed Detection
Detects and classifies weeds in crop field images to assist automated weeding robots using object detection.

### 5. Precision Irrigation Management
Predicts optimal irrigation schedules using soil moisture data, weather forecasts, and crop type.

### 6. Fertilizer Recommendation
Recommends fertilizer type and quantity based on soil nutrient levels, crop type, and growth stage.

### 7. Soil Quality and Sensitivity Prediction
Assesses soil fertility and predicts sensitivity to different crops using chemical composition and environmental data.

### 8. Livestock Health Monitoring
Monitors livestock health and detects abnormal behavior using time-series data from animal monitoring sensors.

### 9. Yield Mapping and Forecasting
Forecasts crop yields for upcoming seasons using historical yield maps and sensor data.

### 10. Supply Chain Optimization
Optimizes supply chain routes and schedules for agricultural produce based on predicted demand and logistics data.

### 11. Water Leak Detection (Irrigation)
Detects leaks in irrigation systems using real-time water flow sensor data and anomaly detection.

### 12. Quality Grading by Vision
Grades agricultural produce by quality using computer vision and image classification.

### 13. Crop Harvesting Optimization
Determines optimal harvesting times based on weather predictions, crop maturity indices, and market demand.

### 14. Weather Prediction for Agriculture
Forecasts local weather variables tailored for agricultural planning using time series forecasting.

### 15. Insect Detection and Management
Detects and classifies insect species affecting crops using computer vision and provides management recommendations.

## Installation

To install and run all models, you'll need Python 3.8+ and the following core dependencies:

```bash
pip install gradio tensorflow scikit-learn pandas numpy matplotlib pillow opencv-python
```

For specific model dependencies, refer to the `requirements.txt` file in each model's directory.

## Usage

To use a specific model:

1. Navigate to the model's directory:
   ```
   cd agri_ml_models/XX_model_name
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

## Key Features

- **Interactive UIs**: All models feature Gradio interfaces for easy interaction without coding
- **Visualization**: Rich visualizations to help interpret model outputs
- **Custom Training**: Most models support training on custom datasets
- **Practical Recommendations**: Actionable insights beyond just predictions
- **Consistent Structure**: Uniform organization across all models for easy navigation

## Technologies Used

- **Machine Learning**: scikit-learn, Random Forest, KNN, Decision Trees
- **Deep Learning**: TensorFlow, CNNs, LSTMs
- **Computer Vision**: OpenCV, object detection, image classification
- **Time Series Analysis**: LSTM networks, forecasting models
- **UI**: Gradio for interactive interfaces
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn

## Future Improvements

Potential enhancements for the models include:

- Integration with real-time sensor data
- Mobile applications for field use
- Cloud deployment for remote access
- Ensemble methods combining multiple models
- Expanded datasets for improved accuracy

## License

This project is licensed under the MIT License - see the LICENSE file for details.