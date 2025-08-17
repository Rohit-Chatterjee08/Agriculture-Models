# Fertilizer Recommendation System

This application uses machine learning to recommend the optimal fertilizer type and application rate based on soil nutrient levels, crop type, and growth stage.

## Features

- Recommends the most suitable fertilizer type for specific conditions
- Calculates optimal application rates in kg/ha
- Analyzes nutrient deficiencies in the soil
- Provides application timing advice based on crop growth stage
- Uses Random Forest Classification model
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

### Getting Fertilizer Recommendations

1. Enter your soil and crop information:
   - Nitrogen, Phosphorus, and Potassium content (kg/ha)
   - Environmental conditions (temperature, humidity, soil moisture)
   - Soil type (select from dropdown)
   - Crop type (select from dropdown)
   - Current growth stage (select from dropdown)

2. Click the "Recommend Fertilizer" button to get personalized recommendations.

3. The system will provide:
   - Recommended fertilizer type with NPK composition
   - Optimal application rate in kg/ha
   - Application timing advice based on crop growth stage
   - Alternative fertilizer options
   - Analysis of nutrient deficiencies

### Training Your Own Model

1. Prepare a CSV dataset with the following columns:
   - nitrogen
   - phosphorus
   - potassium
   - temperature
   - humidity
   - moisture
   - soil_type_encoded (numeric encoding of soil type)
   - crop_type_encoded (numeric encoding of crop type)
   - growth_stage_encoded (numeric encoding of growth stage)
   - fertilizer_type (target variable)

2. Go to the "Train Model" tab in the interface.

3. Upload your CSV file and click "Train Model".

4. The application will train a new model based on your data and save it for future recommendations.

## Model Details

The application uses a Random Forest Classifier model, which is well-suited for this type of recommendation task because:

- It can handle multiple classes (different fertilizer types)
- It provides probability estimates for each class
- It's robust to outliers and noisy data
- It can capture complex relationships between soil/crop features and suitable fertilizers

## Supported Fertilizers

The system can recommend various fertilizers including:

- Urea (46-0-0)
- DAP (Diammonium Phosphate) (18-46-0)
- NPK 10-26-26
- NPK 14-35-14
- NPK 17-17-17
- NPK 20-20-20
- NPK 28-28-0
- MOP (Muriate of Potash) (0-0-60)
- SSP (Single Super Phosphate) (0-16-0)
- Calcium Nitrate (15-0-0)
- Ammonium Sulfate (21-0-0)
- Zinc Sulfate (micronutrient)

## Supported Crops and Soils

### Crops
- Wheat
- Maize
- Cotton
- Rice
- Sugarcane
- Tobacco
- Potato
- Tomato
- Soybean

### Soil Types
- Sandy
- Loamy
- Clay
- Silt
- Peat
- Chalky

## Growth Stage-Specific Recommendations

The system provides tailored application advice based on crop growth stage:

- **Germination**: Starter fertilizers applied in bands near the seed
- **Vegetative**: Side-dressing when plants are actively growing
- **Flowering**: Strategic application to support reproductive development
- **Fruiting**: Light doses to support fruit development
- **Maturity**: Minimal fertilization at this stage

## Nutrient Analysis

The application analyzes the current nutrient levels in your soil compared to the optimal requirements for your specific crop and growth stage, identifying:

- Deficiencies in Nitrogen, Phosphorus, and Potassium
- The primary limiting nutrient
- Whether current levels are sufficient

## Sample Data

The application comes with sample values to demonstrate its functionality. For real-world use, replace these with actual soil test results and measurements from your agricultural setting.