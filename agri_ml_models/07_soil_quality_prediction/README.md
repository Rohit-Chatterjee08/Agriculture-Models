# Soil Quality and Sensitivity Prediction

This application uses machine learning to assess soil fertility and predict crop suitability based on soil chemical composition and physical properties.

## Features

- Classifies overall soil quality (Poor, Fair, Good, Excellent)
- Determines soil texture classification
- Analyzes nutrient status compared to optimal ranges
- Ranks crop suitability for 20 different crops
- Provides soil improvement recommendations
- Uses Random Forest models for both classification and regression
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

### Soil Analysis

1. Enter your soil test results:
   - **Macronutrients:** Nitrogen, Phosphorus, Potassium (kg/ha)
   - **Secondary nutrients:** Calcium, Magnesium, Sulfur (ppm)
   - **Micronutrients:** Zinc, Iron, Copper, Manganese, Boron (ppm)
   - **Soil properties:** pH, Electrical Conductivity, Organic Carbon, CEC
   - **Soil texture:** Clay, Silt, Sand percentages (must sum to 100%)

2. Click the "Analyze Soil" button to get a comprehensive assessment.

3. The system will provide:
   - Overall soil quality classification with confidence scores
   - Soil texture classification with visual representation
   - Nutrient status analysis compared to optimal ranges
   - Crop suitability rankings for 20 different crops
   - Specific soil improvement recommendations

### Training Your Own Model

1. Prepare a CSV dataset with the following columns:
   - nitrogen, phosphorus, potassium, ph, ec, organic_carbon
   - calcium, magnesium, sulfur, zinc, iron, copper, manganese, boron
   - cec, clay_content, silt_content, sand_content
   - soil_quality (target variable for quality classification)
   - One column per crop type with sensitivity scores (0-10)

2. Go to the "Train Model" tab in the interface.

3. Upload your CSV file and click "Train Model".

4. The application will train new models based on your data and save them for future analysis.

## Model Details

The application uses two Random Forest models:

1. **Soil Quality Classifier:**
   - Classifies soil into quality categories (Poor, Fair, Good, Excellent)
   - Provides probability estimates for each class
   - Considers all soil parameters holistically

2. **Crop Sensitivity Regressor:**
   - Predicts suitability scores (0-10) for 20 different crops
   - Considers how each soil parameter affects specific crops
   - Enables personalized crop recommendations

These models are well-suited for soil analysis because:
- They can capture complex non-linear relationships between soil parameters
- They handle a mix of continuous and categorical features
- They're robust to outliers and missing data
- They provide feature importance information to understand key soil factors

## Supported Crops

The system provides suitability scores for 20 crops across different categories:

- **Cereals:** Wheat, Rice, Maize, Barley, Sorghum
- **Legumes:** Soybean, Peanut, Chickpea, Lentil
- **Cash crops:** Cotton, Sugarcane, Tobacco
- **Vegetables:** Potato, Tomato, Onion, Carrot
- **Fruits:** Apple, Grape, Citrus, Mango

## Nutrient Analysis

The application compares your soil's nutrient levels to optimal ranges for:

- **Macronutrients:** N, P, K
- **Secondary nutrients:** Ca, Mg, S
- **Micronutrients:** Zn, Fe, Cu, Mn, B
- **Soil properties:** pH, Organic Carbon

Each nutrient is classified as Low, Optimal, or High with visual indicators.

## Soil Texture Classification

The system determines soil texture class based on the percentages of:
- Clay (particles < 0.002 mm)
- Silt (particles 0.002-0.05 mm)
- Sand (particles 0.05-2.0 mm)

The texture classification includes categories such as Sandy, Clay, Silty, Loam, and various combinations.

## Improvement Recommendations

Based on the analysis, the application provides specific recommendations for:
- pH correction (liming or acidification)
- Organic matter improvement
- Macro and micronutrient supplementation
- Soil structure enhancement
- Drainage or water retention improvement

## Sample Data

The application comes with sample values to demonstrate its functionality. For real-world use, replace these with actual soil test results from your agricultural setting.

## Best Practices for Soil Sampling

For accurate results, soil samples should be:
- Collected from multiple locations in the field (15-20 subsamples)
- Taken at the appropriate depth (usually 0-15 cm for most crops)
- Properly mixed to create a representative composite sample
- Analyzed by a certified soil testing laboratory