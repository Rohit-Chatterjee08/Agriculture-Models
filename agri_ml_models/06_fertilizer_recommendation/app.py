import gradio as gr
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Path to save/load the model
MODEL_PATH = "fertilizer_model.pkl"
SCALER_PATH = "scaler.pkl"

# Sample data for demonstration
sample_data = {
    'nitrogen': 40,
    'phosphorus': 35,
    'potassium': 30,
    'temperature': 25,
    'humidity': 65,
    'moisture': 38,
    'soil_type': 'Loamy',
    'crop_type': 'Wheat',
    'growth_stage': 'Vegetative'
}

# Soil types, crop types, and growth stages for the interface
SOIL_TYPES = ['Sandy', 'Loamy', 'Clay', 'Silt', 'Peat', 'Chalky']
CROP_TYPES = ['Wheat', 'Maize', 'Cotton', 'Rice', 'Sugarcane', 'Tobacco', 'Potato', 'Tomato', 'Soybean']
GROWTH_STAGES = ['Germination', 'Vegetative', 'Flowering', 'Fruiting', 'Maturity']

# Fertilizer types for the model
FERTILIZERS = [
    'Urea',
    'DAP (Diammonium Phosphate)',
    'NPK 10-26-26',
    'NPK 14-35-14',
    'NPK 17-17-17',
    'NPK 20-20-20',
    'NPK 28-28-0',
    'MOP (Muriate of Potash)',
    'SSP (Single Super Phosphate)',
    'Calcium Nitrate',
    'Ammonium Sulfate',
    'Zinc Sulfate'
]

# Fertilizer composition (N-P-K percentages)
FERTILIZER_COMPOSITION = {
    'Urea': [46, 0, 0],
    'DAP (Diammonium Phosphate)': [18, 46, 0],
    'NPK 10-26-26': [10, 26, 26],
    'NPK 14-35-14': [14, 35, 14],
    'NPK 17-17-17': [17, 17, 17],
    'NPK 20-20-20': [20, 20, 20],
    'NPK 28-28-0': [28, 28, 0],
    'MOP (Muriate of Potash)': [0, 0, 60],
    'SSP (Single Super Phosphate)': [0, 16, 0],
    'Calcium Nitrate': [15, 0, 0],
    'Ammonium Sulfate': [21, 0, 0],
    'Zinc Sulfate': [0, 0, 0]  # Micronutrient, not N-P-K
}

# Function to train the model
def train_model(data_path):
    try:
        # Load data
        df = pd.read_csv(data_path)
        
        # Assuming the dataset has these columns
        # Adjust according to your actual dataset
        X = df[['nitrogen', 'phosphorus', 'potassium', 'temperature', 'humidity', 
                'moisture', 'soil_type_encoded', 'crop_type_encoded', 'growth_stage_encoded']]
        y = df['fertilizer_type']
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_scaled, y)
        
        # Save model and scaler
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(model, f)
        with open(SCALER_PATH, 'wb') as f:
            pickle.dump(scaler, f)
        
        return "Model trained and saved successfully!"
    except Exception as e:
        return f"Error training model: {str(e)}"

# Function to encode categorical variables
def encode_categorical(soil_type, crop_type, growth_stage):
    # Simple encoding for demonstration
    soil_encoding = {soil: i for i, soil in enumerate(SOIL_TYPES)}
    crop_encoding = {crop: i for i, crop in enumerate(CROP_TYPES)}
    stage_encoding = {stage: i for i, stage in enumerate(GROWTH_STAGES)}
    
    return (soil_encoding.get(soil_type, 0), 
            crop_encoding.get(crop_type, 0), 
            stage_encoding.get(growth_stage, 0))

# Function to calculate nutrient deficiencies
def calculate_deficiencies(nitrogen, phosphorus, potassium, crop_type):
    # Optimal nutrient levels by crop type (simplified for demonstration)
    optimal_levels = {
        'Wheat': [100, 50, 50],
        'Maize': [120, 60, 60],
        'Cotton': [80, 40, 80],
        'Rice': [100, 50, 50],
        'Sugarcane': [150, 60, 85],
        'Tobacco': [60, 90, 120],
        'Potato': [100, 100, 80],
        'Tomato': [80, 90, 100],
        'Soybean': [50, 80, 70]
    }
    
    # Get optimal levels for the selected crop, or use default values
    optimal = optimal_levels.get(crop_type, [100, 60, 60])
    
    # Calculate deficiencies
    n_deficiency = max(0, optimal[0] - nitrogen)
    p_deficiency = max(0, optimal[1] - phosphorus)
    k_deficiency = max(0, optimal[2] - potassium)
    
    return n_deficiency, p_deficiency, k_deficiency, optimal

# Function to make predictions
def predict_fertilizer(nitrogen, phosphorus, potassium, temperature, humidity, 
                      moisture, soil_type, crop_type, growth_stage):
    try:
        # Check if model exists, if not, create a simple one
        if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
            # Create a simple model for demonstration
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            scaler = StandardScaler()
            
            # Sample training data (simplified for demonstration)
            # Features: nitrogen, phosphorus, potassium, temperature, humidity, 
            #           moisture, soil_type_encoded, crop_type_encoded, growth_stage_encoded
            X_train = np.array([
                [40, 35, 30, 25, 65, 38, 1, 0, 1],  # Wheat, Loamy, Vegetative
                [30, 40, 35, 28, 60, 42, 0, 1, 2],  # Maize, Sandy, Flowering
                [50, 30, 45, 22, 70, 35, 2, 2, 1],  # Cotton, Clay, Vegetative
                [35, 45, 40, 30, 75, 45, 1, 3, 3],  # Rice, Loamy, Fruiting
                [45, 50, 35, 26, 68, 40, 3, 4, 0],  # Sugarcane, Silt, Germination
            ])
            # Target: fertilizer_type
            y_train = np.array([
                'NPK 14-35-14',
                'Urea',
                'DAP (Diammonium Phosphate)',
                'NPK 17-17-17',
                'MOP (Muriate of Potash)'
            ])
            
            # Fit the model
            model.fit(X_train, y_train)
            
            # Save model and scaler
            with open(MODEL_PATH, 'wb') as f:
                pickle.dump(model, f)
            with open(SCALER_PATH, 'wb') as f:
                pickle.dump(scaler, f)
                
            # Initialize scaler with the training data
            scaler.fit(X_train)
        else:
            # Load model and scaler
            with open(MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
            with open(SCALER_PATH, 'rb') as f:
                scaler = pickle.load(f)
        
        # Encode categorical variables
        soil_encoded, crop_encoded, stage_encoded = encode_categorical(soil_type, crop_type, growth_stage)
        
        # Prepare input data
        input_data = np.array([[
            nitrogen, phosphorus, potassium, temperature, humidity, 
            moisture, soil_encoded, crop_encoded, stage_encoded
        ]])
        
        # Scale input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        
        # Get probabilities for all classes
        probabilities = model.predict_proba(input_scaled)[0]
        
        # Get top 3 fertilizer recommendations with probabilities
        if hasattr(model, 'classes_'):
            classes = model.classes_
        else:
            classes = np.array(FERTILIZERS[:len(probabilities)])
            
        top_indices = np.argsort(probabilities)[::-1][:3]
        top_fertilizers = [classes[i] for i in top_indices]
        top_probs = [probabilities[i] for i in top_indices]
        
        # Calculate nutrient deficiencies
        n_deficiency, p_deficiency, k_deficiency, optimal = calculate_deficiencies(
            nitrogen, phosphorus, potassium, crop_type)
        
        # Calculate application rates for top fertilizer
        top_fertilizer = top_fertilizers[0]
        npk_composition = FERTILIZER_COMPOSITION.get(top_fertilizer, [0, 0, 0])
        
        # Calculate how much fertilizer needed to address deficiencies
        fertilizer_amount = 0
        limiting_nutrient = ""
        
        if npk_composition[0] > 0 and n_deficiency > 0:
            n_amount = (n_deficiency * 100) / npk_composition[0]
            if fertilizer_amount == 0 or n_amount > fertilizer_amount:
                fertilizer_amount = n_amount
                limiting_nutrient = "nitrogen"
                
        if npk_composition[1] > 0 and p_deficiency > 0:
            p_amount = (p_deficiency * 100) / npk_composition[1]
            if fertilizer_amount == 0 or p_amount > fertilizer_amount:
                fertilizer_amount = p_amount
                limiting_nutrient = "phosphorus"
                
        if npk_composition[2] > 0 and k_deficiency > 0:
            k_amount = (k_deficiency * 100) / npk_composition[2]
            if fertilizer_amount == 0 or k_amount > fertilizer_amount:
                fertilizer_amount = k_amount
                limiting_nutrient = "potassium"
        
        # Round to nearest 5 kg/ha
        fertilizer_amount = round(fertilizer_amount / 5) * 5
        
        # If no deficiency or fertilizer doesn't address deficiencies
        if fertilizer_amount == 0:
            fertilizer_amount = 25  # Minimum application rate
            
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Nutrient levels
        nutrients = ['Nitrogen', 'Phosphorus', 'Potassium']
        current_levels = [nitrogen, phosphorus, potassium]
        optimal_levels = optimal
        
        x = np.arange(len(nutrients))
        width = 0.35
        
        ax1.bar(x - width/2, current_levels, width, label='Current', color='skyblue')
        ax1.bar(x + width/2, optimal_levels, width, label='Optimal', color='lightgreen')
        
        ax1.set_ylabel('Nutrient Level (kg/ha)')
        ax1.set_title('Soil Nutrient Levels')
        ax1.set_xticks(x)
        ax1.set_xticklabels(nutrients)
        ax1.legend()
        
        # Add deficiency annotations
        for i, (current, optimal) in enumerate(zip(current_levels, optimal_levels)):
            if optimal > current:
                ax1.annotate(f'-{optimal-current}', 
                            xy=(i - width/2, current), 
                            xytext=(i - width/2, current + 5),
                            ha='center')
        
        # Plot 2: Top fertilizer recommendations
        ax2.barh(range(len(top_fertilizers)), [p * 100 for p in top_probs], color='green')
        ax2.set_yticks(range(len(top_fertilizers)))
        ax2.set_yticklabels(top_fertilizers)
        ax2.set_xlabel('Confidence (%)')
        ax2.set_title('Fertilizer Recommendations')
        
        # Add percentage annotations
        for i, v in enumerate([p * 100 for p in top_probs]):
            ax2.text(v + 1, i, f"{v:.1f}%", va='center')
        
        plt.tight_layout()
        
        # Create result text
        result = f"## Fertilizer Recommendation\n\n"
        result += f"**Primary recommendation:** {top_fertilizer}\n\n"
        result += f"**Application rate:** {fertilizer_amount} kg/ha\n\n"
        
        # Add composition information
        npk = FERTILIZER_COMPOSITION.get(top_fertilizer, [0, 0, 0])
        result += f"**Composition:** {npk[0]}% N, {npk[1]}% P, {npk[2]}% K\n\n"
        
        # Add application timing based on growth stage
        timing_advice = {
            'Germination': 'Apply as starter fertilizer in bands 5cm to the side and 5cm below the seed.',
            'Vegetative': 'Apply as side-dressing when plants are 15-30cm tall.',
            'Flowering': 'Apply just before flowering stage for maximum yield impact.',
            'Fruiting': 'Apply light doses to support fruit development without excessive vegetative growth.',
            'Maturity': 'Minimal fertilization recommended at this stage.'
        }
        
        result += f"**Application timing:** {timing_advice.get(growth_stage, '')}\n\n"
        
        # Add alternative recommendations
        result += "**Alternative fertilizers:**\n"
        for i, (fert, prob) in enumerate(zip(top_fertilizers[1:], top_probs[1:]), 1):
            result += f"{i}. {fert} ({prob*100:.1f}%)\n"
        
        # Add nutrient deficiency information
        result += f"\n## Soil Analysis\n\n"
        result += f"**Crop nutrient requirements ({crop_type}, {growth_stage} stage):**\n"
        result += f"- Nitrogen: {optimal[0]} kg/ha (current: {nitrogen} kg/ha, {'sufficient' if nitrogen >= optimal[0] else f'deficient by {optimal[0]-nitrogen} kg/ha'})\n"
        result += f"- Phosphorus: {optimal[1]} kg/ha (current: {phosphorus} kg/ha, {'sufficient' if phosphorus >= optimal[1] else f'deficient by {optimal[1]-phosphorus} kg/ha'})\n"
        result += f"- Potassium: {optimal[2]} kg/ha (current: {potassium} kg/ha, {'sufficient' if potassium >= optimal[2] else f'deficient by {optimal[2]-potassium} kg/ha'})\n"
        
        if limiting_nutrient:
            result += f"\n**Primary limiting nutrient:** {limiting_nutrient.capitalize()}\n"
        
        return result, fig
    except Exception as e:
        return f"Error making prediction: {str(e)}", None

# Create Gradio interface
with gr.Blocks(title="Fertilizer Recommendation System") as demo:
    gr.Markdown("# Fertilizer Recommendation System")
    gr.Markdown("Recommend fertilizer type and quantity based on soil nutrient levels, crop type, and growth stage.")
    
    with gr.Tab("Recommend Fertilizer"):
        with gr.Row():
            with gr.Column():
                nitrogen = gr.Slider(minimum=0, maximum=200, value=sample_data['nitrogen'], 
                                    label="Nitrogen (kg/ha)")
                phosphorus = gr.Slider(minimum=0, maximum=200, value=sample_data['phosphorus'], 
                                      label="Phosphorus (kg/ha)")
                potassium = gr.Slider(minimum=0, maximum=200, value=sample_data['potassium'], 
                                     label="Potassium (kg/ha)")
                temperature = gr.Slider(minimum=0, maximum=50, value=sample_data['temperature'], 
                                       label="Temperature (°C)")
                humidity = gr.Slider(minimum=0, maximum=100, value=sample_data['humidity'], 
                                    label="Humidity (%)")
            
            with gr.Column():
                moisture = gr.Slider(minimum=0, maximum=100, value=sample_data['moisture'], 
                                    label="Soil Moisture (%)")
                soil_type = gr.Dropdown(choices=SOIL_TYPES, value=sample_data['soil_type'], 
                                       label="Soil Type")
                crop_type = gr.Dropdown(choices=CROP_TYPES, value=sample_data['crop_type'], 
                                       label="Crop Type")
                growth_stage = gr.Dropdown(choices=GROWTH_STAGES, value=sample_data['growth_stage'], 
                                          label="Growth Stage")
        
        predict_btn = gr.Button("Recommend Fertilizer")
        
        with gr.Row():
            result_md = gr.Markdown(label="Recommendation")
            result_plot = gr.Plot(label="Visualization")
        
        predict_btn.click(
            fn=predict_fertilizer,
            inputs=[nitrogen, phosphorus, potassium, temperature, humidity, 
                   moisture, soil_type, crop_type, growth_stage],
            outputs=[result_md, result_plot]
        )
    
    with gr.Tab("Train Model"):
        gr.Markdown("Upload your own dataset to train the model.")
        gr.Markdown("""
        The dataset should have columns:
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
        """)
        
        data_file = gr.File(label="Upload CSV Dataset")
        train_btn = gr.Button("Train Model")
        train_result = gr.Textbox(label="Training Result")
        
        train_btn.click(
            fn=train_model,
            inputs=data_file,
            outputs=train_result
        )
    
    gr.Markdown("## How to Use")
    gr.Markdown("""
    1. Enter your soil nutrient levels:
       - Nitrogen, Phosphorus, and Potassium content (kg/ha)
       - Environmental conditions (temperature, humidity, soil moisture)
       - Soil type, crop type, and current growth stage
       
    2. Click 'Recommend Fertilizer' to get personalized recommendations
    
    3. The system will provide:
       - Recommended fertilizer type with NPK composition
       - Optimal application rate in kg/ha
       - Application timing advice based on crop growth stage
       - Alternative fertilizer options
       - Analysis of nutrient deficiencies
    """)

if __name__ == "__main__":
    demo.launch()