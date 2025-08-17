import gradio as gr
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import seaborn as sns

# Path to save/load the models
QUALITY_MODEL_PATH = "soil_quality_model.pkl"
SENSITIVITY_MODEL_PATH = "soil_sensitivity_model.pkl"
SCALER_PATH = "scaler.pkl"

# Sample data for demonstration
sample_data = {
    'nitrogen': 85,
    'phosphorus': 40,
    'potassium': 45,
    'ph': 6.5,
    'ec': 0.5,
    'organic_carbon': 0.8,
    'calcium': 150,
    'magnesium': 40,
    'sulfur': 15,
    'zinc': 0.6,
    'iron': 4.5,
    'copper': 0.3,
    'manganese': 2.0,
    'boron': 0.5,
    'cec': 12,
    'clay_content': 25,
    'silt_content': 35,
    'sand_content': 40
}

# Crop types for the interface
CROP_TYPES = [
    'Wheat', 'Rice', 'Maize', 'Barley', 'Sorghum',  # Cereals
    'Soybean', 'Peanut', 'Chickpea', 'Lentil',      # Legumes
    'Cotton', 'Sugarcane', 'Tobacco',               # Cash crops
    'Potato', 'Tomato', 'Onion', 'Carrot',          # Vegetables
    'Apple', 'Grape', 'Citrus', 'Mango'             # Fruits
]

# Soil quality classes
QUALITY_CLASSES = ['Poor', 'Fair', 'Good', 'Excellent']

# Function to train the models
def train_models(data_path):
    try:
        # Load data
        df = pd.read_csv(data_path)
        
        # Assuming the dataset has these columns
        # Adjust according to your actual dataset
        X = df[['nitrogen', 'phosphorus', 'potassium', 'ph', 'ec', 'organic_carbon',
                'calcium', 'magnesium', 'sulfur', 'zinc', 'iron', 'copper', 
                'manganese', 'boron', 'cec', 'clay_content', 'silt_content', 'sand_content']]
        
        y_quality = df['soil_quality']
        y_sensitivity = df[CROP_TYPES]  # Assuming one column per crop with sensitivity scores
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train quality model
        quality_model = RandomForestClassifier(n_estimators=100, random_state=42)
        quality_model.fit(X_scaled, y_quality)
        
        # Train sensitivity model
        sensitivity_model = RandomForestRegressor(n_estimators=100, random_state=42)
        sensitivity_model.fit(X_scaled, y_sensitivity)
        
        # Save models and scaler
        with open(QUALITY_MODEL_PATH, 'wb') as f:
            pickle.dump(quality_model, f)
        with open(SENSITIVITY_MODEL_PATH, 'wb') as f:
            pickle.dump(sensitivity_model, f)
        with open(SCALER_PATH, 'wb') as f:
            pickle.dump(scaler, f)
        
        return "Models trained and saved successfully!"
    except Exception as e:
        return f"Error training models: {str(e)}"

# Function to make predictions
def predict_soil_quality(nitrogen, phosphorus, potassium, ph, ec, organic_carbon,
                        calcium, magnesium, sulfur, zinc, iron, copper, 
                        manganese, boron, cec, clay_content, silt_content, sand_content):
    try:
        # Check if models exist, if not, create simple ones
        if (not os.path.exists(QUALITY_MODEL_PATH) or 
            not os.path.exists(SENSITIVITY_MODEL_PATH) or 
            not os.path.exists(SCALER_PATH)):
            
            # Create simple models for demonstration
            quality_model = RandomForestClassifier(n_estimators=100, random_state=42)
            sensitivity_model = RandomForestRegressor(n_estimators=100, random_state=42)
            scaler = StandardScaler()
            
            # Sample training data (simplified for demonstration)
            X_train = np.array([
                # N,   P,   K,  pH,  EC, OC,  Ca,  Mg,   S,  Zn,  Fe,  Cu,  Mn,   B, CEC, Clay, Silt, Sand
                [85,  40,  45, 6.5, 0.5, 0.8, 150,  40,  15, 0.6, 4.5, 0.3, 2.0, 0.5,  12,   25,   35,   40],  # Good
                [45,  20,  25, 5.2, 0.3, 0.4,  80,  20,   8, 0.3, 2.5, 0.1, 1.0, 0.2,   8,   15,   25,   60],  # Poor
                [120, 60,  70, 7.0, 0.7, 1.2, 200,  60,  25, 1.0, 6.0, 0.5, 3.0, 0.8,  18,   35,   40,   25],  # Excellent
                [65,  35,  40, 6.0, 0.4, 0.6, 120,  35,  12, 0.5, 3.5, 0.2, 1.5, 0.4,  10,   20,   30,   50],  # Fair
                [95,  50,  55, 6.8, 0.6, 1.0, 180,  50,  20, 0.8, 5.0, 0.4, 2.5, 0.6,  15,   30,   35,   35],  # Good
            ])
            
            # Quality labels
            y_quality_train = np.array(['Good', 'Poor', 'Excellent', 'Fair', 'Good'])
            
            # Sensitivity scores (0-10 scale, higher is better suitability)
            # One column per crop type
            y_sensitivity_train = np.array([
                [8, 7, 9, 8, 7, 6, 5, 6, 5, 4, 3, 2, 7, 8, 6, 7, 5, 4, 3, 2],  # Good soil
                [4, 3, 5, 4, 3, 2, 1, 2, 1, 2, 1, 1, 3, 4, 2, 3, 1, 2, 1, 1],  # Poor soil
                [9, 8, 10, 9, 8, 7, 6, 7, 6, 5, 4, 3, 8, 9, 7, 8, 6, 5, 4, 3], # Excellent soil
                [6, 5, 7, 6, 5, 4, 3, 4, 3, 3, 2, 2, 5, 6, 4, 5, 3, 3, 2, 2],  # Fair soil
                [8, 7, 9, 8, 7, 6, 5, 6, 5, 4, 3, 2, 7, 8, 6, 7, 5, 4, 3, 2],  # Good soil
            ])
            
            # Scale features
            X_scaled = scaler.fit_transform(X_train)
            
            # Train models
            quality_model.fit(X_scaled, y_quality_train)
            sensitivity_model.fit(X_scaled, y_sensitivity_train)
            
            # Save models and scaler
            with open(QUALITY_MODEL_PATH, 'wb') as f:
                pickle.dump(quality_model, f)
            with open(SENSITIVITY_MODEL_PATH, 'wb') as f:
                pickle.dump(sensitivity_model, f)
            with open(SCALER_PATH, 'wb') as f:
                pickle.dump(scaler, f)
        else:
            # Load models and scaler
            with open(QUALITY_MODEL_PATH, 'rb') as f:
                quality_model = pickle.load(f)
            with open(SENSITIVITY_MODEL_PATH, 'rb') as f:
                sensitivity_model = pickle.load(f)
            with open(SCALER_PATH, 'rb') as f:
                scaler = pickle.load(f)
        
        # Prepare input data
        input_data = np.array([[
            nitrogen, phosphorus, potassium, ph, ec, organic_carbon,
            calcium, magnesium, sulfur, zinc, iron, copper, 
            manganese, boron, cec, clay_content, silt_content, sand_content
        ]])
        
        # Scale input
        input_scaled = scaler.transform(input_data)
        
        # Make quality prediction
        quality_prediction = quality_model.predict(input_scaled)[0]
        quality_probs = quality_model.predict_proba(input_scaled)[0]
        
        # Make sensitivity predictions
        sensitivity_predictions = sensitivity_model.predict(input_scaled)[0]
        
        # Create soil quality visualization
        fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Soil quality probabilities
        if hasattr(quality_model, 'classes_'):
            quality_classes = quality_model.classes_
        else:
            quality_classes = np.array(QUALITY_CLASSES)
            
        ax1.bar(quality_classes, quality_probs * 100, color='skyblue')
        ax1.set_ylabel('Probability (%)')
        ax1.set_title('Soil Quality Classification')
        ax1.set_ylim(0, 100)
        
        # Add percentage annotations
        for i, v in enumerate(quality_probs):
            ax1.text(i, v * 100 + 3, f"{v*100:.1f}%", ha='center')
            
        # Highlight the predicted class
        predicted_idx = np.where(quality_classes == quality_prediction)[0][0]
        ax1.get_children()[predicted_idx].set_color('green')
        
        # Plot 2: Soil texture triangle
        # This is a simplified representation
        # In a real implementation, you would use a proper soil texture triangle
        ax2.scatter(sand_content, clay_content, s=200, color='brown', edgecolor='black', zorder=5)
        
        # Add soil texture regions (simplified)
        sand_points = np.array([[85, 0], [90, 10], [100, 0]])
        clay_points = np.array([[0, 60], [10, 90], [0, 100]])
        silt_points = np.array([[0, 0], [0, 10], [10, 0]])
        loam_points = np.array([[40, 15], [30, 35], [50, 35], [60, 15]])
        
        ax2.fill(sand_points[:, 0], sand_points[:, 1], alpha=0.3, color='yellow', label='Sandy')
        ax2.fill(clay_points[:, 0], clay_points[:, 1], alpha=0.3, color='red', label='Clay')
        ax2.fill(silt_points[:, 0], silt_points[:, 1], alpha=0.3, color='blue', label='Silt')
        ax2.fill(loam_points[:, 0], loam_points[:, 1], alpha=0.3, color='green', label='Loam')
        
        ax2.set_xlim(0, 100)
        ax2.set_ylim(0, 100)
        ax2.set_xlabel('Sand Content (%)')
        ax2.set_ylabel('Clay Content (%)')
        ax2.set_title('Soil Texture Classification')
        ax2.legend(loc='upper right')
        
        # Add current soil texture annotation
        soil_texture = get_soil_texture(sand_content, silt_content, clay_content)
        ax2.annotate(f"Your soil: {soil_texture}", 
                    xy=(sand_content, clay_content),
                    xytext=(sand_content + 10, clay_content + 10),
                    arrowprops=dict(facecolor='black', shrink=0.05))
        
        plt.tight_layout()
        
        # Create crop sensitivity visualization
        fig2, ax3 = plt.subplots(figsize=(12, 8))
        
        # Sort crops by sensitivity score
        crop_scores = list(zip(CROP_TYPES, sensitivity_predictions))
        crop_scores.sort(key=lambda x: x[1], reverse=True)
        
        top_crops = [cs[0] for cs in crop_scores[:10]]
        top_scores = [cs[1] for cs in crop_scores[:10]]
        
        # Create horizontal bar chart
        bars = ax3.barh(top_crops, top_scores, color='green')
        ax3.set_xlim(0, 10)
        ax3.set_xlabel('Suitability Score (0-10)')
        ax3.set_title('Top 10 Crops Suitable for This Soil')
        
        # Add score annotations
        for bar in bars:
            width = bar.get_width()
            ax3.text(width + 0.1, bar.get_y() + bar.get_height()/2, f"{width:.1f}", 
                    va='center')
            
        # Color code the bars based on score
        for i, bar in enumerate(bars):
            if top_scores[i] >= 8:
                bar.set_color('darkgreen')
            elif top_scores[i] >= 6:
                bar.set_color('green')
            elif top_scores[i] >= 4:
                bar.set_color('yellowgreen')
            else:
                bar.set_color('orange')
        
        plt.tight_layout()
        
        # Create nutrient balance visualization
        fig3, ax4 = plt.subplots(figsize=(10, 6))
        
        # Define optimal ranges for key nutrients
        nutrient_names = ['N', 'P', 'K', 'pH', 'OC', 'Ca', 'Mg', 'S', 'Zn', 'Fe', 'Cu', 'Mn', 'B']
        nutrient_values = [nitrogen, phosphorus, potassium, ph, organic_carbon, 
                          calcium, magnesium, sulfur, zinc, iron, copper, manganese, boron]
        
        # Define optimal ranges (min, max) for each nutrient
        optimal_ranges = {
            'N': (60, 120),
            'P': (30, 60),
            'K': (40, 80),
            'pH': (6.0, 7.5),
            'OC': (0.8, 1.5),
            'Ca': (120, 250),
            'Mg': (30, 70),
            'S': (10, 30),
            'Zn': (0.5, 1.5),
            'Fe': (2.5, 5.0),
            'Cu': (0.2, 0.8),
            'Mn': (1.0, 5.0),
            'B': (0.5, 1.0)
        }
        
        # Calculate nutrient status (below, optimal, above)
        nutrient_status = []
        for name, value in zip(nutrient_names, nutrient_values):
            min_val, max_val = optimal_ranges.get(name, (0, 100))
            if value < min_val:
                nutrient_status.append('Low')
            elif value > max_val:
                nutrient_status.append('High')
            else:
                nutrient_status.append('Optimal')
        
        # Create color map for status
        status_colors = {'Low': 'orange', 'Optimal': 'green', 'High': 'red'}
        bar_colors = [status_colors[status] for status in nutrient_status]
        
        # Create the bar chart
        bars = ax4.bar(nutrient_names, nutrient_values, color=bar_colors)
        
        # Add optimal range indicators
        for i, name in enumerate(nutrient_names):
            min_val, max_val = optimal_ranges.get(name, (0, 100))
            ax4.plot([i-0.4, i+0.4], [min_val, min_val], 'k--', alpha=0.7)
            ax4.plot([i-0.4, i+0.4], [max_val, max_val], 'k--', alpha=0.7)
        
        ax4.set_ylabel('Value')
        ax4.set_title('Nutrient Balance Analysis')
        
        # Add a legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='orange', label='Low'),
            Patch(facecolor='green', label='Optimal'),
            Patch(facecolor='red', label='High')
        ]
        ax4.legend(handles=legend_elements, loc='upper right')
        
        plt.tight_layout()
        
        # Create result text
        result = f"## Soil Quality Assessment\n\n"
        result += f"**Overall soil quality:** {quality_prediction}\n\n"
        result += f"**Soil texture:** {soil_texture}\n\n"
        
        # Add nutrient status summary
        result += f"## Nutrient Status\n\n"
        result += f"| Nutrient | Value | Status | Optimal Range |\n"
        result += f"|----------|-------|--------|---------------|\n"
        
        for name, value, status in zip(nutrient_names, nutrient_values, nutrient_status):
            min_val, max_val = optimal_ranges.get(name, (0, 100))
            result += f"| {name} | {value} | {status} | {min_val} - {max_val} |\n"
        
        # Add top crop recommendations
        result += f"\n## Top Crop Recommendations\n\n"
        for i, (crop, score) in enumerate(crop_scores[:5], 1):
            result += f"{i}. {crop} (Suitability score: {score:.1f}/10)\n"
        
        # Add improvement recommendations
        result += f"\n## Soil Improvement Recommendations\n\n"
        
        # Check for pH issues
        if ph < 5.5:
            result += "- **Acidity correction:** Apply agricultural lime to raise pH\n"
        elif ph > 7.5:
            result += "- **Alkalinity correction:** Apply agricultural sulfur or gypsum to lower pH\n"
        
        # Check for organic carbon
        if organic_carbon < 0.8:
            result += "- **Organic matter:** Incorporate compost, manure, or green manures\n"
        
        # Check for major nutrients
        if 'Low' in [nutrient_status[0], nutrient_status[1], nutrient_status[2]]:
            result += "- **Macronutrients:** Apply balanced NPK fertilizer based on soil test\n"
        
        # Check for micronutrients
        micro_deficiencies = [name for name, status in zip(nutrient_names[7:], nutrient_status[7:]) if status == 'Low']
        if micro_deficiencies:
            result += f"- **Micronutrients:** Apply supplements for {', '.join(micro_deficiencies)}\n"
        
        # Check for texture issues
        if sand_content > 70:
            result += "- **Sandy soil improvement:** Add organic matter to improve water retention\n"
        elif clay_content > 40:
            result += "- **Clay soil improvement:** Add organic matter and consider deep tillage to improve drainage\n"
        
        return result, fig1, fig2, fig3
    except Exception as e:
        return f"Error making prediction: {str(e)}", None, None, None

# Function to determine soil texture class
def get_soil_texture(sand, silt, clay):
    # Simplified soil texture classification
    if sand >= 70:
        return "Sandy"
    elif clay >= 40:
        return "Clay"
    elif silt >= 80:
        return "Silty"
    elif clay >= 35 and sand >= 45:
        return "Sandy Clay"
    elif clay >= 35 and silt >= 45:
        return "Silty Clay"
    elif clay >= 25 and sand <= 45 and silt <= 45:
        return "Clay Loam"
    elif silt >= 50 and clay >= 25:
        return "Silty Clay Loam"
    elif sand >= 50 and clay >= 20:
        return "Sandy Clay Loam"
    elif sand >= 50 and sand <= 70 and silt >= 30:
        return "Sandy Loam"
    elif silt >= 50 and clay <= 25:
        return "Silt Loam"
    else:
        return "Loam"

# Create Gradio interface
with gr.Blocks(title="Soil Quality and Sensitivity Prediction") as demo:
    gr.Markdown("# Soil Quality and Sensitivity Prediction")
    gr.Markdown("Assess soil fertility and predict sensitivity to different crops using chemical composition and environmental data.")
    
    with gr.Tab("Soil Analysis"):
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Macronutrients")
                nitrogen = gr.Slider(minimum=0, maximum=200, value=sample_data['nitrogen'], 
                                    label="Nitrogen (kg/ha)")
                phosphorus = gr.Slider(minimum=0, maximum=100, value=sample_data['phosphorus'], 
                                      label="Phosphorus (kg/ha)")
                potassium = gr.Slider(minimum=0, maximum=100, value=sample_data['potassium'], 
                                     label="Potassium (kg/ha)")
                
                gr.Markdown("### Soil Properties")
                ph = gr.Slider(minimum=3, maximum=10, value=sample_data['ph'], 
                              label="pH")
                ec = gr.Slider(minimum=0, maximum=4, step=0.1, value=sample_data['ec'], 
                              label="Electrical Conductivity (dS/m)")
                organic_carbon = gr.Slider(minimum=0, maximum=3, step=0.1, value=sample_data['organic_carbon'], 
                                         label="Organic Carbon (%)")
                cec = gr.Slider(minimum=0, maximum=40, value=sample_data['cec'], 
                               label="Cation Exchange Capacity (cmol/kg)")
            
            with gr.Column():
                gr.Markdown("### Secondary Nutrients")
                calcium = gr.Slider(minimum=0, maximum=500, value=sample_data['calcium'], 
                                   label="Calcium (ppm)")
                magnesium = gr.Slider(minimum=0, maximum=200, value=sample_data['magnesium'], 
                                     label="Magnesium (ppm)")
                sulfur = gr.Slider(minimum=0, maximum=50, value=sample_data['sulfur'], 
                                  label="Sulfur (ppm)")
                
                gr.Markdown("### Micronutrients")
                zinc = gr.Slider(minimum=0, maximum=5, step=0.1, value=sample_data['zinc'], 
                                label="Zinc (ppm)")
                iron = gr.Slider(minimum=0, maximum=20, step=0.1, value=sample_data['iron'], 
                                label="Iron (ppm)")
                copper = gr.Slider(minimum=0, maximum=5, step=0.1, value=sample_data['copper'], 
                                  label="Copper (ppm)")
                manganese = gr.Slider(minimum=0, maximum=10, step=0.1, value=sample_data['manganese'], 
                                     label="Manganese (ppm)")
                boron = gr.Slider(minimum=0, maximum=5, step=0.1, value=sample_data['boron'], 
                                 label="Boron (ppm)")
            
            with gr.Column():
                gr.Markdown("### Soil Texture")
                clay_content = gr.Slider(minimum=0, maximum=100, value=sample_data['clay_content'], 
                                        label="Clay Content (%)")
                silt_content = gr.Slider(minimum=0, maximum=100, value=sample_data['silt_content'], 
                                        label="Silt Content (%)")
                sand_content = gr.Slider(minimum=0, maximum=100, value=sample_data['sand_content'], 
                                        label="Sand Content (%)")
                
                # Add a validator to ensure percentages sum to 100
                def validate_texture(clay, silt, sand):
                    total = clay + silt + sand
                    if abs(total - 100) > 1:  # Allow small rounding errors
                        return f"Error: Clay, silt, and sand percentages must sum to 100% (current: {total}%)"
                    return ""
                
                texture_validator = gr.Textbox(label="Validation", interactive=False)
                
                # Update validation message when sliders change
                clay_content.change(fn=validate_texture, 
                                   inputs=[clay_content, silt_content, sand_content], 
                                   outputs=texture_validator)
                silt_content.change(fn=validate_texture, 
                                   inputs=[clay_content, silt_content, sand_content], 
                                   outputs=texture_validator)
                sand_content.change(fn=validate_texture, 
                                   inputs=[clay_content, silt_content, sand_content], 
                                   outputs=texture_validator)
        
        analyze_btn = gr.Button("Analyze Soil")
        
        with gr.Row():
            result_md = gr.Markdown(label="Analysis Results")
        
        with gr.Row():
            quality_plot = gr.Plot(label="Soil Quality Classification")
            crop_plot = gr.Plot(label="Crop Suitability")
        
        with gr.Row():
            nutrient_plot = gr.Plot(label="Nutrient Balance")
        
        analyze_btn.click(
            fn=predict_soil_quality,
            inputs=[nitrogen, phosphorus, potassium, ph, ec, organic_carbon,
                   calcium, magnesium, sulfur, zinc, iron, copper, 
                   manganese, boron, cec, clay_content, silt_content, sand_content],
            outputs=[result_md, quality_plot, crop_plot, nutrient_plot]
        )
    
    with gr.Tab("Train Model"):
        gr.Markdown("Upload your own dataset to train the model.")
        gr.Markdown("""
        The dataset should have columns:
        - nitrogen, phosphorus, potassium, ph, ec, organic_carbon
        - calcium, magnesium, sulfur, zinc, iron, copper, manganese, boron
        - cec, clay_content, silt_content, sand_content
        - soil_quality (target variable for quality classification)
        - One column per crop type with sensitivity scores (0-10)
        """)
        
        data_file = gr.File(label="Upload CSV Dataset")
        train_btn = gr.Button("Train Model")
        train_result = gr.Textbox(label="Training Result")
        
        train_btn.click(
            fn=train_models,
            inputs=data_file,
            outputs=train_result
        )
    
    gr.Markdown("## How to Use")
    gr.Markdown("""
    1. Enter your soil test results:
       - Macronutrients (N, P, K)
       - Secondary nutrients (Ca, Mg, S)
       - Micronutrients (Zn, Fe, Cu, Mn, B)
       - Soil properties (pH, EC, organic carbon, CEC)
       - Soil texture (clay, silt, sand percentages)
       
    2. Click 'Analyze Soil' to get comprehensive soil assessment
    
    3. The system will provide:
       - Overall soil quality classification
       - Soil texture classification
       - Nutrient status analysis
       - Crop suitability rankings
       - Soil improvement recommendations
    """)
    
    gr.Markdown("## Note")
    gr.Markdown("""
    For accurate results, soil samples should be:
    - Collected from multiple locations in the field
    - Taken at the appropriate depth (usually 0-15 cm for most crops)
    - Properly mixed to create a representative composite sample
    - Analyzed by a certified soil testing laboratory
    
    The soil texture components (clay, silt, sand) must sum to 100%.
    """)

if __name__ == "__main__":
    demo.launch()