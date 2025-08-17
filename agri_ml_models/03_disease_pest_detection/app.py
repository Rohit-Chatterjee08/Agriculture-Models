import gradio as gr
import numpy as np
import tensorflow as tf
import os
import pickle
from tensorflow.keras.models import Sequential, load_model, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.optimizers import Adam
from PIL import Image
import matplotlib.pyplot as plt

# Path to save/load the model
MODEL_PATH = "plant_disease_model.h5"
LABELS_PATH = "disease_labels.pkl"

# Common plant diseases for the model
DISEASES = [
    'Apple___Apple_scab',
    'Apple___Black_rot',
    'Apple___Cedar_apple_rust',
    'Apple___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

# Function to create a simple CNN model
def create_model(input_shape=(224, 224, 3), num_classes=len(DISEASES)):
    # Use MobileNetV2 as base model for transfer learning
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    
    # Freeze the base model layers
    for layer in base_model.layers:
        layer.trainable = False
        
    # Create the model
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    
    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# Function to preprocess the image
def preprocess_image(image):
    # Resize to expected size
    image = image.resize((224, 224))
    # Convert to array and normalize
    img_array = img_to_array(image) / 255.0
    # Expand dimensions for batch
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# Function to train the model
def train_model(data_folder):
    try:
        # This is a placeholder for actual training code
        # In a real implementation, you would:
        # 1. Load images from the data_folder
        # 2. Preprocess images and create labels
        # 3. Split into train/validation sets
        # 4. Train the model
        
        # For demonstration, we'll just create and save a model
        model = create_model()
        model.save(MODEL_PATH)
        
        # Save the labels
        with open(LABELS_PATH, 'wb') as f:
            pickle.dump(DISEASES, f)
        
        return "Model trained and saved successfully! (Note: This is a demonstration model)"
    except Exception as e:
        return f"Error training model: {str(e)}"

# Function to make predictions
def predict_disease(image):
    try:
        # Check if model exists, if not, create a simple one
        if not os.path.exists(MODEL_PATH):
            model = create_model()
            model.save(MODEL_PATH)
            
            # Save the labels
            with open(LABELS_PATH, 'wb') as f:
                pickle.dump(DISEASES, f)
        else:
            # Load the model
            model = load_model(MODEL_PATH)
            
        # Load labels if they exist
        if os.path.exists(LABELS_PATH):
            with open(LABELS_PATH, 'rb') as f:
                labels = pickle.load(f)
        else:
            labels = DISEASES
        
        # Preprocess the image
        processed_image = preprocess_image(image)
        
        # Make prediction
        predictions = model.predict(processed_image)[0]
        
        # Get top 3 predictions
        top_indices = predictions.argsort()[-3:][::-1]
        top_diseases = [labels[i] for i in top_indices]
        top_probs = [predictions[i] for i in top_indices]
        
        # Format the disease names for better readability
        formatted_diseases = []
        for disease in top_diseases:
            parts = disease.split('___')
            plant = parts[0].replace('_', ' ')
            condition = parts[1].replace('_', ' ')
            formatted_diseases.append(f"{plant} - {condition}")
        
        # Create result text
        result = f"Top prediction: {formatted_diseases[0]} ({top_probs[0]*100:.1f}%)\n\n"
        result += "Alternative possibilities:\n"
        for i, (disease, prob) in enumerate(zip(formatted_diseases[1:], top_probs[1:]), 1):
            result += f"{i}. {disease} ({prob*100:.1f}%)\n"
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(10, 5))
        y_pos = np.arange(len(formatted_diseases))
        ax.barh(y_pos, [prob * 100 for prob in top_probs], align='center')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(formatted_diseases)
        ax.invert_yaxis()  # Labels read top-to-bottom
        ax.set_xlabel('Probability (%)')
        ax.set_title('Disease Prediction Probabilities')
        
        for i, v in enumerate([prob * 100 for prob in top_probs]):
            ax.text(v + 1, i, f"{v:.1f}%", color='blue', fontweight='bold')
            
        # Get treatment recommendations based on the top disease
        treatment = get_treatment_recommendation(top_diseases[0])
            
        return result, fig, treatment
    except Exception as e:
        return f"Error making prediction: {str(e)}", None, "Unable to provide treatment recommendations."

# Function to provide treatment recommendations
def get_treatment_recommendation(disease):
    # Dictionary of treatment recommendations for common diseases
    treatments = {
        'Apple___Apple_scab': """
        # Treatment for Apple Scab
        
        ## Immediate Actions:
        1. Remove and destroy infected leaves and fruit
        2. Apply fungicide treatments (e.g., captan, myclobutanil)
        3. Ensure proper spacing between trees for air circulation
        
        ## Preventive Measures:
        1. Plant resistant apple varieties
        2. Apply preventive fungicide in early spring
        3. Rake and remove fallen leaves in autumn
        4. Prune trees to improve air circulation
        """,
        
        'Apple___Black_rot': """
        # Treatment for Apple Black Rot
        
        ## Immediate Actions:
        1. Remove mummified fruit and cankers from trees
        2. Apply fungicides containing captan or thiophanate-methyl
        3. Prune out dead or infected branches
        
        ## Preventive Measures:
        1. Maintain tree vigor with proper fertilization
        2. Ensure good air circulation through proper pruning
        3. Control insects that may create entry wounds
        4. Apply protective fungicides during the growing season
        """,
        
        'Corn_(maize)___Common_rust_': """
        # Treatment for Corn Common Rust
        
        ## Immediate Actions:
        1. Apply fungicides containing azoxystrobin, pyraclostrobin, or propiconazole
        2. Ensure proper field drainage
        
        ## Preventive Measures:
        1. Plant rust-resistant corn hybrids
        2. Rotate crops to reduce disease pressure
        3. Plant early to avoid peak rust season
        4. Maintain proper plant spacing
        """,
        
        'Potato___Late_blight': """
        # Treatment for Potato Late Blight
        
        ## Immediate Actions:
        1. Apply fungicides containing chlorothalonil, mancozeb, or copper-based compounds
        2. Remove and destroy infected plants to prevent spread
        3. Increase plant spacing to improve air circulation
        
        ## Preventive Measures:
        1. Plant certified disease-free seed potatoes
        2. Use resistant varieties when available
        3. Avoid overhead irrigation
        4. Practice crop rotation (3-4 years)
        5. Monitor weather conditions and apply preventive fungicides before wet periods
        """,
        
        'Tomato___Early_blight': """
        # Treatment for Tomato Early Blight
        
        ## Immediate Actions:
        1. Remove and destroy infected lower leaves
        2. Apply fungicides containing chlorothalonil, mancozeb, or copper-based compounds
        3. Mulch around plants to prevent soil splash
        
        ## Preventive Measures:
        1. Use disease-resistant varieties
        2. Practice crop rotation (2-3 years)
        3. Provide adequate plant spacing
        4. Water at the base of plants, avoiding leaf wetness
        5. Stake or cage plants to keep foliage off the ground
        """
    }
    
    # Return treatment if available, otherwise provide general advice
    if disease in treatments:
        return treatments[disease]
    else:
        return """
        # General Disease Management
        
        Without specific identification, here are general recommendations:
        
        ## General Actions:
        1. Remove and destroy infected plant parts
        2. Improve air circulation around plants
        3. Avoid overhead watering
        4. Apply appropriate fungicide or insecticide after proper identification
        
        ## Preventive Measures:
        1. Use disease-resistant varieties when available
        2. Practice crop rotation
        3. Maintain plant vigor through proper nutrition
        4. Keep garden clean of plant debris
        5. Monitor plants regularly for early detection
        
        ## Important:
        Consult with a local agricultural extension service for specific diagnosis and treatment recommendations.
        """

# Create Gradio interface
with gr.Blocks(title="Plant Disease and Pest Detection") as demo:
    gr.Markdown("# Plant Disease and Pest Detection")
    gr.Markdown("Upload an image of a plant leaf to detect diseases or pest infestations.")
    
    with gr.Tab("Detect Disease"):
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="pil", label="Upload Plant Image")
                predict_btn = gr.Button("Detect Disease")
            
            with gr.Column():
                result_text = gr.Textbox(label="Detection Result", lines=6)
                result_plot = gr.Plot(label="Prediction Probabilities")
        
        treatment_md = gr.Markdown(label="Treatment Recommendations")
        
        predict_btn.click(
            fn=predict_disease,
            inputs=image_input,
            outputs=[result_text, result_plot, treatment_md]
        )
    
    with gr.Tab("Train Model"):
        gr.Markdown("Upload a folder containing disease images organized in subfolders by disease class.")
        gr.Markdown("Note: Training a full CNN model requires significant computational resources and time.")
        
        data_folder = gr.File(label="Upload Dataset Folder (zip)", file_types=["zip"])
        train_btn = gr.Button("Train Model")
        train_result = gr.Textbox(label="Training Result")
        
        train_btn.click(
            fn=train_model,
            inputs=data_folder,
            outputs=train_result
        )
    
    gr.Markdown("## How to Use")
    gr.Markdown("""
    1. Upload a clear image of a plant leaf showing symptoms
    2. Click 'Detect Disease' to analyze the image
    3. View the detection results and treatment recommendations
    
    For best results:
    - Use well-lit, in-focus images
    - Capture the affected area clearly
    - Include some healthy tissue for comparison
    """)

if __name__ == "__main__":
    demo.launch()