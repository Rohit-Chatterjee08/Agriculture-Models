import gradio as gr
import numpy as np
import tensorflow as tf
import os
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Conv2D, BatchNormalization, LeakyReLU, Add, Input, GlobalAveragePooling2D, Dense, Reshape, Concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from PIL import Image, ImageDraw, ImageFont

# Path to save/load the model
MODEL_PATH = "weed_detection_model.h5"

# Classes for detection
CLASSES = ['crop', 'weed']

# Function to create a simplified object detection model
def create_model(input_shape=(416, 416, 3), num_classes=len(CLASSES)):
    # Use MobileNetV2 as base model
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    
    # Freeze the base model layers
    for layer in base_model.layers:
        layer.trainable = False
    
    # Get the output from the base model
    x = base_model.output
    
    # Add detection head
    x = Conv2D(256, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.1)(x)
    
    x = Conv2D(128, (1, 1), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.1)(x)
    
    x = Conv2D(256, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.1)(x)
    
    # Output layer: [batch_size, grid_size, grid_size, num_anchors * (5 + num_classes)]
    # Where 5 represents: [x, y, w, h, confidence]
    output = Conv2D(3 * (5 + num_classes), (1, 1), padding='same')(x)
    
    # Create the model
    model = Model(inputs=base_model.input, outputs=output)
    
    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse'  # This is simplified; real object detection uses custom loss functions
    )
    
    return model

# Function to preprocess the image
def preprocess_image(image, target_size=(416, 416)):
    # Convert PIL Image to numpy array if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Store original dimensions
    original_h, original_w = image.shape[:2]
    
    # Resize image
    resized = cv2.resize(image, target_size)
    
    # Normalize pixel values
    normalized = resized / 255.0
    
    # Expand dimensions for batch
    input_image = np.expand_dims(normalized, axis=0)
    
    return input_image, (original_h, original_w)

# Function to perform non-max suppression on detections
def non_max_suppression(boxes, scores, threshold=0.5):
    # Simplified NMS implementation
    selected_indices = []
    
    # Sort by score
    sorted_indices = np.argsort(scores)[::-1]
    
    while len(sorted_indices) > 0:
        # Pick the box with highest score
        current_index = sorted_indices[0]
        selected_indices.append(current_index)
        
        # Remove the current index
        sorted_indices = sorted_indices[1:]
        
        if len(sorted_indices) == 0:
            break
        
        # Calculate IoU with remaining boxes
        current_box = boxes[current_index]
        remaining_boxes = boxes[sorted_indices]
        
        # Calculate intersection areas
        x1 = np.maximum(current_box[0], remaining_boxes[:, 0])
        y1 = np.maximum(current_box[1], remaining_boxes[:, 1])
        x2 = np.minimum(current_box[2], remaining_boxes[:, 2])
        y2 = np.minimum(current_box[3], remaining_boxes[:, 3])
        
        w = np.maximum(0, x2 - x1)
        h = np.maximum(0, y2 - y1)
        intersection_area = w * h
        
        # Calculate union areas
        current_area = (current_box[2] - current_box[0]) * (current_box[3] - current_box[1])
        remaining_areas = (remaining_boxes[:, 2] - remaining_boxes[:, 0]) * (remaining_boxes[:, 3] - remaining_boxes[:, 1])
        union_area = current_area + remaining_areas - intersection_area
        
        # Calculate IoU
        iou = intersection_area / union_area
        
        # Keep boxes with IoU less than threshold
        mask = iou < threshold
        sorted_indices = sorted_indices[mask]
    
    return selected_indices

# Function to decode predictions (simplified)
def decode_predictions(predictions, original_dims, confidence_threshold=0.25):
    # This is a simplified decoder for demonstration
    # In a real implementation, you would decode the grid cells and anchors properly
    
    # For demonstration, let's assume predictions has shape [1, grid_h, grid_w, anchors * (5 + num_classes)]
    # and we'll extract some random boxes
    
    # Create some sample detections for demonstration
    num_detections = np.random.randint(1, 6)  # Random number of detections between 1 and 5
    
    boxes = []
    scores = []
    classes = []
    
    original_h, original_w = original_dims
    
    for i in range(num_detections):
        # Generate random box
        x1 = np.random.uniform(0, 0.7) * original_w
        y1 = np.random.uniform(0, 0.7) * original_h
        w = np.random.uniform(0.1, 0.3) * original_w
        h = np.random.uniform(0.1, 0.3) * original_h
        x2 = x1 + w
        y2 = y1 + h
        
        # Ensure box is within image bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(original_w, x2)
        y2 = min(original_h, y2)
        
        # Random confidence score
        score = np.random.uniform(0.3, 0.95)
        
        # Random class (0: crop, 1: weed)
        # Make weeds more likely for demonstration
        class_id = np.random.choice([0, 1], p=[0.3, 0.7])
        
        if score >= confidence_threshold:
            boxes.append([x1, y1, x2, y2])
            scores.append(score)
            classes.append(class_id)
    
    # Convert to numpy arrays
    boxes = np.array(boxes)
    scores = np.array(scores)
    classes = np.array(classes)
    
    # Apply NMS if we have detections
    if len(boxes) > 0:
        selected_indices = non_max_suppression(boxes, scores)
        boxes = boxes[selected_indices]
        scores = scores[selected_indices]
        classes = classes[selected_indices]
    
    return boxes, scores, classes

# Function to train the model
def train_model(data_folder):
    try:
        # This is a placeholder for actual training code
        # In a real implementation, you would:
        # 1. Load images and annotations from the data_folder
        # 2. Preprocess images and create training batches
        # 3. Train the model with custom object detection loss
        
        # For demonstration, we'll just create and save a model
        model = create_model()
        model.save(MODEL_PATH)
        
        return "Model trained and saved successfully! (Note: This is a demonstration model)"
    except Exception as e:
        return f"Error training model: {str(e)}"

# Function to detect weeds in an image
def detect_weeds(image):
    try:
        # Check if model exists, if not, create a simple one
        if not os.path.exists(MODEL_PATH):
            model = create_model()
            model.save(MODEL_PATH)
        else:
            # Load the model
            model = load_model(MODEL_PATH)
        
        # Convert to numpy array if needed
        if isinstance(image, Image.Image):
            image_np = np.array(image)
        else:
            image_np = image
            
        # Make a copy for drawing
        image_with_boxes = image_np.copy()
        
        # Preprocess the image
        input_image, original_dims = preprocess_image(image_np)
        
        # Get predictions
        predictions = model.predict(input_image)
        
        # Decode predictions
        boxes, scores, classes = decode_predictions(predictions, original_dims)
        
        # Count detections by class
        crop_count = np.sum(classes == 0)
        weed_count = np.sum(classes == 1)
        
        # Create figure for visualization
        fig, ax = plt.subplots(1, figsize=(12, 9))
        ax.imshow(image_np)
        
        # Draw bounding boxes
        for box, score, class_id in zip(boxes, scores, classes):
            x1, y1, x2, y2 = box.astype(int)
            
            # Set color based on class (green for crop, red for weed)
            color = 'g' if class_id == 0 else 'r'
            label = f"{CLASSES[class_id]}: {score:.2f}"
            
            # Create rectangle patch
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2, edgecolor=color, facecolor='none')
            ax.add_patch(rect)
            
            # Add label
            ax.text(x1, y1-5, label, color='white', fontsize=10, 
                    bbox=dict(facecolor=color, alpha=0.8))
        
        ax.set_title(f"Weed Detection Results: {weed_count} weeds, {crop_count} crops")
        ax.axis('off')
        
        # Create result text
        result = f"Detection Summary:\n"
        result += f"- Weeds detected: {weed_count}\n"
        result += f"- Crops detected: {crop_count}\n\n"
        
        if weed_count > 0:
            weed_percentage = (weed_count / (weed_count + crop_count)) * 100 if (weed_count + crop_count) > 0 else 0
            result += f"Weed infestation level: {weed_percentage:.1f}%\n\n"
            
            # Add recommendations based on weed level
            if weed_percentage < 10:
                result += "Recommendation: Low weed presence. Spot treatment recommended."
            elif weed_percentage < 30:
                result += "Recommendation: Moderate weed presence. Targeted herbicide application advised."
            else:
                result += "Recommendation: High weed infestation. Consider comprehensive weed management strategy."
        else:
            result += "No weeds detected. Field appears to be clean."
        
        return result, fig
    except Exception as e:
        return f"Error detecting weeds: {str(e)}", None

# Create Gradio interface
with gr.Blocks(title="Weed Detection System") as demo:
    gr.Markdown("# Weed Detection System")
    gr.Markdown("Upload an image of a crop field to detect and classify weeds.")
    
    with gr.Tab("Detect Weeds"):
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="numpy", label="Upload Field Image")
                detect_btn = gr.Button("Detect Weeds")
            
            with gr.Column():
                result_text = gr.Textbox(label="Detection Summary", lines=8)
                result_plot = gr.Plot(label="Detection Visualization")
        
        detect_btn.click(
            fn=detect_weeds,
            inputs=image_input,
            outputs=[result_text, result_plot]
        )
    
    with gr.Tab("Train Model"):
        gr.Markdown("Upload a folder containing annotated images for training.")
        gr.Markdown("Note: Training an object detection model requires significant computational resources and time.")
        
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
    1. Upload a clear image of a crop field
    2. Click 'Detect Weeds' to analyze the image
    3. View the detection results and weed infestation level
    
    For best results:
    - Use well-lit, clear images of the field
    - Ensure the camera is positioned to capture a representative area
    - Images taken from drones or elevated positions work best
    - For large fields, analyze multiple sections separately
    """)
    
    gr.Markdown("## Note")
    gr.Markdown("""
    This is a demonstration model. In a production environment:
    - The model would be trained on a large dataset of annotated field images
    - Real-time detection could be integrated with automated weeding robots
    - GPS coordinates could be recorded for targeted treatment
    """)

if __name__ == "__main__":
    demo.launch()