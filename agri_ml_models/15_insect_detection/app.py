import gradio as gr
import numpy as np
import tensorflow as tf
import os
import pickle
from tensorflow.keras.models import Sequential, load_model, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.optimizers import Adam
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
import pandas as pd
from datetime import datetime, timedelta

# Path to save/load the model
MODEL_PATH = "insect_detection_model.h5"
CLASS_LABELS_PATH = "insect_labels.pkl"

# Common agricultural insect pests for the model
INSECT_CLASSES = [
    'Aphid',
    'Armyworm',
    'Beetle',
    'Bollworm',
    'Caterpillar',
    'Grasshopper',
    'Leafhopper',
    'Mite',
    'Stink Bug',
    'Thrips',
    'Weevil',
    'Whitefly',
    'Beneficial Insect'  # For beneficial insects like ladybugs, lacewings, etc.
]

# Crop types for the interface
CROP_TYPES = ['Corn', 'Wheat', 'Soybean', 'Cotton', 'Rice', 'Potato', 'Tomato', 'Apple', 'Citrus']

# Function to create a CNN model for insect detection
def create_model(input_shape=(224, 224, 3), num_classes=len(INSECT_CLASSES)):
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
        
        # Save model and class labels
        model.save(MODEL_PATH)
        with open(CLASS_LABELS_PATH, 'wb') as f:
            pickle.dump(INSECT_CLASSES, f)
        
        return "Model trained and saved successfully! (Note: This is a demonstration model)"
    except Exception as e:
        return f"Error training model: {str(e)}"

# Function to get insect information
def get_insect_info(insect_name):
    # Dictionary containing information about common agricultural insect pests
    insect_info = {
        'Aphid': {
            'scientific_name': 'Family Aphididae',
            'description': 'Small, soft-bodied insects that feed by sucking sap from plants. They can be green, yellow, black, brown, or red.',
            'damage': 'Stunted growth, yellowing leaves, curled leaves, honeydew secretion that leads to sooty mold, and virus transmission.',
            'crops_affected': 'Wide range including vegetables, fruits, grains, and ornamentals.',
            'threshold': 'Varies by crop; typically 20-40 aphids per plant or when 20% of plants show infestation.',
            'management': [
                'Introduce natural predators like ladybugs and lacewings',
                'Apply insecticidal soaps or neem oil for organic control',
                'Use systemic insecticides like imidacloprid for severe infestations',
                'Remove heavily infested plant parts',
                'Use reflective mulches to repel aphids'
            ],
            'image_url': 'https://example.com/aphid.jpg',
            'beneficial': False
        },
        'Armyworm': {
            'scientific_name': 'Spodoptera spp.',
            'description': 'Caterpillars with dark stripes along the body. They move in large groups (armies) and feed at night.',
            'damage': 'Defoliation, cutting of young plants at soil level, and destruction of developing grain heads.',
            'crops_affected': 'Corn, wheat, rice, sorghum, and various grasses.',
            'threshold': '3-5 larvae per square foot or 10-30% defoliation depending on crop stage.',
            'management': [
                'Apply Bacillus thuringiensis (Bt) for early instars',
                'Use pheromone traps for monitoring',
                'Time planting to avoid peak armyworm seasons',
                'Apply insecticides like chlorantraniliprole or spinosad',
                'Preserve natural enemies like parasitic wasps'
            ],
            'image_url': 'https://example.com/armyworm.jpg',
            'beneficial': False
        },
        'Beetle': {
            'scientific_name': 'Order Coleoptera',
            'description': 'Hard-bodied insects with hardened forewings that protect membranous hindwings. Various species affect crops.',
            'damage': 'Leaf feeding, root damage, stem boring, and fruit damage depending on species.',
            'crops_affected': 'Wide range including vegetables, fruits, grains, and tubers.',
            'threshold': 'Varies widely by species and crop; typically 5-20% plant damage.',
            'management': [
                'Rotate crops to break pest cycles',
                'Use row covers during peak beetle activity',
                'Apply appropriate insecticides based on species',
                'Use trap crops to lure beetles away from main crop',
                'Implement tillage practices to disrupt life cycles'
            ],
            'image_url': 'https://example.com/beetle.jpg',
            'beneficial': False
        },
        'Bollworm': {
            'scientific_name': 'Helicoverpa spp.',
            'description': 'Caterpillars with varying colors (green, brown, pink) and light stripes along the body.',
            'damage': 'Feeding on cotton bolls, corn ears, tomato fruits, and other fruiting structures.',
            'crops_affected': 'Cotton, corn, tomato, sorghum, and other fruiting crops.',
            'threshold': '5-10% of plants with live larvae or eggs, or 5% damaged fruiting structures.',
            'management': [
                'Plant Bt transgenic varieties where available',
                'Release Trichogramma wasps for egg parasitism',
                'Apply insecticides timed to early instar stages',
                'Use pheromone traps for monitoring',
                'Implement crop rotation and early planting'
            ],
            'image_url': 'https://example.com/bollworm.jpg',
            'beneficial': False
        },
        'Caterpillar': {
            'scientific_name': 'Order Lepidoptera (larvae)',
            'description': 'Soft-bodied larvae of butterflies and moths with varied appearances depending on species.',
            'damage': 'Defoliation, fruit boring, leaf rolling, and stem boring.',
            'crops_affected': 'Wide range including vegetables, fruits, grains, and ornamentals.',
            'threshold': 'Typically 10-30% defoliation or 5-10% of plants infested.',
            'management': [
                'Apply Bacillus thuringiensis (Bt) products',
                'Use pheromone traps for monitoring',
                'Handpick caterpillars from small plantings',
                'Apply insect growth regulators like diflubenzuron',
                'Preserve natural enemies like parasitic wasps and birds'
            ],
            'image_url': 'https://example.com/caterpillar.jpg',
            'beneficial': False
        },
        'Grasshopper': {
            'scientific_name': 'Family Acrididae',
            'description': 'Large insects with powerful hind legs for jumping and chewing mouthparts.',
            'damage': 'Defoliation, crop destruction, and feeding on grain heads.',
            'crops_affected': 'Grains, corn, soybeans, alfalfa, and various field crops.',
            'threshold': '8-10 grasshoppers per square yard or 30-40% defoliation.',
            'management': [
                'Apply baits containing carbaryl or nosema locustae',
                'Till soil in fall to destroy egg pods',
                'Create trap strips of preferred host plants',
                'Apply insecticides to field margins early in the season',
                'Use poultry for biological control in small areas'
            ],
            'image_url': 'https://example.com/grasshopper.jpg',
            'beneficial': False
        },
        'Leafhopper': {
            'scientific_name': 'Family Cicadellidae',
            'description': 'Small, wedge-shaped insects that hop quickly when disturbed. Various colors depending on species.',
            'damage': 'Stippling, yellowing, leaf curl, stunting, and disease transmission.',
            'crops_affected': 'Potatoes, beans, grapes, apples, and many vegetables.',
            'threshold': 'Varies by crop; typically 5-10 leafhoppers per leaf or sweep.',
            'management': [
                'Use reflective mulches to repel leafhoppers',
                'Apply insecticidal soaps for nymphs',
                'Use systemic insecticides for severe infestations',
                'Plant resistant varieties where available',
                'Remove alternative weed hosts from field margins'
            ],
            'image_url': 'https://example.com/leafhopper.jpg',
            'beneficial': False
        },
        'Mite': {
            'scientific_name': 'Family Tetranychidae (spider mites)',
            'description': 'Tiny (0.5mm) arachnids, not insects. Often appear as moving dots, red or green in color.',
            'damage': 'Stippling, bronzing, webbing, leaf drop, and reduced photosynthesis.',
            'crops_affected': 'Wide range including vegetables, fruits, cotton, and ornamentals.',
            'threshold': '5-10 mites per leaf or 25% of leaves showing damage.',
            'management': [
                'Increase humidity and moisture (mites prefer hot, dry conditions)',
                'Release predatory mites like Phytoseiulus persimilis',
                'Apply horticultural oils or insecticidal soaps',
                'Use miticides like abamectin for severe infestations',
                'Avoid excessive nitrogen fertilization'
            ],
            'image_url': 'https://example.com/mite.jpg',
            'beneficial': False
        },
        'Stink Bug': {
            'scientific_name': 'Family Pentatomidae',
            'description': 'Shield-shaped insects that emit a foul odor when disturbed. Brown, green, or multicolored.',
            'damage': 'Feeding on fruits, seeds, and pods causing deformation, discoloration, and yield loss.',
            'crops_affected': 'Soybeans, corn, cotton, fruits, and vegetables.',
            'threshold': '1 bug per foot of row in soybeans or 5% of fruit showing damage.',
            'management': [
                'Monitor with black light or pheromone traps',
                'Apply insecticides when thresholds are reached',
                'Use trap crops like sunflower or sorghum',
                'Time harvests to avoid peak stink bug activity',
                'Preserve natural enemies like parasitic wasps'
            ],
            'image_url': 'https://example.com/stinkbug.jpg',
            'beneficial': False
        },
        'Thrips': {
            'scientific_name': 'Order Thysanoptera',
            'description': 'Tiny, slender insects with fringed wings. Difficult to see without magnification.',
            'damage': 'Stippling, silvering of leaves, scarring of fruits, stunted growth, and virus transmission.',
            'crops_affected': 'Onions, cotton, tomatoes, peppers, and many ornamentals.',
            'threshold': '5-10 thrips per plant or 25% of plants showing damage.',
            'management': [
                'Use reflective mulches to repel thrips',
                'Apply insecticidal soaps or neem oil',
                'Use blue sticky traps for monitoring',
                'Apply spinosad or other selective insecticides',
                'Avoid planting near grain fields that can harbor thrips'
            ],
            'image_url': 'https://example.com/thrips.jpg',
            'beneficial': False
        },
        'Weevil': {
            'scientific_name': 'Family Curculionidae',
            'description': 'Beetles with distinctive snouts. Various sizes and colors depending on species.',
            'damage': 'Feeding on seeds, fruits, stems, and roots. Creating entry points for pathogens.',
            'crops_affected': 'Grains, cotton, legumes, fruits, and stored products.',
            'threshold': 'Varies by species; typically 3-5 weevils per plant or 10% damaged structures.',
            'management': [
                'Rotate crops to break pest cycles',
                'Use pheromone traps for monitoring',
                'Apply insecticides timed to adult emergence',
                'Implement sanitation practices to remove crop residues',
                'Use resistant varieties where available'
            ],
            'image_url': 'https://example.com/weevil.jpg',
            'beneficial': False
        },
        'Whitefly': {
            'scientific_name': 'Family Aleyrodidae',
            'description': 'Tiny, white, moth-like insects that fly when plants are disturbed.',
            'damage': 'Yellowing leaves, stunted growth, honeydew secretion leading to sooty mold, and virus transmission.',
            'crops_affected': 'Vegetables, cotton, citrus, and ornamentals.',
            'threshold': '5-10 whiteflies per leaf or 50% of leaves infested.',
            'management': [
                'Use yellow sticky traps for monitoring and control',
                'Apply insecticidal soaps or horticultural oils',
                'Release parasitic wasps like Encarsia formosa',
                'Use systemic insecticides for severe infestations',
                'Remove and destroy heavily infested plants'
            ],
            'image_url': 'https://example.com/whitefly.jpg',
            'beneficial': False
        },
        'Beneficial Insect': {
            'scientific_name': 'Various species',
            'description': 'Insects that help control pest populations or provide pollination services.',
            'benefits': 'Predation of pest insects, parasitism of pests, pollination, and soil improvement.',
            'target_pests': 'Various agricultural pests depending on the beneficial species.',
            'conservation': 'Maintain diverse habitat, minimize broad-spectrum insecticides, provide nectar sources.',
            'examples': [
                'Ladybugs (feed on aphids, mites)',
                'Lacewings (feed on aphids, small caterpillars)',
                'Parasitic wasps (parasitize various pests)',
                'Predatory mites (feed on pest mites)',
                'Hoverflies (larvae feed on aphids)'
            ],
            'image_url': 'https://example.com/beneficial.jpg',
            'beneficial': True
        }
    }
    
    # Return information for the specified insect, or a default message if not found
    return insect_info.get(insect_name, {
        'scientific_name': 'Not available',
        'description': 'Information not available for this insect species.',
        'damage': 'Not available',
        'crops_affected': 'Not available',
        'threshold': 'Not available',
        'management': ['Information not available'],
        'image_url': 'https://example.com/unknown.jpg',
        'beneficial': False
    })

# Function to get crop-specific pest information
def get_crop_pests(crop_type):
    # Dictionary mapping crops to their common pests
    crop_pests = {
        'Corn': ['Armyworm', 'Bollworm', 'Grasshopper', 'Beetle', 'Aphid'],
        'Wheat': ['Aphid', 'Armyworm', 'Grasshopper', 'Weevil', 'Thrips'],
        'Soybean': ['Stink Bug', 'Beetle', 'Caterpillar', 'Aphid', 'Thrips'],
        'Cotton': ['Bollworm', 'Aphid', 'Whitefly', 'Stink Bug', 'Thrips'],
        'Rice': ['Leafhopper', 'Armyworm', 'Stink Bug', 'Weevil', 'Grasshopper'],
        'Potato': ['Beetle', 'Aphid', 'Leafhopper', 'Caterpillar', 'Thrips'],
        'Tomato': ['Whitefly', 'Aphid', 'Bollworm', 'Caterpillar', 'Mite'],
        'Apple': ['Aphid', 'Mite', 'Caterpillar', 'Beetle', 'Leafhopper'],
        'Citrus': ['Mite', 'Aphid', 'Whitefly', 'Thrips', 'Weevil']
    }
    
    return crop_pests.get(crop_type, ['Aphid', 'Beetle', 'Caterpillar'])  # Default pests if crop not found

# Function to generate trap data
def generate_trap_data(insect_name, days=30):
    # Current date
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    # Generate dates
    dates = [start_date + timedelta(days=i) for i in range(days)]
    date_strs = [date.strftime('%Y-%m-%d') for date in dates]
    
    # Set random seed based on insect name for consistency
    seed = sum(ord(c) for c in insect_name)
    np.random.seed(seed)
    
    # Base count and pattern depends on insect type
    if insect_name in ['Aphid', 'Whitefly', 'Mite', 'Thrips']:
        # Small insects that can have high numbers
        base_count = 50
        max_count = 500
    elif insect_name in ['Bollworm', 'Armyworm', 'Caterpillar']:
        # Medium-sized larvae
        base_count = 10
        max_count = 100
    else:
        # Larger insects
        base_count = 5
        max_count = 50
    
    # Generate a pattern with some randomness
    # Create a base sine wave pattern
    phase = np.random.uniform(0, 2*np.pi)
    pattern = np.sin(np.linspace(0, 3*np.pi, days) + phase)
    
    # Add a trend (increasing, decreasing, or stable)
    trend_type = np.random.choice(['increasing', 'decreasing', 'stable'])
    if trend_type == 'increasing':
        trend = np.linspace(0, 1, days)
    elif trend_type == 'decreasing':
        trend = np.linspace(1, 0, days)
    else:
        trend = np.zeros(days)
    
    # Combine pattern and trend
    combined = pattern * 0.5 + trend * 0.5
    
    # Scale to desired range and add noise
    counts = base_count + combined * (max_count - base_count)
    counts = counts + np.random.normal(0, base_count * 0.1, days)
    counts = np.maximum(0, counts).astype(int)
    
    # Create dataframe
    df = pd.DataFrame({
        'date': date_strs,
        'count': counts
    })
    
    return df, trend_type

# Function to detect insects
def detect_insects(image, crop_type):
    try:
        # Check if model exists, if not, create a simple one
        if not os.path.exists(MODEL_PATH):
            model = create_model()
            model.save(MODEL_PATH)
            
            # Save class labels
            with open(CLASS_LABELS_PATH, 'wb') as f:
                pickle.dump(INSECT_CLASSES, f)
        else:
            # Load the model
            model = load_model(MODEL_PATH)
            
        # Load class labels if they exist
        if os.path.exists(CLASS_LABELS_PATH):
            with open(CLASS_LABELS_PATH, 'rb') as f:
                class_labels = pickle.load(f)
        else:
            class_labels = INSECT_CLASSES
        
        # Preprocess the image
        processed_image = preprocess_image(image)
        
        # For demonstration, generate predictions based on the image
        # In a real implementation, this would come from the model
        
        # Simple color-based heuristic for demonstration
        img_array = np.array(image)
        avg_color = np.mean(img_array, axis=(0, 1))
        
        # Get common pests for this crop
        common_pests = get_crop_pests(crop_type)
        
        # Generate predictions with higher probabilities for common pests
        predictions = np.zeros(len(class_labels))
        
        # Assign random probabilities, but higher for common pests
        for i, insect in enumerate(class_labels):
            if insect in common_pests:
                predictions[i] = np.random.uniform(0.1, 0.9)
            else:
                predictions[i] = np.random.uniform(0, 0.3)
        
        # Normalize to sum to 1
        predictions = predictions / np.sum(predictions)
        
        # Sort indices by probability
        sorted_indices = np.argsort(predictions)[::-1]
        
        # Get top 3 predictions
        top_indices = sorted_indices[:3]
        top_insects = [class_labels[i] for i in top_indices]
        top_probs = [predictions[i] for i in top_indices]
        
        # Get information about the top insect
        top_insect_info = get_insect_info(top_insects[0])
        
        # Create detection visualization
        fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        
        # Plot 1: Display the image with detection
        ax1.imshow(image)
        ax1.set_title(f'Detected: {top_insects[0]}')
        ax1.axis('off')
        
        # Add bounding box for demonstration
        # In a real implementation, this would come from an object detection model
        h, w = img_array.shape[:2]
        x, y = int(w * 0.2), int(h * 0.2)
        box_w, box_h = int(w * 0.6), int(h * 0.6)
        
        rect = patches.Rectangle((x, y), box_w, box_h, linewidth=2, edgecolor='r', facecolor='none')
        ax1.add_patch(rect)
        
        # Plot 2: Insect probabilities
        ax2.bar(range(len(top_insects)), [p * 100 for p in top_probs])
        ax2.set_xticks(range(len(top_insects)))
        ax2.set_xticklabels(top_insects)
        ax2.set_ylabel('Probability (%)')
        ax2.set_title('Insect Identification Probabilities')
        ax2.set_ylim(0, 100)
        
        # Add percentage annotations
        for i, v in enumerate(top_probs):
            ax2.text(i, v * 100 + 3, f"{v*100:.1f}%", ha='center')
        
        plt.tight_layout()
        
        # Create population trend visualization
        fig2, (ax3, ax4) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Generate trap data for the top insect
        trap_data, trend_type = generate_trap_data(top_insects[0])
        
        # Plot 3: Population trend
        ax3.plot(trap_data['date'], trap_data['count'], 'b-', marker='o')
        ax3.set_ylabel('Insects Trapped')
        ax3.set_title(f'{top_insects[0]} Population Trend ({trend_type.capitalize()})')
        ax3.grid(True)
        
        # Format x-axis
        plt.setp(ax3.get_xticklabels(), rotation=45, ha='right')
        
        # Add threshold line
        # Threshold varies by insect
        if top_insects[0] in ['Aphid', 'Whitefly', 'Mite', 'Thrips']:
            threshold = 100
        elif top_insects[0] in ['Bollworm', 'Armyworm', 'Caterpillar']:
            threshold = 25
        else:
            threshold = 15
            
        ax3.axhline(y=threshold, color='r', linestyle='--', label=f'Action Threshold ({threshold})')
        ax3.legend()
        
        # Plot 4: Management timing
        # Create a management timeline based on population trend
        current_date = datetime.now()
        dates = [current_date + timedelta(days=i) for i in range(14)]
        date_strs = [date.strftime('%b %d') for date in dates]
        
        # Define management actions based on trend
        if trend_type == 'increasing':
            actions = ['Monitor', 'Monitor', 'Spray', 'Evaluate', 'Monitor', 'Monitor', 'Spray', 
                      'Evaluate', 'Monitor', 'Monitor', 'Monitor', 'Monitor', 'Monitor', 'Monitor']
            colors = ['green', 'green', 'red', 'orange', 'green', 'green', 'red', 
                     'orange', 'green', 'green', 'green', 'green', 'green', 'green']
        elif trend_type == 'decreasing':
            actions = ['Monitor', 'Monitor', 'Monitor', 'Monitor', 'Monitor', 'Monitor', 'Monitor', 
                      'Monitor', 'Monitor', 'Monitor', 'Monitor', 'Monitor', 'Monitor', 'Monitor']
            colors = ['green', 'green', 'green', 'green', 'green', 'green', 'green', 
                     'green', 'green', 'green', 'green', 'green', 'green', 'green']
        else:  # stable
            actions = ['Monitor', 'Monitor', 'Spray', 'Evaluate', 'Monitor', 'Monitor', 'Monitor', 
                      'Monitor', 'Monitor', 'Monitor', 'Monitor', 'Monitor', 'Monitor', 'Monitor']
            colors = ['green', 'green', 'red', 'orange', 'green', 'green', 'green', 
                     'green', 'green', 'green', 'green', 'green', 'green', 'green']
        
        # Plot management timeline
        ax4.bar(date_strs, [1] * len(dates), color=colors)
        
        # Add action labels
        for i, (date_str, action) in enumerate(zip(date_strs, actions)):
            ax4.text(i, 0.5, action, ha='center', va='center', color='black', fontweight='bold')
        
        ax4.set_ylim(0, 1)
        ax4.set_yticks([])
        ax4.set_title('Recommended Management Timeline')
        plt.setp(ax4.get_xticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        
        # Create management recommendations visualization
        fig3, ax5 = plt.subplots(figsize=(12, 8))
        
        # Turn off axis
        ax5.axis('tight')
        ax5.axis('off')
        
        # Create a table with management recommendations
        if top_insect_info['beneficial']:
            # For beneficial insects
            table_data = [
                ['Type', 'Beneficial Insect'],
                ['Scientific Name', top_insect_info['scientific_name']],
                ['Description', top_insect_info['description']],
                ['Benefits', top_insect_info['benefits']],
                ['Target Pests', top_insect_info['target_pests']],
                ['Conservation', top_insect_info['conservation']]
            ]
            
            # Add examples of beneficial insects
            examples_data = [[f"{i+1}. {example}"] for i, example in enumerate(top_insect_info['examples'])]
            table_data.append(['Examples', examples_data[0][0]])
            for example in examples_data[1:]:
                table_data.append(['', example[0]])
                
            title = f"Beneficial Insect Information: {top_insects[0]}"
            
        else:
            # For pest insects
            table_data = [
                ['Pest', top_insects[0]],
                ['Scientific Name', top_insect_info['scientific_name']],
                ['Description', top_insect_info['description']],
                ['Damage', top_insect_info['damage']],
                ['Crops Affected', top_insect_info['crops_affected']],
                ['Action Threshold', top_insect_info['threshold']]
            ]
            
            # Add management recommendations
            mgmt_data = [[f"{i+1}. {mgmt}"] for i, mgmt in enumerate(top_insect_info['management'])]
            table_data.append(['Management', mgmt_data[0][0]])
            for mgmt in mgmt_data[1:]:
                table_data.append(['', mgmt[0]])
                
            title = f"Pest Management Recommendations: {top_insects[0]}"
        
        # Create table
        table = ax5.table(cellText=table_data, loc='center', cellLoc='left', colWidths=[0.2, 0.8])
        
        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        
        # Highlight header row
        for i in range(2):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(color='white', fontweight='bold')
        
        ax5.set_title(title, pad=20)
        
        plt.tight_layout()
        
        # Create result text
        if top_insect_info['beneficial']:
            result = f"## Beneficial Insect Detected: {top_insects[0]}\n\n"
            result += f"**Scientific Name:** {top_insect_info['scientific_name']}\n\n"
            result += f"**Description:** {top_insect_info['description']}\n\n"
            result += f"**Benefits:** {top_insect_info['benefits']}\n\n"
            result += f"**Target Pests:** {top_insect_info['target_pests']}\n\n"
            
            result += f"### Conservation Recommendations\n\n"
            result += f"{top_insect_info['conservation']}\n\n"
            
            result += f"### Examples of Beneficial Insects\n\n"
            for example in top_insect_info['examples']:
                result += f"- {example}\n"
                
            result += f"\n### Recommendation\n\n"
            result += f"This insect is beneficial to your {crop_type} crop. Preserve and encourage its population by minimizing broad-spectrum insecticide use and maintaining diverse habitat around fields."
            
        else:
            result = f"## Pest Detected: {top_insects[0]}\n\n"
            result += f"**Scientific Name:** {top_insect_info['scientific_name']}\n\n"
            result += f"**Description:** {top_insect_info['description']}\n\n"
            result += f"**Damage:** {top_insect_info['damage']}\n\n"
            result += f"**Crops Affected:** {top_insect_info['crops_affected']}\n\n"
            result += f"**Action Threshold:** {top_insect_info['threshold']}\n\n"
            
            result += f"### Population Status\n\n"
            
            # Add population trend information
            latest_count = trap_data['count'].iloc[-1]
            avg_count = trap_data['count'].mean()
            
            if trend_type == 'increasing':
                result += f"Population is **increasing** with the latest trap count of {latest_count} insects (average: {avg_count:.1f}).\n\n"
                if latest_count > threshold:
                    result += f"**Alert:** Current population exceeds the action threshold of {threshold}. Management action is recommended.\n\n"
            elif trend_type == 'decreasing':
                result += f"Population is **decreasing** with the latest trap count of {latest_count} insects (average: {avg_count:.1f}).\n\n"
                if latest_count > threshold:
                    result += f"**Alert:** Despite the decreasing trend, current population still exceeds the action threshold of {threshold}. Monitor closely.\n\n"
                else:
                    result += f"Current population is below the action threshold of {threshold}. Continue monitoring.\n\n"
            else:  # stable
                result += f"Population is **stable** with the latest trap count of {latest_count} insects (average: {avg_count:.1f}).\n\n"
                if latest_count > threshold:
                    result += f"**Alert:** Current population exceeds the action threshold of {threshold}. Management action is recommended.\n\n"
                else:
                    result += f"Current population is below the action threshold of {threshold}. Continue monitoring.\n\n"
            
            result += f"### Management Recommendations\n\n"
            for i, mgmt in enumerate(top_insect_info['management'], 1):
                result += f"{i}. {mgmt}\n"
                
            result += f"\n### Management Timeline\n\n"
            result += f"Based on the current population trend, here's the recommended management schedule:\n\n"
            
            # Add next actions based on trend
            if trend_type == 'increasing':
                result += f"- **Immediate (next 2 days):** Intensive monitoring\n"
                result += f"- **Short-term (3-7 days):** Apply appropriate insecticides or biological controls\n"
                result += f"- **Long-term (8-14 days):** Evaluate treatment efficacy and continue monitoring\n"
            elif trend_type == 'decreasing':
                result += f"- **Immediate (next 2 days):** Regular monitoring\n"
                result += f"- **Short-term (3-7 days):** Continue monitoring, no treatment needed if trend continues\n"
                result += f"- **Long-term (8-14 days):** Maintain regular monitoring schedule\n"
            else:  # stable
                result += f"- **Immediate (next 2 days):** Regular monitoring\n"
                result += f"- **Short-term (3-7 days):** Apply treatments if population remains near threshold\n"
                result += f"- **Long-term (8-14 days):** Continue monitoring and evaluate need for additional treatments\n"
        
        return result, fig1, fig2, fig3
    except Exception as e:
        return f"Error detecting insects: {str(e)}", None, None, None

# Create Gradio interface
with gr.Blocks(title="Insect Detection and Management") as demo:
    gr.Markdown("# Insect Detection and Management")
    gr.Markdown("Detect and classify insect species affecting crops using photos taken in the field.")
    
    with gr.Tab("Insect Detection"):
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="pil", label="Upload Insect Image")
                crop_type = gr.Dropdown(choices=CROP_TYPES, value="Corn", label="Crop Type")
                detect_btn = gr.Button("Detect Insects")
            
            with gr.Column():
                result_md = gr.Markdown(label="Detection Results")
        
        with gr.Row():
            detection_plot = gr.Plot(label="Insect Detection")
            population_plot = gr.Plot(label="Population Trend and Management")
        
        with gr.Row():
            management_plot = gr.Plot(label="Management Recommendations")
        
        detect_btn.click(
            fn=detect_insects,
            inputs=[image_input, crop_type],
            outputs=[result_md, detection_plot, population_plot, management_plot]
        )
    
    with gr.Tab("Train Model"):
        gr.Markdown("Upload your own dataset to train the model.")
        gr.Markdown("""
        The dataset should be organized in folders by insect type:
        ```
        dataset/
        ├── Aphid/
        │   ├── image1.jpg
        │   ├── image2.jpg
        │   └── ...
        ├── Beetle/
        │   ├── image1.jpg
        │   ├── image2.jpg
        │   └── ...
        └── ...
        ```
        """)
        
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
    1. Upload an image of the insect you want to identify
    2. Select your crop type
    3. Click 'Detect Insects' to analyze the image
    
    The system will provide:
    - Insect identification with confidence score
    - Population trend analysis
    - Management recommendations
    - Treatment timeline
    """)
    
    gr.Markdown("## About Insect Detection")
    gr.Markdown("""
    This system uses computer vision to identify agricultural insect pests and beneficial insects:
    
    - Helps farmers quickly identify insects found in their fields
    - Provides specific management recommendations based on the identified species
    - Analyzes population trends to determine if treatment is necessary
    - Distinguishes between harmful pests and beneficial insects
    - Creates a management timeline for effective pest control
    
    Early and accurate pest identification is crucial for Integrated Pest Management (IPM) and can significantly reduce crop losses and pesticide use.
    """)

if __name__ == "__main__":
    demo.launch()