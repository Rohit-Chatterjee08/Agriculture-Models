# Insect Detection and Management

This application uses computer vision and deep learning to detect and classify agricultural insect pests and beneficial insects from field images, providing management recommendations based on identification.

## Features

- Identifies agricultural insect pests and beneficial insects
- Analyzes population trends based on trap data
- Provides specific management recommendations
- Creates treatment timelines based on population trends
- Distinguishes between harmful pests and beneficial insects
- Uses MobileNetV2-based CNN for image classification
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

### Insect Detection

1. Upload an image of the insect you want to identify.

2. Select your crop type from the dropdown menu.

3. Click the "Detect Insects" button to analyze the image.

4. The system will provide:
   - Insect identification with confidence score
   - Population trend analysis
   - Management recommendations
   - Treatment timeline

### Training Your Own Model

1. Prepare a dataset organized in folders by insect type:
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

2. Compress the dataset folder into a zip file.

3. Go to the "Train Model" tab in the interface.

4. Upload your zip file and click "Train Model".

5. The application will train a new model based on your data and save it for future detections.

## Model Details

The application uses a MobileNetV2-based Convolutional Neural Network with transfer learning, which is well-suited for insect classification because:

- It's optimized for mobile and edge devices, making it suitable for field use
- Transfer learning leverages pre-trained weights from ImageNet
- It can effectively identify subtle visual differences between insect species
- It provides confidence scores for multiple possible identifications

## Supported Insects

The system can identify 13 types of insects commonly found in agricultural settings:

### Pest Insects
- Aphid
- Armyworm
- Beetle
- Bollworm
- Caterpillar
- Grasshopper
- Leafhopper
- Mite
- Stink Bug
- Thrips
- Weevil
- Whitefly

### Beneficial Insects
- Various beneficial species (ladybugs, lacewings, parasitic wasps, etc.)

## Crop-Specific Analysis

The system provides crop-specific pest information for:
- Corn
- Wheat
- Soybean
- Cotton
- Rice
- Potato
- Tomato
- Apple
- Citrus

For each crop, the system identifies the most common pests and provides targeted management recommendations.

## Population Trend Analysis

The application analyzes insect population trends based on trap data to:
- Determine if populations are increasing, decreasing, or stable
- Compare current populations to action thresholds
- Provide timing recommendations for management actions
- Create a 14-day management timeline

## Management Recommendations

For each identified pest, the system provides:
- Detailed information about the pest (scientific name, description, damage)
- Specific management recommendations
- Action thresholds for treatment decisions
- Treatment timeline based on population trends
- Information on crops affected

For beneficial insects, the system provides:
- Information about their benefits
- Conservation recommendations
- Target pests they help control
- Examples of similar beneficial insects

## Best Practices for Insect Photography

For optimal insect identification:

1. Take clear, well-focused close-up images
2. Include size reference when possible (coin, ruler)
3. Capture multiple angles if possible
4. Ensure good lighting to show details
5. Try to photograph the insect against a plain background
6. Include damage symptoms if visible

## Integration with IPM

This insect detection system supports Integrated Pest Management (IPM) by:
- Providing accurate pest identification
- Comparing populations to established action thresholds
- Recommending appropriate management strategies
- Identifying and preserving beneficial insects
- Creating targeted treatment plans