# Weed Detection System

This application uses deep learning object detection to identify and classify weeds in crop fields, assisting with precision agriculture and automated weeding.

## Features

- Detects and classifies weeds in field images
- Distinguishes between crops and weeds
- Provides weed infestation level assessment
- Offers management recommendations based on weed presence
- Uses MobileNetV2-based object detection model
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

### Weed Detection

1. Upload a clear image of a crop field
2. Click the "Detect Weeds" button
3. View the detection results, including:
   - Visual identification of crops and weeds with bounding boxes
   - Count of weeds and crops detected
   - Weed infestation level as a percentage
   - Management recommendations based on infestation level

### Training Your Own Model

1. Prepare a dataset with annotated images following this structure:
   ```
   dataset/
   ├── images/
   │   ├── field1.jpg
   │   ├── field2.jpg
   │   └── ...
   └── annotations/
       ├── field1.xml
       ├── field2.xml
       └── ...
   ```

2. Compress the dataset folder into a zip file

3. Go to the "Train Model" tab in the interface

4. Upload your zip file and click "Train Model"

5. The application will train a new model based on your data and save it for future detections

> **Note**: Training an object detection model requires significant computational resources and time. For best results, consider using a machine with GPU support.

## Model Details

The application uses a MobileNetV2-based object detection model, which is well-suited for this task because:

- It can detect multiple objects in a single image
- It provides both location (bounding box) and classification information
- It's optimized for mobile and edge devices, making it suitable for field deployment
- It can be integrated with automated weeding robots or drones

## Weed Management Recommendations

The application provides recommendations based on the detected weed infestation level:

- **Low infestation (<10%)**: Spot treatment recommended to target specific weed patches while minimizing herbicide use.

- **Moderate infestation (10-30%)**: Targeted herbicide application advised, focusing on areas with higher weed density.

- **High infestation (>30%)**: Comprehensive weed management strategy recommended, which may include pre-emergent herbicides, mechanical cultivation, and post-emergent treatments.

## Best Practices for Field Image Capture

For optimal weed detection:

1. Take images during daylight hours with good lighting conditions
2. Ensure the camera is positioned to capture a representative area of the field
3. Images taken from drones or elevated positions work best for larger areas
4. For large fields, analyze multiple sections separately
5. Maintain consistent height and angle when capturing images
6. Avoid shadows or glare that might obscure plants

## Integration Possibilities

This weed detection system can be integrated with:

- Automated weeding robots for precision weed removal
- Variable-rate sprayers for targeted herbicide application
- Farm management systems for documentation and planning
- Drone monitoring systems for large-scale field assessment

## Limitations

The demonstration model has several limitations:

- It uses simulated detections for demonstration purposes
- A production system would require extensive training on region-specific weed species
- Performance may vary based on growth stage, lighting conditions, and weed species
- The model should be periodically retrained with new data to maintain accuracy