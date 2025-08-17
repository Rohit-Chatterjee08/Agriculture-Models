# Plant Disease and Pest Detection

This application uses deep learning (Convolutional Neural Networks) to detect and classify plant diseases and pest infestations from leaf images.

## Features

- Detects plant diseases from leaf images
- Provides confidence scores for multiple possible diseases
- Offers treatment recommendations for identified diseases
- Uses MobileNetV2-based CNN with transfer learning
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

### Disease Detection

1. Upload a clear image of a plant leaf showing symptoms
2. Click the "Detect Disease" button
3. View the detection results, including:
   - Top disease prediction with confidence score
   - Alternative possibilities
   - Visual chart of prediction probabilities
   - Treatment recommendations for the identified disease

### Training Your Own Model

1. Prepare a dataset with the following structure:
   ```
   dataset/
   ├── disease_class_1/
   │   ├── image1.jpg
   │   ├── image2.jpg
   │   └── ...
   ├── disease_class_2/
   │   ├── image1.jpg
   │   ├── image2.jpg
   │   └── ...
   └── ...
   ```

2. Compress the dataset folder into a zip file

3. Go to the "Train Model" tab in the interface

4. Upload your zip file and click "Train Model"

5. The application will train a new model based on your data and save it for future detections

> **Note**: Training a full CNN model requires significant computational resources and time. For best results, consider using a machine with GPU support.

## Model Details

The application uses a MobileNetV2-based Convolutional Neural Network with transfer learning, which is well-suited for image classification tasks because:

- It's optimized for mobile and edge devices
- It provides high accuracy with relatively low computational requirements
- Transfer learning allows it to leverage pre-trained weights from ImageNet
- It can effectively identify visual patterns associated with plant diseases

## Supported Diseases

The model can detect various diseases across different plants, including:

- Apple: Apple scab, Black rot, Cedar apple rust
- Corn (Maize): Gray leaf spot, Common rust, Northern Leaf Blight
- Potato: Early blight, Late blight
- Tomato: Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot, Spider mites, Target spot, Yellow leaf curl virus, Mosaic virus

The model can also identify healthy plants for each of these species.

## Best Practices for Image Capture

For optimal disease detection:

1. Use well-lit, in-focus images
2. Capture the affected area clearly
3. Include some healthy tissue for comparison
4. Take photos during daylight hours
5. Avoid shadows or glare on the leaf surface
6. Include multiple leaves if the symptoms vary

## Treatment Recommendations

The application provides basic treatment recommendations for common plant diseases, including:

- Immediate actions to take
- Preventive measures for future protection
- Cultural practices to reduce disease pressure
- Chemical control options when necessary

For specific or severe cases, always consult with a local agricultural extension service or plant pathologist.