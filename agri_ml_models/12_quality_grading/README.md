# Agricultural Product Quality Grading

This application uses computer vision and deep learning to grade agricultural products by quality based on visual characteristics.

## Features

- Grades agricultural products into quality categories (A, B, C, D, Reject)
- Analyzes multiple quality attributes (color, size, shape, defects, etc.)
- Detects and highlights surface defects
- Provides confidence scores for quality classifications
- Uses ResNet50-based CNN for image classification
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

### Quality Grading

1. Upload an image of the agricultural product you want to grade.

2. Select the product type from the available options:
   - Apples
   - Tomatoes
   - Potatoes
   - Grains

3. Click the "Grade Quality" button to analyze the image.

4. The system will provide:
   - Overall quality grade with confidence score
   - Detailed quality attribute ratings
   - Visual feature analysis
   - Defect detection and analysis

### Training Your Own Model

1. Prepare a dataset organized in folders by quality grade:
   ```
   dataset/
   ├── Grade A/
   │   ├── image1.jpg
   │   ├── image2.jpg
   │   └── ...
   ├── Grade B/
   │   ├── image1.jpg
   │   ├── image2.jpg
   │   └── ...
   └── ...
   ```

2. Compress the dataset folder into a zip file.

3. Go to the "Train Model" tab in the interface.

4. Upload your zip file and click "Train Model".

5. The application will train a new model based on your data and save it for future grading.

## Model Details

The application uses a ResNet50-based Convolutional Neural Network with transfer learning, which is well-suited for image classification tasks because:

- It's a deep architecture capable of learning complex visual features
- Transfer learning leverages pre-trained weights from ImageNet
- It can effectively identify subtle visual differences in product quality
- It provides confidence scores for multiple quality grades

## Supported Products and Grading Criteria

### Apples
- **Grade A:** Excellent color, uniform shape, no defects, optimal size
- **Grade B:** Good color, minor shape variations, minimal defects
- **Grade C:** Acceptable color, some shape irregularities, small defects allowed
- **Grade D:** Poor color, irregular shape, noticeable defects
- **Reject:** Unacceptable color, severely misshapen, major defects

### Tomatoes
- **Grade A:** Vibrant red color, firm, uniform shape, no defects
- **Grade B:** Good red color, firm, slight shape variations, minimal defects
- **Grade C:** Acceptable color, moderately firm, some shape irregularities
- **Grade D:** Poor color, soft spots, irregular shape, noticeable defects
- **Reject:** Unacceptable color, too soft/hard, major defects

### Potatoes
- **Grade A:** Clean skin, uniform shape and size, no green spots, no defects
- **Grade B:** Clean skin, minor shape variations, no green spots, minimal defects
- **Grade C:** Acceptable cleanliness, some shape irregularities, small defects allowed
- **Grade D:** Dirty skin, irregular shape, small green spots, noticeable defects
- **Reject:** Very dirty, severely misshapen, large green areas, major defects

### Grains
- **Grade A:** Uniform color and size, <1% impurities, no damage, optimal moisture
- **Grade B:** Good uniformity, <2% impurities, minimal damage, good moisture
- **Grade C:** Acceptable uniformity, <5% impurities, some damage, acceptable moisture
- **Grade D:** Poor uniformity, <10% impurities, noticeable damage, high/low moisture
- **Reject:** Very non-uniform, >10% impurities, significant damage, unacceptable moisture

## Quality Attributes Analyzed

The system analyzes multiple quality attributes depending on the product type:

- **Color:** Assesses color uniformity, intensity, and appropriateness for the product
- **Size:** Evaluates product dimensions relative to standard expectations
- **Shape:** Analyzes product geometry and conformity to expected shapes
- **Defects:** Detects and quantifies surface blemishes, bruises, and other imperfections
- **Uniformity:** Measures consistency across the product
- **Firmness:** Estimates product firmness based on visual cues (for applicable products)
- **Ripeness:** Assesses maturity level based on visual characteristics (for applicable products)

## Defect Detection

The system uses computer vision techniques to identify and highlight various defects:

- Dark spots and bruising
- Green spots on potatoes
- Irregular coloration
- Impurities in grains
- Surface damage

For each detected defect, the system provides:
- Visual highlighting of the defect location
- Defect type classification
- Defect area calculation as a percentage of total surface

## Integration Possibilities

This quality grading system can be integrated with:

- Sorting and packing lines for automated quality control
- Harvest management systems for yield quality assessment
- Inventory management systems for quality-based pricing and allocation
- Mobile applications for in-field quality assessment

## Best Practices for Image Capture

For optimal quality grading:

1. Use well-lit, in-focus images
2. Capture the entire product in the frame
3. Use a neutral background when possible
4. Ensure consistent lighting conditions
5. Position the camera directly above the product
6. Include multiple products in the frame for batch assessment when applicable