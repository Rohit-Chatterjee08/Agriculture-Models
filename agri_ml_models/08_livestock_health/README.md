# Livestock Health Monitoring

This application uses deep learning to monitor livestock health and detect abnormal behavior using time-series data from animal monitoring sensors.

## Features

- Monitors key behavioral and physiological parameters
- Detects abnormal feeding and movement patterns
- Provides real-time health status assessments
- Visualizes time-series data for behavioral analysis
- Uses LSTM (Long Short-Term Memory) neural networks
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

### Health Monitoring

1. Enter the Animal ID to monitor.

2. For demonstration purposes, select a simulation mode:
   - **Normal:** Simulates a healthy animal
   - **Abnormal Feeding:** Simulates an animal with feeding issues
   - **Abnormal Movement:** Simulates an animal with mobility issues

3. Click the "Monitor Health" button to analyze the animal's behavior.

4. The system will provide:
   - Health status assessment with confidence scores
   - Time series visualization of behavioral data
   - Specific recommendations based on detected issues
   - Comparison of recent behavior to previous periods

### Training Your Own Model

1. Prepare a CSV dataset with the following columns:
   - timestamp
   - animal_id
   - activity_level
   - feeding_time
   - water_consumption
   - rumination_time
   - temperature
   - normal (binary target)
   - abnormal_feeding (binary target)
   - abnormal_movement (binary target)

2. Go to the "Train Model" tab in the interface.

3. Upload your CSV file and click "Train Model".

4. The application will train a new model based on your data and save it for future monitoring.

## Model Details

The application uses a Long Short-Term Memory (LSTM) neural network, which is well-suited for this type of time-series analysis because:

- It can capture temporal dependencies and patterns in sequential data
- It remembers information over extended time periods
- It can detect subtle changes in behavior that develop over time
- It's robust to noise in sensor data

The model analyzes 24-hour sequences of behavioral data to predict the current health status of the animal.

## Monitored Parameters

The system tracks five key parameters:

1. **Activity Level:** Overall movement and activity (0-100 scale)
2. **Feeding Time:** Hours spent feeding per day
3. **Water Consumption:** Liters of water consumed per day
4. **Rumination Time:** Hours spent ruminating per day
5. **Temperature:** Body temperature in degrees Celsius

## Health Conditions

The model can detect three health states:

1. **Normal:** The animal is exhibiting typical behavioral patterns
2. **Abnormal Feeding:** The animal shows atypical feeding behavior, which may indicate digestive issues, illness, or stress
3. **Abnormal Movement:** The animal shows atypical movement patterns, which may indicate lameness, injury, or other mobility issues

## Integration Possibilities

In a production environment, this system could be integrated with:

- RFID ear tags or collar-mounted sensors
- Automated feeding systems
- Water consumption monitors
- Temperature monitoring implants
- Farm management software
- Veterinary alert systems

## Limitations and Considerations

- The demonstration uses simulated data; real-world implementation requires actual sensor data
- Individual animal baselines should be established for more accurate anomaly detection
- Environmental factors (weather, housing changes) should be considered when interpreting results
- The system is designed to support, not replace, regular veterinary care and human observation

## Sample Data

The application generates sample time-series data to demonstrate its functionality. For real-world use, connect the system to actual livestock monitoring sensors.