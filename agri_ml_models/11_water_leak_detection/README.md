# Water Leak Detection for Irrigation Systems

This application uses machine learning anomaly detection to identify leaks in irrigation systems by analyzing real-time water flow sensor data.

## Features

- Detects sudden, gradual, and intermittent leaks in irrigation systems
- Analyzes flow rate, pressure, temperature, and humidity patterns
- Visualizes time series data and anomaly scores
- Provides leak localization on system layout
- Estimates water loss and economic impact
- Uses Isolation Forest for anomaly detection and LSTM for flow forecasting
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

### Leak Detection

1. Select the monitoring period (days of data to analyze).

2. For demonstration purposes, select a simulation scenario:
   - **No Leak:** Normal irrigation system operation
   - **Sudden Leak:** Simulates a major pipe burst
   - **Gradual Leak:** Simulates a slowly developing leak
   - **Night Leak:** Simulates a leak that only occurs during night hours

3. Click the "Detect Leaks" button to analyze the system.

4. The system will provide:
   - Leak detection results and characteristics
   - Time series analysis of flow and pressure
   - Pattern analysis showing normal vs. anomalous behavior
   - System layout with potential leak locations
   - Estimated water loss and economic impact

### Training Your Own Model

1. Prepare a CSV dataset with the following columns:
   - timestamp
   - flow_rate
   - pressure
   - temperature
   - humidity

2. Go to the "Train Model" tab in the interface.

3. Upload your CSV file and click "Train Model".

4. The application will train new models based on your data and save them for future leak detection.

## Model Details

The application uses two machine learning models:

1. **Anomaly Detection Model (Isolation Forest):**
   - Identifies unusual patterns in flow and pressure data
   - Detects outliers that may indicate leaks
   - Scores anomalies based on their deviation from normal patterns
   - Works well with limited training data

2. **Flow Forecasting Model (LSTM Neural Network):**
   - Predicts expected flow rates based on historical patterns
   - Helps distinguish between normal variations and actual leaks
   - Captures temporal dependencies in time series data
   - Enables early detection of developing issues

## Leak Types and Characteristics

The system can detect different types of leaks:

- **Sudden Leaks:**
  - Characterized by a sharp increase in flow rate and decrease in pressure
  - Often caused by pipe bursts or major joint failures
  - Require immediate attention to prevent water waste and damage

- **Gradual Leaks:**
  - Show a slow, progressive increase in flow rate and decrease in pressure
  - Often caused by pipe cracks, seal deterioration, or small punctures
  - May go unnoticed without monitoring but can cause significant water loss over time

- **Intermittent Leaks:**
  - Occur only under certain conditions (e.g., night hours, high pressure)
  - Often caused by pressure-induced failures or timer malfunctions
  - Difficult to detect with manual inspection

## Analysis Methods

The application uses several analytical approaches:

- **Time Series Analysis:** Monitors flow rate and pressure over time to detect anomalies
- **Pattern Analysis:** Examines daily patterns and flow-pressure relationships
- **Correlation Analysis:** Measures changes in the correlation between flow and pressure
- **Spatial Analysis:** Helps localize leaks within the irrigation system

## Benefits of Early Leak Detection

- **Water Conservation:** Reduces water waste in agricultural operations
- **Cost Savings:** Minimizes water and energy costs
- **Crop Protection:** Ensures proper irrigation coverage for optimal crop growth
- **Infrastructure Preservation:** Prevents damage to irrigation infrastructure
- **Sustainability:** Promotes responsible water management

## Integration Possibilities

This leak detection system can be integrated with:

- Irrigation controllers and automation systems
- Farm management software
- Water usage monitoring and reporting tools
- Maintenance scheduling systems
- Mobile alerts for immediate notification

## Sample Data

The application generates sample time-series data to demonstrate its functionality. For real-world use, connect the system to actual flow sensors, pressure gauges, and environmental monitors in your irrigation system.