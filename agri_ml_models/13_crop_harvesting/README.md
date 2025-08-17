# Crop Harvesting Optimization

This application uses machine learning and optimization algorithms to determine the optimal harvesting times for crops based on weather predictions, crop maturity indices, and market demand.

## Features

- Determines optimal harvest start date and duration
- Analyzes crop maturity and moisture progression
- Forecasts market prices and revenue potential
- Assesses weather risks and quality factors
- Optimizes resource allocation (equipment, labor, storage)
- Uses Random Forest models for maturity and price prediction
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

### Harvest Optimization

1. Enter your crop and field information:
   - **Crop details:** Crop type, planting date, field size, expected yield
   - **Current conditions:** Moisture content, maturity index
   - **External factors:** Weather forecast, market trend
   - **Available resources:** Storage capacity, equipment capacity, labor availability

2. Click the "Optimize Harvest Schedule" button to get recommendations.

3. The system will provide:
   - Optimal harvest start date and duration
   - Economic analysis and resource requirements
   - Visualizations of crop maturity, quality factors, and logistics
   - Specific recommendations based on your situation

### Training Your Own Models

1. Prepare a CSV dataset with the following columns:

   **Maturity Model:**
   - crop_type_encoded
   - days_since_planting
   - gdd_accumulated
   - rainfall_accumulated
   - temperature_avg
   - moisture_content
   - maturity_index (target)
   
   **Price Model:**
   - crop_type_encoded
   - month
   - year
   - local_supply
   - global_supply
   - demand_index
   - previous_price
   - market_price (target)

2. Go to the "Train Model" tab in the interface.

3. Upload your CSV file and click "Train Models".

4. The application will train new models based on your data and save them for future optimizations.

## Model Details

The application uses two main predictive models:

1. **Crop Maturity Model:**
   - Predicts how crop maturity and moisture content will progress over time
   - Accounts for crop type, days since planting, and weather conditions
   - Helps determine when the crop will reach optimal harvest conditions

2. **Market Price Model:**
   - Forecasts how crop prices will change in the coming days
   - Considers market trends, supply/demand factors, and seasonal patterns
   - Helps identify the most profitable harvest window

These models feed into an optimization algorithm that balances multiple factors to determine the best harvest timing.

## Optimization Factors

The system balances multiple factors in its optimization:

- **Crop Maturity:** Optimal maturity levels vary by crop (typically 95-100%)
- **Moisture Content:** Optimal moisture levels vary by crop (typically 13-15% for grains)
- **Quality Factors:** Combination of maturity, moisture, and other crop-specific attributes
- **Weather Risk:** Increasing risk for operations scheduled further in the future
- **Market Prices:** Projected price trends and optimal selling windows
- **Resource Constraints:** Equipment capacity, labor availability, and storage limitations
- **Logistics:** Scheduling of harvest operations, transport, drying, and storage

## Supported Crops

The system provides harvest optimization for five major crops:
- Wheat
- Corn
- Soybean
- Rice
- Barley

Each crop has specific maturity patterns, moisture requirements, and market characteristics that are factored into the optimization.

## Weather Considerations

The system accounts for different weather forecasts:
- Clear
- Scattered Showers
- Rain
- Heavy Rain
- Storm

Weather affects multiple aspects of the optimization:
- Crop maturity progression
- Moisture content changes
- Harvest operation feasibility
- Quality risks
- Drying requirements

## Economic Analysis

The optimization includes comprehensive economic analysis:
- Yield estimation based on quality factors
- Market price forecasting
- Revenue projection
- Risk-adjusted revenue calculation
- Resource requirement costing
- Storage capacity planning

## Integration Possibilities

This harvest optimization system can be integrated with:
- Weather forecast APIs for real-time updates
- Farm management software for resource planning
- Equipment scheduling systems
- Grain market information services
- Storage management systems

## Sample Data

The application comes with sample values to demonstrate its functionality. For real-world use, replace these with actual data from your agricultural operation.