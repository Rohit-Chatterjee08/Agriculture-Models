# Supply Chain Optimization

This application uses machine learning and operations research techniques to optimize agricultural supply chains based on predicted demand, logistics constraints, and product characteristics.

## Features

- Optimizes transport mode selection for agricultural products
- Forecasts demand using Random Forest Regression
- Calculates spoilage risk based on product characteristics and transport conditions
- Provides inventory management recommendations
- Visualizes supply chain networks and transport comparisons
- Uses a combination of machine learning and linear programming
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

### Supply Chain Optimization

1. Enter your supply chain parameters:
   - **Product information:** Type, shelf life, temperature requirements
   - **Logistics information:** Origin, destination, distance
   - **Inventory information:** Current inventory, historical demand
   - **Market conditions:** Season, fuel price, market price

2. Click the "Optimize Supply Chain" button to get recommendations.

3. The system will provide:
   - Optimal transport mode selection
   - Cost and profit analysis
   - Spoilage risk assessment
   - Inventory management recommendations
   - Visual supply chain network map
   - Transport mode comparison

### Training Your Own Model

1. Prepare a CSV dataset with the following columns:
   - product_type_encoded
   - origin_encoded
   - destination_encoded
   - distance_km
   - transport_mode_encoded
   - temperature_requirement
   - shelf_life_days
   - current_inventory
   - historical_demand
   - season_encoded
   - fuel_price
   - market_price
   - actual_demand (target variable)

2. Go to the "Train Model" tab in the interface.

3. Upload your CSV file and click "Train Model".

4. The application will train a new demand forecasting model based on your data and save it for future optimizations.

## Model Details

The application uses two main analytical components:

1. **Demand Forecasting Model:**
   - Random Forest Regressor to predict demand based on product, route, and market factors
   - Accounts for seasonal variations and historical patterns
   - Provides the foundation for revenue projections

2. **Optimization Engine:**
   - Evaluates multiple transport modes based on cost, time, and spoilage risk
   - Calculates optimal inventory policies using Economic Order Quantity (EOQ) model
   - Balances transport costs against spoilage risks
   - Maximizes overall profit while meeting constraints

## Supported Products and Transport Modes

### Product Types
- Fresh Produce (fruits, vegetables)
- Grains (wheat, corn, rice)
- Dairy (milk, cheese)
- Meat (beef, poultry)
- Processed Foods

### Transport Modes
- Truck
- Rail
- Air
- Ship

Each transport mode has different characteristics in terms of:
- Speed and transit time
- Cost structure
- Temperature control capabilities
- Reliability and flexibility

## Key Factors Analyzed

The optimization considers multiple factors:

- **Transport costs:** Base costs by mode, distance, and fuel prices
- **Product characteristics:** Shelf life, temperature requirements
- **Spoilage risk:** Based on transit time, temperature control, and product shelf life
- **Demand patterns:** Historical demand, seasonality
- **Inventory management:** Order quantities, reorder points, safety stock
- **Market conditions:** Product prices, seasonal variations

## Integration Possibilities

This supply chain optimization system can be integrated with:

- Warehouse management systems
- Fleet management software
- Demand forecasting tools
- ERP systems
- Real-time tracking and monitoring solutions

## Sample Data

The application comes with sample values to demonstrate its functionality. For real-world use, replace these with actual data from your agricultural supply chain operations.