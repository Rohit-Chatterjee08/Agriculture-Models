import gradio as gr
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from datetime import datetime, timedelta
import random
from pulp import LpMaximize, LpProblem, LpStatus, lpSum, LpVariable

# Path to save/load the model
DEMAND_MODEL_PATH = "demand_forecast_model.pkl"
SCALER_PATH = "scaler.pkl"

# Sample data for demonstration
sample_data = {
    'product_type': 'Fresh Produce',
    'origin_location': 'California',
    'destination_location': 'New York',
    'distance_km': 4500,
    'transport_mode': 'Truck',
    'temperature_requirement': 4,
    'shelf_life_days': 10,
    'current_inventory': 5000,
    'historical_demand': 4500,
    'season': 'Summer',
    'fuel_price': 1.2,
    'market_price': 2.5
}

# Product types and locations for the interface
PRODUCT_TYPES = ['Fresh Produce', 'Grains', 'Dairy', 'Meat', 'Processed Foods']
LOCATIONS = ['California', 'Texas', 'Florida', 'New York', 'Illinois', 'Washington', 'Colorado']
TRANSPORT_MODES = ['Truck', 'Rail', 'Air', 'Ship']
SEASONS = ['Spring', 'Summer', 'Fall', 'Winter']

# Function to train the demand forecast model
def train_model(data_path):
    try:
        # Load data
        df = pd.read_csv(data_path)
        
        # Assuming the dataset has these columns
        # Adjust according to your actual dataset
        features = [
            'product_type_encoded', 'origin_encoded', 'destination_encoded',
            'distance_km', 'transport_mode_encoded', 'temperature_requirement',
            'shelf_life_days', 'current_inventory', 'historical_demand',
            'season_encoded', 'fuel_price', 'market_price'
        ]
        
        target = 'actual_demand'
        
        # Extract features and target
        X = df[features]
        y = df[target]
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train model
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_scaled, y)
        
        # Save model and scaler
        with open(DEMAND_MODEL_PATH, 'wb') as f:
            pickle.dump(model, f)
        with open(SCALER_PATH, 'wb') as f:
            pickle.dump(scaler, f)
        
        return "Model trained and saved successfully!"
    except Exception as e:
        return f"Error training model: {str(e)}"

# Function to encode categorical variables
def encode_categorical(product_type, origin, destination, transport_mode, season):
    # Simple encoding for demonstration
    product_encoding = {product: i for i, product in enumerate(PRODUCT_TYPES)}
    location_encoding = {location: i for i, location in enumerate(LOCATIONS)}
    transport_encoding = {mode: i for i, mode in enumerate(TRANSPORT_MODES)}
    season_encoding = {season: i for i, season in enumerate(SEASONS)}
    
    return (product_encoding.get(product_type, 0), 
            location_encoding.get(origin, 0),
            location_encoding.get(destination, 0),
            transport_encoding.get(transport_mode, 0),
            season_encoding.get(season, 0))

# Function to calculate transportation costs
def calculate_transport_cost(distance, transport_mode, fuel_price, product_type):
    # Base cost per km by transport mode ($/km/ton)
    base_costs = {
        'Truck': 0.10,
        'Rail': 0.05,
        'Air': 0.50,
        'Ship': 0.02
    }
    
    # Product-specific multipliers
    product_multipliers = {
        'Fresh Produce': 1.2,  # Requires refrigeration
        'Grains': 1.0,
        'Dairy': 1.3,  # Requires strict temperature control
        'Meat': 1.4,   # Requires strict temperature control
        'Processed Foods': 1.1
    }
    
    # Calculate base cost
    base_cost = base_costs.get(transport_mode, 0.10) * distance
    
    # Apply fuel price factor
    fuel_factor = fuel_price / 1.0  # Normalized to a reference price of $1.0
    
    # Apply product-specific multiplier
    product_multiplier = product_multipliers.get(product_type, 1.0)
    
    # Calculate total cost
    total_cost = base_cost * fuel_factor * product_multiplier
    
    return total_cost

# Function to calculate spoilage risk
def calculate_spoilage_risk(shelf_life, transport_time, temperature_requirement, transport_mode):
    # Calculate transport time based on mode and distance
    # This is a simplified calculation
    transport_speeds = {
        'Truck': 60,   # km/h
        'Rail': 40,    # km/h
        'Air': 800,    # km/h
        'Ship': 30     # km/h
    }
    
    # Temperature control quality by transport mode (0-1, higher is better)
    temp_control = {
        'Truck': 0.85,
        'Rail': 0.80,
        'Air': 0.90,
        'Ship': 0.75
    }
    
    # Calculate transport time in days
    speed = transport_speeds.get(transport_mode, 60)
    transport_time_days = transport_time / 24  # Convert hours to days
    
    # Calculate remaining shelf life after transport
    remaining_shelf_life = shelf_life - transport_time_days
    
    # Calculate base spoilage risk
    if remaining_shelf_life <= 0:
        base_risk = 1.0  # 100% spoilage risk
    else:
        base_risk = 1.0 - (remaining_shelf_life / shelf_life)
    
    # Adjust for temperature control
    temp_factor = 1.0
    if temperature_requirement < 5:  # Cold chain required
        temp_factor = 1.0 / temp_control.get(transport_mode, 0.8)
    
    # Calculate final spoilage risk (capped at 100%)
    spoilage_risk = min(1.0, base_risk * temp_factor)
    
    return spoilage_risk * 100  # Convert to percentage

# Function to optimize the supply chain
def optimize_supply_chain(product_type, origin_location, destination_location, distance_km,
                         temperature_requirement, shelf_life_days, current_inventory,
                         historical_demand, season, fuel_price, market_price):
    try:
        # Check if model exists, if not, create a simple one
        if not os.path.exists(DEMAND_MODEL_PATH) or not os.path.exists(SCALER_PATH):
            # Create a simple model for demonstration
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            scaler = StandardScaler()
            
            # Sample training data (simplified for demonstration)
            X_train = np.array([
                # prod, orig, dest, dist, mode, temp, shelf, inv, hist, season, fuel, price
                [0,    0,    3,    4500, 0,    4,    10,   5000, 4500, 1,      1.2,  2.5],  # Fresh Produce, CA to NY, Truck, Summer
                [0,    0,    3,    4500, 1,    4,    10,   5000, 4500, 1,      1.2,  2.5],  # Fresh Produce, CA to NY, Rail, Summer
                [0,    0,    3,    4500, 2,    4,    10,   5000, 4500, 1,      1.2,  2.5],  # Fresh Produce, CA to NY, Air, Summer
                [1,    1,    4,    1800, 0,    20,   60,   8000, 7000, 2,      1.1,  1.8],  # Grains, TX to IL, Truck, Fall
                [2,    2,    0,    3800, 0,    2,    7,    3000, 3200, 0,      1.3,  3.2],  # Dairy, FL to CA, Truck, Spring
            ])
            
            # Target: actual demand
            y_train = np.array([4600, 4550, 4700, 7200, 3100])
            
            # Fit the model
            X_scaled = scaler.fit_transform(X_train)
            model.fit(X_scaled, y_train)
            
            # Save model and scaler
            with open(DEMAND_MODEL_PATH, 'wb') as f:
                pickle.dump(model, f)
            with open(SCALER_PATH, 'wb') as f:
                pickle.dump(scaler, f)
        else:
            # Load model and scaler
            with open(DEMAND_MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
            with open(SCALER_PATH, 'rb') as f:
                scaler = pickle.load(f)
        
        # Encode categorical variables
        product_encoded, origin_encoded, destination_encoded, _, season_encoded = encode_categorical(
            product_type, origin_location, destination_location, 'Truck', season)
        
        # Create transport options
        transport_options = []
        
        for mode in TRANSPORT_MODES:
            # Encode transport mode
            _, _, _, mode_encoded, _ = encode_categorical('', '', '', mode, '')
            
            # Calculate transport time based on mode and distance
            transport_speeds = {
                'Truck': 60,   # km/h
                'Rail': 40,    # km/h
                'Air': 800,    # km/h
                'Ship': 30     # km/h
            }
            speed = transport_speeds.get(mode, 60)
            transport_time = distance_km / speed
            
            # Prepare input data for demand prediction
            input_data = np.array([[
                product_encoded, origin_encoded, destination_encoded,
                distance_km, mode_encoded, temperature_requirement,
                shelf_life_days, current_inventory, historical_demand,
                season_encoded, fuel_price, market_price
            ]])
            
            # Scale input
            input_scaled = scaler.transform(input_data)
            
            # Predict demand
            predicted_demand = model.predict(input_scaled)[0]
            
            # Calculate costs and risks
            transport_cost = calculate_transport_cost(distance_km, mode, fuel_price, product_type)
            spoilage_risk = calculate_spoilage_risk(shelf_life_days, transport_time, temperature_requirement, mode)
            spoilage_cost = (spoilage_risk / 100) * predicted_demand * market_price
            
            # Calculate revenue and profit
            revenue = predicted_demand * market_price
            total_cost = transport_cost + spoilage_cost
            profit = revenue - total_cost
            
            # Add to options
            transport_options.append({
                'mode': mode,
                'transport_time': transport_time,
                'transport_cost': transport_cost,
                'predicted_demand': predicted_demand,
                'spoilage_risk': spoilage_risk,
                'spoilage_cost': spoilage_cost,
                'revenue': revenue,
                'total_cost': total_cost,
                'profit': profit
            })
        
        # Sort options by profit
        transport_options.sort(key=lambda x: x['profit'], reverse=True)
        
        # Find optimal solution
        optimal_mode = transport_options[0]['mode']
        optimal_profit = transport_options[0]['profit']
        optimal_demand = transport_options[0]['predicted_demand']
        
        # Create supply chain network visualization
        fig1, ax1 = plt.subplots(figsize=(10, 8))
        
        # Create a directed graph
        G = nx.DiGraph()
        
        # Add nodes
        G.add_node(origin_location, pos=(0, 0))
        G.add_node(destination_location, pos=(1, 0))
        
        # Add intermediate nodes based on transport mode
        if optimal_mode == 'Truck':
            G.add_node('Distribution Center', pos=(0.5, 0))
            G.add_edge(origin_location, 'Distribution Center', weight=2)
            G.add_edge('Distribution Center', destination_location, weight=2)
        elif optimal_mode == 'Rail':
            G.add_node('Rail Terminal 1', pos=(0.3, 0))
            G.add_node('Rail Terminal 2', pos=(0.7, 0))
            G.add_edge(origin_location, 'Rail Terminal 1', weight=1)
            G.add_edge('Rail Terminal 1', 'Rail Terminal 2', weight=3)
            G.add_edge('Rail Terminal 2', destination_location, weight=1)
        elif optimal_mode == 'Air':
            G.add_node('Airport 1', pos=(0.3, 0.2))
            G.add_node('Airport 2', pos=(0.7, 0.2))
            G.add_edge(origin_location, 'Airport 1', weight=1)
            G.add_edge('Airport 1', 'Airport 2', weight=4)
            G.add_edge('Airport 2', destination_location, weight=1)
        elif optimal_mode == 'Ship':
            G.add_node('Port 1', pos=(0.3, -0.2))
            G.add_node('Port 2', pos=(0.7, -0.2))
            G.add_edge(origin_location, 'Port 1', weight=1)
            G.add_edge('Port 1', 'Port 2', weight=5)
            G.add_edge('Port 2', destination_location, weight=1)
        
        # Get node positions
        pos = nx.get_node_attributes(G, 'pos')
        
        # Draw the graph
        nx.draw(G, pos, with_labels=True, node_size=3000, node_color='skyblue', 
                font_size=10, font_weight='bold', ax=ax1)
        
        # Draw edge weights
        edge_labels = {(u, v): f"{d['weight']}d" for u, v, d in G.edges(data=True)}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax1)
        
        # Add title
        ax1.set_title(f'Optimal Supply Chain: {origin_location} to {destination_location} via {optimal_mode}')
        ax1.axis('off')
        
        # Create comparison visualization
        fig2, (ax2, ax3) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Compare transport options
        modes = [option['mode'] for option in transport_options]
        profits = [option['profit'] for option in transport_options]
        transport_costs = [option['transport_cost'] for option in transport_options]
        spoilage_costs = [option['spoilage_cost'] for option in transport_options]
        
        x = np.arange(len(modes))
        width = 0.35
        
        ax2.bar(x, transport_costs, width, label='Transport Cost')
        ax2.bar(x, spoilage_costs, width, bottom=transport_costs, label='Spoilage Cost')
        
        # Add profit line
        ax2_twin = ax2.twinx()
        ax2_twin.plot(x, profits, 'ro-', label='Profit')
        
        ax2.set_ylabel('Costs ($)')
        ax2_twin.set_ylabel('Profit ($)', color='r')
        ax2.set_title('Cost and Profit Comparison by Transport Mode')
        ax2.set_xticks(x)
        ax2.set_xticklabels(modes)
        ax2.legend(loc='upper left')
        ax2_twin.legend(loc='upper right')
        
        # Plot 2: Time vs. Spoilage Risk
        times = [option['transport_time'] / 24 for option in transport_options]  # Convert to days
        risks = [option['spoilage_risk'] for option in transport_options]
        
        ax3.scatter(times, risks, s=100)
        
        # Add labels to each point
        for i, mode in enumerate(modes):
            ax3.annotate(mode, (times[i], risks[i]), 
                        xytext=(5, 5), textcoords='offset points')
        
        ax3.set_xlabel('Transport Time (days)')
        ax3.set_ylabel('Spoilage Risk (%)')
        ax3.set_title('Transport Time vs. Spoilage Risk')
        ax3.grid(True)
        
        plt.tight_layout()
        
        # Create inventory optimization visualization
        fig3, ax4 = plt.subplots(figsize=(10, 6))
        
        # Generate daily demand pattern for 30 days
        days = np.arange(1, 31)
        
        # Base demand with some weekly seasonality
        base_demand = optimal_demand / 30  # Average daily demand
        weekly_pattern = 0.2 * np.sin(2 * np.pi * days / 7)  # Weekly seasonality
        noise = 0.1 * np.random.randn(30)  # Random noise
        
        daily_demand = base_demand * (1 + weekly_pattern + noise)
        daily_demand = np.maximum(0, daily_demand)  # Ensure non-negative
        
        # Calculate optimal inventory policy
        # Simple EOQ (Economic Order Quantity) model
        holding_cost = 0.02  # $ per unit per day
        order_cost = 100     # $ per order
        
        # EOQ formula: sqrt(2 * D * K / h)
        # where D is annual demand, K is order cost, h is holding cost
        annual_demand = optimal_demand * 12  # Annualized
        eoq = np.sqrt(2 * annual_demand * order_cost / holding_cost)
        
        # Reorder point: average demand during lead time + safety stock
        lead_time = transport_options[0]['transport_time'] / 24  # in days
        safety_stock = 1.5 * base_demand * lead_time  # 1.5x average demand during lead time
        reorder_point = base_demand * lead_time + safety_stock
        
        # Simulate inventory over time
        inventory = [current_inventory]
        orders = [0]
        
        for i in range(1, 30):
            # Decrease inventory by demand
            inv_after_demand = max(0, inventory[i-1] - daily_demand[i-1])
            
            # Check if we need to place an order
            if inv_after_demand <= reorder_point and orders[i-1] == 0:
                # Place an order
                orders.append(eoq)
                # Order arrives after lead time
                if i + int(lead_time) < 30:
                    inventory.append(inv_after_demand)
                else:
                    # Order arrives beyond simulation period
                    inventory.append(inv_after_demand)
            else:
                # No new order
                orders.append(0)
                
                # Check if any previous order arrives today
                order_arrival = 0
                for j in range(max(0, i - int(lead_time)), i):
                    if j >= 0 and orders[j] > 0:
                        order_arrival += orders[j]
                        orders[j] = 0  # Mark as delivered
                
                inventory.append(inv_after_demand + order_arrival)
        
        # Plot inventory over time
        ax4.plot(days, inventory[:-1], 'b-', label='Inventory Level')
        ax4.axhline(y=reorder_point, color='r', linestyle='--', label='Reorder Point')
        ax4.axhline(y=safety_stock, color='g', linestyle='--', label='Safety Stock')
        
        # Plot demand
        ax4_twin = ax4.twinx()
        ax4_twin.plot(days, daily_demand, 'k:', label='Daily Demand')
        
        # Mark order points
        order_days = [i for i, o in enumerate(orders) if o > 0]
        ax4.plot(order_days, [inventory[i] for i in order_days], 'ro', label='Order Placed')
        
        ax4.set_xlabel('Day')
        ax4.set_ylabel('Inventory Level')
        ax4_twin.set_ylabel('Daily Demand')
        ax4.set_title('Optimal Inventory Management Policy')
        ax4.legend(loc='upper left')
        ax4_twin.legend(loc='upper right')
        ax4.grid(True)
        
        plt.tight_layout()
        
        # Create result text
        result = f"## Supply Chain Optimization for {product_type}\n\n"
        result += f"**Route:** {origin_location} to {destination_location} ({distance_km} km)\n\n"
        
        result += f"### Optimal Transport Solution\n\n"
        result += f"**Recommended transport mode:** {optimal_mode}\n"
        result += f"**Estimated transport time:** {transport_options[0]['transport_time']:.1f} hours ({transport_options[0]['transport_time']/24:.1f} days)\n"
        result += f"**Predicted demand:** {optimal_demand:.0f} units\n"
        result += f"**Spoilage risk:** {transport_options[0]['spoilage_risk']:.1f}%\n\n"
        
        result += f"### Financial Analysis\n\n"
        result += f"**Transport cost:** ${transport_options[0]['transport_cost']:.2f}\n"
        result += f"**Spoilage cost:** ${transport_options[0]['spoilage_cost']:.2f}\n"
        result += f"**Total cost:** ${transport_options[0]['total_cost']:.2f}\n"
        result += f"**Revenue:** ${transport_options[0]['revenue']:.2f}\n"
        result += f"**Profit:** ${optimal_profit:.2f}\n\n"
        
        result += f"### Inventory Management\n\n"
        result += f"**Economic Order Quantity (EOQ):** {eoq:.0f} units\n"
        result += f"**Reorder point:** {reorder_point:.0f} units\n"
        result += f"**Safety stock:** {safety_stock:.0f} units\n"
        result += f"**Lead time:** {lead_time:.1f} days\n\n"
        
        result += f"### Transport Mode Comparison\n\n"
        result += "| Mode | Time (days) | Cost ($) | Spoilage Risk (%) | Profit ($) |\n"
        result += "|------|------------|----------|-------------------|------------|\n"
        
        for option in transport_options:
            result += f"| {option['mode']} | {option['transport_time']/24:.1f} | {option['transport_cost']:.2f} | {option['spoilage_risk']:.1f} | {option['profit']:.2f} |\n"
        
        result += f"\n### Recommendations\n\n"
        
        # Add specific recommendations
        if transport_options[0]['spoilage_risk'] > 15:
            result += "- **High spoilage risk detected.** Consider improving packaging or temperature control.\n"
        
        if shelf_life_days < transport_options[0]['transport_time'] / 12:  # If shelf life is less than 2x transport time
            result += "- **Product shelf life is critical.** Expedited shipping recommended.\n"
        
        if current_inventory < optimal_demand:
            result += f"- **Inventory may be insufficient.** Consider increasing by at least {optimal_demand - current_inventory:.0f} units.\n"
        
        # Add seasonal recommendation
        if season == 'Summer' and temperature_requirement < 10:
            result += "- **Summer transport of temperature-sensitive goods.** Ensure adequate refrigeration capacity.\n"
        
        return result, fig1, fig2, fig3
    except Exception as e:
        return f"Error optimizing supply chain: {str(e)}", None, None, None

# Create Gradio interface
with gr.Blocks(title="Supply Chain Optimization") as demo:
    gr.Markdown("# Supply Chain Optimization")
    gr.Markdown("Optimize supply chain routes and schedules for agricultural produce based on predicted demand and logistics data.")
    
    with gr.Tab("Supply Chain Optimizer"):
        with gr.Row():
            with gr.Column():
                product_type = gr.Dropdown(choices=PRODUCT_TYPES, value=sample_data['product_type'], 
                                          label="Product Type")
                origin_location = gr.Dropdown(choices=LOCATIONS, value=sample_data['origin_location'], 
                                             label="Origin Location")
                destination_location = gr.Dropdown(choices=LOCATIONS, value=sample_data['destination_location'], 
                                                 label="Destination Location")
                distance_km = gr.Slider(minimum=100, maximum=10000, value=sample_data['distance_km'], 
                                       label="Distance (km)")
                transport_mode = gr.Dropdown(choices=TRANSPORT_MODES, value=sample_data['transport_mode'], 
                                           label="Current Transport Mode")
                temperature_requirement = gr.Slider(minimum=-20, maximum=30, value=sample_data['temperature_requirement'], 
                                                  label="Temperature Requirement (°C)")
            
            with gr.Column():
                shelf_life_days = gr.Slider(minimum=1, maximum=90, value=sample_data['shelf_life_days'], 
                                           label="Product Shelf Life (days)")
                current_inventory = gr.Slider(minimum=0, maximum=20000, value=sample_data['current_inventory'], 
                                            label="Current Inventory (units)")
                historical_demand = gr.Slider(minimum=0, maximum=20000, value=sample_data['historical_demand'], 
                                            label="Historical Monthly Demand (units)")
                season = gr.Dropdown(choices=SEASONS, value=sample_data['season'], 
                                    label="Current Season")
                fuel_price = gr.Slider(minimum=0.5, maximum=2.5, step=0.1, value=sample_data['fuel_price'], 
                                      label="Fuel Price ($/liter)")
                market_price = gr.Slider(minimum=0.1, maximum=10.0, step=0.1, value=sample_data['market_price'], 
                                        label="Product Market Price ($/unit)")
        
        optimize_btn = gr.Button("Optimize Supply Chain")
        
        with gr.Row():
            result_md = gr.Markdown(label="Optimization Results")
        
        with gr.Row():
            network_plot = gr.Plot(label="Supply Chain Network")
            comparison_plot = gr.Plot(label="Transport Mode Comparison")
        
        with gr.Row():
            inventory_plot = gr.Plot(label="Inventory Management")
        
        optimize_btn.click(
            fn=optimize_supply_chain,
            inputs=[
                product_type, origin_location, destination_location, distance_km,
                temperature_requirement, shelf_life_days, current_inventory,
                historical_demand, season, fuel_price, market_price
            ],
            outputs=[result_md, network_plot, comparison_plot, inventory_plot]
        )
    
    with gr.Tab("Train Model"):
        gr.Markdown("Upload your own dataset to train the demand forecasting model.")
        gr.Markdown("""
        The dataset should have columns:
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
        """)
        
        data_file = gr.File(label="Upload CSV Dataset")
        train_btn = gr.Button("Train Model")
        train_result = gr.Textbox(label="Training Result")
        
        train_btn.click(
            fn=train_model,
            inputs=data_file,
            outputs=train_result
        )
    
    gr.Markdown("## How to Use")
    gr.Markdown("""
    1. Enter your supply chain parameters:
       - Product information (type, shelf life, temperature requirements)
       - Locations and distance
       - Current inventory and historical demand
       - Market conditions (season, fuel price, market price)
       
    2. Click 'Optimize Supply Chain' to get recommendations
    
    3. The system will provide:
       - Optimal transport mode selection
       - Cost and profit analysis
       - Spoilage risk assessment
       - Inventory management recommendations
       - Visual supply chain network map
    """)
    
    gr.Markdown("## About Supply Chain Optimization")
    gr.Markdown("""
    Agricultural supply chain optimization balances multiple factors:
    
    - Transport costs and times
    - Product shelf life and spoilage risk
    - Demand forecasting
    - Inventory management
    - Seasonal variations
    
    This tool helps agricultural businesses make data-driven decisions to maximize profit while ensuring product quality and timely delivery.
    """)

if __name__ == "__main__":
    demo.launch()