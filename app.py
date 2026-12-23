import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import folium
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.api import ExponentialSmoothing, Holt
import shap
import streamlit as st
import streamlit.components.v1 as components
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid")

# --- Streamlit App Setup ---
st.set_page_config(
    page_title="Scrapyard Profitability Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.title("Scrapyard Profitability & Forecasting Dashboard 💰📈")
st.markdown("This dashboard provides a comprehensive analysis of scrapyard operations, including profitability insights, predictive modeling, time-series forecasting, and geospatial visualization.")

# The data is structured as a list of dictionaries.
data = [
    {'Date': '2023-01-05', 'Vehicle Make & Model': 'Maruti Suzuki Alto', 'Vehicle Year': 2008, 'Material/Part Type': 'Steel Body', 'Buying Price': 18000, 'Selling Price': 20000, 'Weight (kg)': 500, 'Condition': 'Poor', 'Location': 'Mayapuri', 'Lat': 28.6437, 'Lon': 77.1065, 'Sourcing Cost': 500, 'Customer Type': 'Reseller'},
    {'Date': '2023-01-05', 'Vehicle Make & Model': 'Maruti Suzuki Alto', 'Vehicle Year': 2008, 'Material/Part Type': 'Engine', 'Buying Price': 0, 'Selling Price': 10000, 'Weight (kg)': 90, 'Condition': 'Poor', 'Location': 'Mayapuri', 'Lat': 28.6437, 'Lon': 77.1065, 'Sourcing Cost': 0, 'Customer Type': 'Reseller'},
    {'Date': '2023-01-05', 'Vehicle Make & Model': 'Maruti Suzuki Alto', 'Vehicle Year': 2008, 'Material/Part Type': 'Catalytic Converter', 'Buying Price': 0, 'Selling Price': 3500, 'Weight (kg)': 2, 'Condition': 'Poor', 'Location': 'Mayapuri', 'Lat': 28.6437, 'Lon': 77.1065, 'Sourcing Cost': 0, 'Customer Type': 'Reseller'},
    {'Date': '2023-02-15', 'Vehicle Make & Model': 'Honda City', 'Vehicle Year': 2006, 'Material/Part Type': 'Engine', 'Buying Price': 28000, 'Selling Price': 30000, 'Weight (kg)': 120, 'Condition': 'Fair', 'Location': 'Noida', 'Lat': 28.5355, 'Lon': 77.3910, 'Sourcing Cost': 700, 'Customer Type': 'Industrial'},
    {'Date': '2023-02-15', 'Vehicle Make & Model': 'Honda City', 'Vehicle Year': 2006, 'Material/Part Type': 'Aluminum Rims', 'Buying Price': 0, 'Selling Price': 5000, 'Weight (kg)': 50, 'Condition': 'Fair', 'Location': 'Noida', 'Lat': 28.5355, 'Lon': 77.3910, 'Sourcing Cost': 0, 'Customer Type': 'Industrial'},
    {'Date': '2023-03-10', 'Vehicle Make & Model': 'Hyundai Santro', 'Vehicle Year': 2005, 'Material/Part Type': 'Steel Body', 'Buying Price': 16000, 'Selling Price': 18000, 'Weight (kg)': 450, 'Condition': 'Fair', 'Location': 'Ghaziabad', 'Lat': 28.6692, 'Lon': 77.4538, 'Sourcing Cost': 600, 'Customer Type': 'Retail'},
    {'Date': '2023-03-10', 'Vehicle Make & Model': 'Hyundai Santro', 'Vehicle Year': 2005, 'Material/Part Type': 'Engine', 'Buying Price': 0, 'Selling Price': 9000, 'Weight (kg)': 85, 'Condition': 'Fair', 'Location': 'Ghaziabad', 'Lat': 28.6692, 'Lon': 77.4538, 'Sourcing Cost': 0, 'Customer Type': 'Retail'},
    {'Date': '2023-03-10', 'Vehicle Make & Model': 'Hyundai Santro', 'Vehicle Year': 2005, 'Material/Part Type': 'Catalytic Converter', 'Buying Price': 0, 'Selling Price': 3000, 'Weight (kg)': 1.2, 'Condition': 'Fair', 'Location': 'Ghaziabad', 'Lat': 28.6692, 'Lon': 77.4538, 'Sourcing Cost': 0, 'Customer Type': 'Retail'},
    {'Date': '2023-04-20', 'Vehicle Make & Model': 'Tata Indica', 'Vehicle Year': 2009, 'Material/Part Type': 'Steel Body', 'Buying Price': 20000, 'Selling Price': 22000, 'Weight (kg)': 550, 'Condition': 'Poor', 'Location': 'Mayapuri', 'Lat': 28.6437, 'Lon': 77.1065, 'Sourcing Cost': 550, 'Customer Type': 'Reseller'},
    {'Date': '2023-04-20', 'Vehicle Make & Model': 'Tata Indica', 'Vehicle Year': 2009, 'Material/Part Type': 'Engine', 'Buying Price': 0, 'Selling Price': 12000, 'Weight (kg)': 110, 'Condition': 'Poor', 'Location': 'Mayapuri', 'Lat': 28.6437, 'Lon': 77.1065, 'Sourcing Cost': 0, 'Customer Type': 'Reseller'},
    {'Date': '2023-05-01', 'Vehicle Make & Model': 'Mahindra Bolero', 'Vehicle Year': 2007, 'Material/Part Type': 'Steel Body', 'Buying Price': 35000, 'Selling Price': 38000, 'Weight (kg)': 800, 'Condition': 'Good', 'Location': 'Noida', 'Lat': 28.5355, 'Lon': 77.3910, 'Sourcing Cost': 800, 'Customer Type': 'Industrial'},
    {'Date': '2023-05-01', 'Vehicle Make & Model': 'Mahindra Bolero', 'Vehicle Year': 2007, 'Material/Part Type': 'Engine', 'Buying Price': 0, 'Selling Price': 25000, 'Weight (kg)': 180, 'Condition': 'Good', 'Location': 'Noida', 'Lat': 28.5355, 'Lon': 77.3910, 'Sourcing Cost': 0, 'Customer Type': 'Industrial'},
    {'Date': '2023-05-01', 'Vehicle Make & Model': 'Mahindra Bolero', 'Vehicle Year': 2007, 'Material/Part Type': 'Catalytic Converter', 'Buying Price': 0, 'Selling Price': 5000, 'Weight (kg)': 2.5, 'Condition': 'Good', 'Location': 'Noida', 'Lat': 28.5355, 'Lon': 77.3910, 'Sourcing Cost': 0, 'Customer Type': 'Industrial'},
    {'Date': '2023-06-12', 'Vehicle Make & Model': 'Hyundai Creta', 'Vehicle Year': 2012, 'Material/Part Type': 'Steel Body', 'Buying Price': 45000, 'Selling Price': 50000, 'Weight (kg)': 750, 'Condition': 'Good', 'Location': 'Gurgaon', 'Lat': 28.4595, 'Lon': 77.0266, 'Sourcing Cost': 900, 'Customer Type': 'Retail'},
    {'Date': '2023-06-12', 'Vehicle Make & Model': 'Hyundai Creta', 'Vehicle Year': 2012, 'Material/Part Type': 'Engine', 'Buying Price': 0, 'Selling Price': 30000, 'Weight (kg)': 150, 'Condition': 'Good', 'Location': 'Gurgaon', 'Lat': 28.4595, 'Lon': 77.0266, 'Sourcing Cost': 0, 'Customer Type': 'Retail'},
    {'Date': '2023-06-12', 'Vehicle Make & Model': 'Hyundai Creta', 'Vehicle Year': 2012, 'Material/Part Type': 'Catalytic Converter', 'Buying Price': 0, 'Selling Price': 6000, 'Weight (kg)': 2, 'Condition': 'Good', 'Location': 'Gurgaon', 'Lat': 28.4595, 'Lon': 77.0266, 'Sourcing Cost': 0, 'Customer Type': 'Retail'},
    {'Date': '2023-07-08', 'Vehicle Make & Model': 'Maruti Suzuki WagonR', 'Vehicle Year': 2011, 'Material/Part Type': 'Steel Body', 'Buying Price': 17000, 'Selling Price': 19000, 'Weight (kg)': 480, 'Condition': 'Poor', 'Location': 'Ghaziabad', 'Lat': 28.6692, 'Lon': 77.4538, 'Sourcing Cost': 450, 'Customer Type': 'Reseller'},
    {'Date': '2023-07-08', 'Vehicle Make & Model': 'Maruti Suzuki WagonR', 'Vehicle Year': 2011, 'Material/Part Type': 'Engine', 'Buying Price': 0, 'Selling Price': 10000, 'Weight (kg)': 80, 'Condition': 'Poor', 'Location': 'Ghaziabad', 'Lat': 28.6692, 'Lon': 77.4538, 'Sourcing Cost': 0, 'Customer Type': 'Reseller'},
    {'Date': '2023-08-09', 'Vehicle Make & Model': 'Tata Ace (Commercial)', 'Vehicle Year': 2010, 'Material/Part Type': 'Steel Body', 'Buying Price': 25000, 'Selling Price': 28000, 'Weight (kg)': 650, 'Condition': 'Fair', 'Location': 'Mayapuri', 'Lat': 28.6437, 'Lon': 77.1065, 'Sourcing Cost': 600, 'Customer Type': 'Industrial'},
    {'Date': '2023-08-09', 'Vehicle Make & Model': 'Tata Ace (Commercial)', 'Vehicle Year': 2010, 'Material/Part Type': 'Engine', 'Buying Price': 0, 'Selling Price': 18000, 'Weight (kg)': 130, 'Condition': 'Fair', 'Location': 'Mayapuri', 'Lat': 28.6437, 'Lon': 77.1065, 'Sourcing Cost': 0, 'Customer Type': 'Industrial'},
    {'Date': '2023-09-10', 'Vehicle Make & Model': 'Toyota Innova', 'Vehicle Year': 2007, 'Material/Part Type': 'Steel Body', 'Buying Price': 55000, 'Selling Price': 60000, 'Weight (kg)': 900, 'Condition': 'Good', 'Location': 'Gurgaon', 'Lat': 28.4595, 'Lon': 77.0266, 'Sourcing Cost': 1000, 'Customer Type': 'Retail'},
    {'Date': '2023-09-10', 'Vehicle Make & Model': 'Toyota Innova', 'Vehicle Year': 2007, 'Material/Part Type': 'Engine', 'Buying Price': 0, 'Selling Price': 40000, 'Weight (kg)': 200, 'Condition': 'Good', 'Location': 'Gurgaon', 'Lat': 28.4595, 'Lon': 77.0266, 'Sourcing Cost': 0, 'Customer Type': 'Retail'},
    {'Date': '2023-09-10', 'Vehicle Make & Model': 'Toyota Innova', 'Vehicle Year': 2007, 'Material/Part Type': 'Catalytic Converter', 'Buying Price': 0, 'Selling Price': 7000, 'Weight (kg)': 3, 'Condition': 'Good', 'Location': 'Gurgaon', 'Lat': 28.4595, 'Lon': 77.0266, 'Sourcing Cost': 0, 'Customer Type': 'Retail'},
    {'Date': '2023-10-11', 'Vehicle Make & Model': 'Hyundai i20', 'Vehicle Year': 2010, 'Material/Part Type': 'Steel Body', 'Buying Price': 28000, 'Selling Price': 31000, 'Weight (kg)': 550, 'Condition': 'Fair', 'Location': 'Ghaziabad', 'Lat': 28.6692, 'Lon': 77.4538, 'Sourcing Cost': 700, 'Customer Type': 'Reseller'},
    {'Date': '2023-10-11', 'Vehicle Make & Model': 'Hyundai i20', 'Vehicle Year': 2010, 'Material/Part Type': 'Engine', 'Buying Price': 0, 'Selling Price': 15000, 'Weight (kg)': 100, 'Condition': 'Fair', 'Location': 'Ghaziabad', 'Lat': 28.6692, 'Lon': 77.4538, 'Sourcing Cost': 0, 'Customer Type': 'Reseller'},
    {'Date': '2023-10-11', 'Vehicle Make & Model': 'Hyundai i20', 'Vehicle Year': 2010, 'Material/Part Type': 'Aluminum Rims', 'Buying Price': 0, 'Selling Price': 4500, 'Weight (kg)': 45, 'Condition': 'Fair', 'Location': 'Ghaziabad', 'Lat': 28.6692, 'Lon': 77.4538, 'Sourcing Cost': 0, 'Customer Type': 'Reseller'},
    {'Date': '2023-11-01', 'Vehicle Make & Model': 'Tata Nano', 'Vehicle Year': 2010, 'Material/Part Type': 'Steel Body', 'Buying Price': 10000, 'Selling Price': 11000, 'Weight (kg)': 400, 'Condition': 'Poor', 'Location': 'Mayapuri', 'Lat': 28.6437, 'Lon': 77.1065, 'Sourcing Cost': 400, 'Customer Type': 'Industrial'},
    {'Date': '2023-11-01', 'Vehicle Make & Model': 'Tata Nano', 'Vehicle Year': 2010, 'Material/Part Type': 'Engine', 'Buying Price': 0, 'Selling Price': 5000, 'Weight (kg)': 60, 'Condition': 'Poor', 'Location': 'Mayapuri', 'Lat': 28.6437, 'Lon': 77.1065, 'Sourcing Cost': 0, 'Customer Type': 'Industrial'},
    {'Date': '2023-12-15', 'Vehicle Make & Model': 'Ford Endeavour', 'Vehicle Year': 2009, 'Material/Part Type': 'Steel Body', 'Buying Price': 60000, 'Selling Price': 65000, 'Weight (kg)': 1200, 'Condition': 'Good', 'Location': 'Gurgaon', 'Lat': 28.4595, 'Lon': 77.0266, 'Sourcing Cost': 1100, 'Customer Type': 'Retail'},
    {'Date': '2023-12-15', 'Vehicle Make & Model': 'Ford Endeavour', 'Vehicle Year': 2009, 'Material/Part Type': 'Engine', 'Buying Price': 0, 'Selling Price': 45000, 'Weight (kg)': 250, 'Condition': 'Good', 'Location': 'Gurgaon', 'Lat': 28.4595, 'Lon': 77.0266, 'Sourcing Cost': 0, 'Customer Type': 'Retail'},
    {'Date': '2024-01-20', 'Vehicle Make & Model': 'Mahindra Scorpio', 'Vehicle Year': 2011, 'Material/Part Type': 'Steel Body', 'Buying Price': 48000, 'Selling Price': 52000, 'Weight (kg)': 1100, 'Condition': 'Fair', 'Location': 'Noida', 'Lat': 28.5355, 'Lon': 77.3910, 'Sourcing Cost': 950, 'Customer Type': 'Reseller'},
    {'Date': '2024-01-20', 'Vehicle Make & Model': 'Mahindra Scorpio', 'Vehicle Year': 2011, 'Material/Part Type': 'Engine', 'Buying Price': 0, 'Selling Price': 35000, 'Weight (kg)': 220, 'Condition': 'Fair', 'Location': 'Noida', 'Lat': 28.5355, 'Lon': 77.3910, 'Sourcing Cost': 0, 'Customer Type': 'Reseller'},
    {'Date': '2024-02-10', 'Vehicle Make & Model': 'Volkswagen Polo', 'Vehicle Year': 2010, 'Material/Part Type': 'Steel Body', 'Buying Price': 22000, 'Selling Price': 25000, 'Weight (kg)': 600, 'Condition': 'Fair', 'Location': 'Ghaziabad', 'Lat': 28.6692, 'Lon': 77.4538, 'Sourcing Cost': 650, 'Customer Type': 'Industrial'},
    {'Date': '2024-02-10', 'Vehicle Make & Model': 'Volkswagen Polo', 'Vehicle Year': 2010, 'Material/Part Type': 'Engine', 'Buying Price': 0, 'Selling Price': 14000, 'Weight (kg)': 95, 'Condition': 'Fair', 'Location': 'Ghaziabad', 'Lat': 28.6692, 'Lon': 77.4538, 'Sourcing Cost': 0, 'Customer Type': 'Industrial'},
]

df = pd.DataFrame(data)

# --- Preprocessing and Feature Engineering ---
# Fill in the buying price for all parts of a single vehicle
df['Buying Price'] = df.groupby(['Vehicle Make & Model', 'Vehicle Year'])['Buying Price'].transform(lambda x: x.replace(0, np.nan).ffill())
df['Sourcing Cost'] = df.groupby(['Vehicle Make & Model', 'Vehicle Year'])['Sourcing Cost'].transform(lambda x: x.replace(0, np.nan).ffill())
df['Date'] = pd.to_datetime(df['Date'])

# Calculate a more accurate profit and profit margin.
total_vehicle_sales = df.groupby(['Vehicle Make & Model', 'Vehicle Year'])['Selling Price'].transform('sum')
total_vehicle_buying_price = df.groupby(['Vehicle Make & Model', 'Vehicle Year'])['Buying Price'].transform('max')
total_vehicle_sourcing_cost = df.groupby(['Vehicle Make & Model', 'Vehicle Year'])['Sourcing Cost'].transform('max')
total_vehicle_profit = total_vehicle_sales - total_vehicle_buying_price
df['Vehicle Total Profit'] = total_vehicle_profit
df['Part Profit'] = total_vehicle_profit * (df['Selling Price'] / total_vehicle_sales)
df['Vehicle Total Net Profit'] = df['Vehicle Total Profit'] - total_vehicle_sourcing_cost
df['Part Profit Margin (%)'] = (df['Part Profit'] / (df['Selling Price'] - df['Part Profit'])) * 100


# --- Part 1: Comprehensive Analysis ---
st.header("1. Comprehensive Scrapyard Analysis")
st.markdown("Here, we analyze profitability and transactions across different dimensions.")

df_vehicles = df.drop_duplicates(subset=['Vehicle Make & Model', 'Vehicle Year']).copy()
df_vehicles['Vehicle Total Profit'] = df_vehicles.groupby(['Vehicle Make & Model', 'Vehicle Year'])['Vehicle Total Profit'].transform('mean')
df_vehicles['Vehicle Total Net Profit'] = df_vehicles.groupby(['Vehicle Make & Model', 'Vehicle Year'])['Vehicle Total Net Profit'].transform('mean')

# Row 1: Material/Part Type & Vehicle Make & Model side-by-side
col1, col2 = st.columns(2)

with col1:
    st.subheader("Profit by Material/Part Type")
    material_analysis = df.groupby('Material/Part Type').agg(
        Total_Profit=('Part Profit', 'sum'),
        Average_Profit=('Part Profit', 'mean'),
        Average_Profit_Margin=('Part Profit Margin (%)', 'mean')
    ).sort_values(by='Total_Profit', ascending=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=material_analysis.index, y=material_analysis['Total_Profit'], palette='viridis', ax=ax)
    ax.set_title('Figure 1.1: Total Profit by Material/Part Type', fontsize=10)
    ax.set_xlabel('Material/Part Type', fontsize=9)
    ax.set_ylabel('Total Profit (₹)', fontsize=9)
    plt.xticks(rotation=30, ha='right', fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.clf()

with col2:
    st.subheader("Net Profit by Vehicle Make & Model")
    vehicle_analysis = df_vehicles.groupby('Vehicle Make & Model').agg(
        Total_Net_Profit=('Vehicle Total Net Profit', 'sum'),
        Total_Weight=('Weight (kg)', 'sum'),
        Total_Transactions=('Selling Price', 'count')
    ).sort_values(by='Total_Net_Profit', ascending=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=vehicle_analysis.index, y=vehicle_analysis['Total_Net_Profit'], palette='magma', ax=ax)
    ax.set_title('Figure 1.2: Total Net Profit by Vehicle Make & Model', fontsize=10)
    ax.set_xlabel('Vehicle Make & Model', fontsize=9)
    ax.set_ylabel('Total Net Profit (₹)', fontsize=9)
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.clf()

# Row 2: Customer Type & Vehicle Condition side-by-side
col3, col4 = st.columns(2)

with col3:
    st.subheader("Net Profit by Customer Type")
    customer_analysis = df_vehicles.groupby('Customer Type').agg(
        Total_Net_Profit=('Vehicle Total Net Profit', 'sum'),
        Number_of_Transactions=('Vehicle Make & Model', 'count')
    ).sort_values(by='Total_Net_Profit', ascending=False)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.barplot(x=customer_analysis.index, y=customer_analysis['Total_Net_Profit'], palette='crest', ax=ax)
    ax.set_title('Figure 1.3: Total Net Profit by Customer Type', fontsize=10)
    ax.set_xlabel('Customer Type', fontsize=9)
    ax.set_ylabel('Total Net Profit (₹)', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.clf()

with col4:
    st.subheader("Net Profit by Vehicle Condition")
    condition_analysis = df.groupby('Condition').agg(
        Total_Net_Profit=('Vehicle Total Net Profit', 'sum'),
        Average_Profit_Margin=('Part Profit Margin (%)', 'mean')
    ).sort_values(by='Total_Net_Profit', ascending=False)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.barplot(x=condition_analysis.index, y=condition_analysis['Total_Net_Profit'], palette='rocket', ax=ax)
    ax.set_title('Figure 1.4: Total Net Profit by Vehicle Condition', fontsize=10)
    ax.set_xlabel('Condition', fontsize=9)
    ax.set_ylabel('Total Net Profit (₹)', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.clf()


# --- Part 2: Predictive Modeling ---
st.header("2. Predictive Modeling for Vehicle Profit")
st.markdown("This section uses a Random Forest Regressor to predict vehicle profit based on key features.")

# Feature Engineering
df_vehicles['Vehicle Age'] = 2023 - df_vehicles['Vehicle Year']

# Define features (X) and target (y)
features = ['Vehicle Age', 'Weight (kg)', 'Condition', 'Location']
X = df_vehicles[features]
y = df_vehicles['Vehicle Total Net Profit']

# Create a preprocessing pipeline for categorical features
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['Condition', 'Location'])
    ],
    remainder='passthrough'
)

# Create a regression pipeline with a RandomForestRegressor
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model_pipeline.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model_pipeline.predict(X_test)

# Plot Feature Importances
regressor = model_pipeline.named_steps['regressor']
feature_names = preprocessor.get_feature_names_out()
feature_importances = pd.Series(regressor.feature_importances_, index=feature_names).sort_values(ascending=False)

st.subheader("Feature Importance for Profit Prediction")
col_fi, _ = st.columns([2, 1])
with col_fi:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=feature_importances, y=feature_importances.index, palette='magma', ax=ax)
    ax.set_title('Figure 2.1: Feature Importance for Profit Prediction', fontsize=10)
    ax.set_xlabel('Importance', fontsize=9)
    ax.set_ylabel('Feature', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.clf()


# --- Part 3: Time-Series Analysis and Visualization ---
st.header("3. Time-Series Analysis & Forecasting")
st.markdown("We analyze historical trends and forecast future profit.")

# Aggregate daily profits and transactions
daily_net_profit = df_vehicles.groupby('Date')['Vehicle Total Net Profit'].sum()
daily_transactions = df_vehicles.groupby('Date').size()

# Aggregate monthly profits and transactions
monthly_net_profit = df_vehicles.groupby(pd.Grouper(key='Date', freq='ME'))['Vehicle Total Net Profit'].sum()
monthly_transactions = df_vehicles.groupby(pd.Grouper(key='Date', freq='ME')).size()
monthly_sales = df_vehicles.groupby(pd.Grouper(key='Date', freq='ME'))['Selling Price'].sum()

# Place Daily and Monthly trends side-by-side
col_d, col_m = st.columns(2)

with col_d:
    st.subheader("Daily Trends")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6))
    sns.lineplot(x=daily_net_profit.index, y=daily_net_profit.values, marker='o', ax=ax1, color='green')
    ax1.set_title('Figure 3.1: Daily Total Net Profit', fontsize=10)
    ax1.set_xlabel('Date', fontsize=8)
    ax1.set_ylabel('Total Net Profit (₹)', fontsize=8)
    ax1.tick_params(axis='x', rotation=30, labelsize=7)
    ax1.grid(True)

    sns.lineplot(x=daily_transactions.index, y=daily_transactions.values, marker='o', ax=ax2, color='orange')
    ax2.set_title('Figure 3.2: Daily Transactions', fontsize=10)
    ax2.set_xlabel('Date', fontsize=8)
    ax2.set_ylabel('Transactions', fontsize=8)
    ax2.tick_params(axis='x', rotation=30, labelsize=7)
    ax2.grid(True)
    plt.tight_layout()
    st.pyplot(fig)
    plt.clf()

with col_m:
    st.subheader("Monthly Trends")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6))
    sns.lineplot(x=monthly_net_profit.index.astype(str), y=monthly_net_profit.values, marker='o', ax=ax1, color='green')
    ax1.set_title('Figure 3.3: Monthly Total Net Profit', fontsize=10)
    ax1.set_xlabel('Month', fontsize=8)
    ax1.set_ylabel('Total Net Profit (₹)', fontsize=8)
    ax1.grid(True)
    ax1.tick_params(axis='x', rotation=45, labelsize=7)

    sns.lineplot(x=monthly_transactions.index.astype(str), y=monthly_transactions.values, marker='o', ax=ax2, color='orange')
    ax2.set_title('Figure 3.4: Monthly Transactions', fontsize=10)
    ax2.set_xlabel('Month', fontsize=8)
    ax2.set_ylabel('Transactions', fontsize=8)
    ax2.grid(True)
    ax2.tick_params(axis='x', rotation=45, labelsize=7)
    plt.tight_layout()
    st.pyplot(fig)
    plt.clf()

# Time series decomposition for forecasting
st.subheader("Profit Forecasting")
st.markdown("We forecast the next 2 months of profit based on historical data.")
if len(monthly_net_profit) >= 24:
    monthly_net_profit.index = pd.to_datetime(monthly_net_profit.index)
    decomposition = seasonal_decompose(monthly_net_profit, model='additive')
    fig = decomposition.plot()
    fig.set_size_inches(10, 5)
    fig.suptitle('Figure 3.5: Time Series Decomposition of Monthly Net Profit', fontsize=11)
    plt.tight_layout()
    st.pyplot(fig)
    plt.clf()
else:
    st.info(f"Not enough data for reliable time series decomposition. Need more than 24 months, but have {len(monthly_net_profit)} month(s).")
    
# Forecasting using Exponential Smoothing or Holt's method
if len(monthly_net_profit) >= 24:
    fit = ExponentialSmoothing(monthly_net_profit, seasonal_periods=12, trend='add', seasonal='add', initialization_method='estimated').fit()
else:
    fit = Holt(monthly_net_profit, initialization_method='estimated').fit()

forecast = fit.forecast(2)

# Combine historical and forecasted data for plotting
combined_data = pd.concat([monthly_net_profit, forecast])
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(combined_data.index.astype(str), combined_data.values, marker='o', color='green', label='Historical & Forecasted Profit')
ax.axvline(x=monthly_net_profit.index[-1].strftime('%Y-%m'), color='r', linestyle='--', label='Forecast Start')
ax.set_title('Figure 3.6: Monthly Net Profit with 2-Month Forecast', fontsize=11)
ax.set_xlabel('Month', fontsize=9)
ax.set_ylabel('Total Net Profit (₹)', fontsize=9)
plt.xticks(rotation=45, ha='right', fontsize=8)
ax.legend()
ax.grid(True)
plt.tight_layout()
st.pyplot(fig)
plt.clf()

# --- Part 4: Geospatial Analysis ---
st.header("4. Geospatial Analysis: Interactive Profitability Map")
st.markdown("This map shows the average net profit for each scrapyard location.")

# Group data to get average profit per location
location_profit_summary = df_vehicles.groupby('Location').agg(
    Lat=('Lat', 'first'),
    Lon=('Lon', 'first'),
    Avg_Net_Profit=('Vehicle Total Net Profit', 'mean')
).reset_index()

# Create a map centered on the Delhi-NCR region
map_center = [28.6139, 77.2090]
m = folium.Map(location=map_center, zoom_start=10)

# Add markers for each location
for index, row in location_profit_summary.iterrows():
    folium.Marker(
        location=[row['Lat'], row['Lon']],
        popup=f"Location: {row['Location']}<br>Avg Net Profit: ₹{row['Avg_Net_Profit']:.2f}",
        icon=folium.Icon(color='blue', icon='car')
    ).add_to(m)

# Save the map to an HTML file and display in Streamlit
map_html = m._repr_html_()
components.html(map_html, height=500)


# --- Part 5: Interactive What-If Analysis Tool & Model Explainability ---
st.header("5. Interactive What-If Analysis Tool")
st.markdown("Use the controls below to predict the net profit of a new vehicle and see which features contribute most to the prediction.")

# Streamlit widgets for user input
with st.container():
    st.subheader("Vehicle Details")
    col1, col2 = st.columns(2)
    with col1:
        vehicle_age = st.slider("Vehicle Age (in years)", min_value=0, max_value=20, value=12)
        weight_kg = st.slider("Weight (kg)", min_value=50, max_value=1500, value=600)
    with col2:
        condition = st.selectbox("Condition", options=df['Condition'].unique())
        location = st.selectbox("Location", options=df['Location'].unique())

    # Predict button
    if st.button('Predict Profit'):
        try:
            new_vehicle_data = pd.DataFrame([{
                'Vehicle Age': vehicle_age,
                'Weight (kg)': weight_kg,
                'Condition': condition,
                'Location': location
            }])

            predicted_profit = model_pipeline.predict(new_vehicle_data)[0]
            st.success(f"Predicted total profit: ₹{predicted_profit:.2f}")

            # Generate and plot SHAP force plot for the single prediction
            st.subheader("Model Explainability (SHAP)")
            st.write("The plot below shows how each feature contributes to the final profit prediction.")

            # Prepare data for SHAP
            preprocessed_data = model_pipeline.named_steps['preprocessor'].transform(new_vehicle_data)
            
            # The original code's explainer might not work correctly with a single data point.
            # We will use the model and preprocessed data directly.
            # Explainer for the regressor
            explainer = shap.TreeExplainer(model_pipeline.named_steps['regressor'])
            
            # Get SHAP values for the single instance
            shap_values_single = explainer.shap_values(preprocessed_data)
            
            # Get feature names from the preprocessor
            feature_names = preprocessor.get_feature_names_out()

            # Create the force plot in a separate figure to display it with st.pyplot
            st.info("Loading SHAP force plot. This may take a moment...")
            fig, ax = plt.subplots(figsize=(15, 5))
            shap.force_plot(explainer.expected_value, shap_values_single[0], preprocessed_data[0], feature_names=feature_names, matplotlib=True, show=False)
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"An error occurred: {e}")