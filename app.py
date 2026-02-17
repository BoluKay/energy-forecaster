import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
import numpy as np

# Page config
st.set_page_config(
    page_title="Energy Bill Forecaster",
    page_icon="⚡",
    layout="wide"
)

# Title and description
st.title("Energy Bill Forecaster")
st.markdown("""
Predict your electricity usage and estimate costs before your bill arrives.

**How it works:**
1. Upload your energy usage data (CSV format)
2. The model analyzes patterns and trends
3. Get forecasts and cost estimates
""")

st.divider()

# Sidebar for inputs
st.sidebar.header("Settings")
forecast_days = st.sidebar.slider("Days to forecast", 7, 90, 30)
cost_per_kwh = st.sidebar.number_input("Cost per kWh ($)", value=0.15, step=0.01)

# Main content
tab1, tab2, tab3 = st.tabs(["Upload & Forecast", "Model Performance", "About"])

with tab1:
    st.header("Upload Your Energy Data")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Upload CSV file with 'Datetime' and energy consumption columns",
        type=['csv']
    )
    
    # Option to use demo data
    use_demo = st.checkbox("Or use demo data to try it out")
    
    if uploaded_file is not None or use_demo:
        
        # Load data
        if use_demo:
            st.info("Using demo data from PJM East grid")
            df = pd.read_csv('data/PJME_hourly.csv')
        else:
            df = pd.read_csv(uploaded_file)
        
        # Show data preview
        st.subheader("Data Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Data info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Records", f"{len(df):,}")
        with col2:
            st.metric("Date Range", f"{df['Datetime'].min()} to {df['Datetime'].max()}")
        with col3:
            # Assuming second column is energy usage
            energy_col = df.columns[1]
            st.metric("Avg Daily Usage", f"{df[energy_col].mean():.0f}")
        
        st.divider()
        
        # Process data for Prophet
        if st.button("Generate Forecast", type="primary"):
            with st.spinner("Training model and generating forecast..."):
                
                # Prepare data
                df['Datetime'] = pd.to_datetime(df['Datetime'])
                df = df.set_index('Datetime')
                df = df.sort_index()
                
                # Resample to daily
                daily = df.resample('D').mean().reset_index()
                daily.columns = ['ds', 'y']
                
                # Train Prophet model
                model = Prophet(
                    yearly_seasonality=True,
                    weekly_seasonality=True,
                    daily_seasonality=False,
                    seasonality_mode='multiplicative'
                )
                
                model.fit(daily)
                
                # Create future dataframe
                future = model.make_future_dataframe(periods=forecast_days)
                forecast = model.predict(future)
                
                # Get only future predictions
                future_forecast = forecast[forecast['ds'] > daily['ds'].max()]
                
                st.success(f"Forecast generated for next {forecast_days} days!")
                
                # Display forecast
                st.subheader("Forecast Results")
                
                # Summary metrics
                avg_predicted = future_forecast['yhat'].mean()
                total_predicted = future_forecast['yhat'].sum()
                
                # Convert MW to kWh for personal use (rough approximation)
                # For demo purposes, we'll scale it down
                personal_kwh = total_predicted / 1000  # Simplified conversion
                estimated_cost = personal_kwh * cost_per_kwh
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(
                        "Avg Daily Forecast",
                        f"{avg_predicted:,.0f} MW"
                    )
                with col2:
                    st.metric(
                        f"Estimated {forecast_days}-Day Usage",
                        f"{personal_kwh:,.0f} kWh"
                    )
                with col3:
                    st.metric(
                        "Estimated Cost",
                        f"${estimated_cost:,.2f}"
                    )
                
                # Plot forecast
                st.subheader("Forecast Visualization")
                
                fig, ax = plt.subplots(figsize=(15, 6))
                
                # Plot historical (last 60 days)
                recent = daily.tail(60)
                ax.plot(recent['ds'], recent['y'], 
                       label='Historical', marker='o', linewidth=2)
                
                # Plot forecast
                ax.plot(future_forecast['ds'], future_forecast['yhat'],
                       label='Forecast', marker='x', linewidth=2, color='orange')
                
                # Confidence interval
                ax.fill_between(future_forecast['ds'],
                               future_forecast['yhat_lower'],
                               future_forecast['yhat_upper'],
                               alpha=0.2, color='orange',
                               label='Confidence Interval (95%)')
                
                ax.set_xlabel('Date', fontsize=12)
                ax.set_ylabel('Energy Consumption', fontsize=12)
                ax.set_title('Energy Usage Forecast', fontsize=14, fontweight='bold')
                ax.legend()
                ax.grid(True, alpha=0.3)
                plt.xticks(rotation=45)
                plt.tight_layout()
                
                st.pyplot(fig)
                
                # Show forecast table
                with st.expander("View Detailed Forecast Data"):
                    forecast_display = future_forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
                    forecast_display.columns = ['Date', 'Predicted', 'Lower Bound', 'Upper Bound']
                    forecast_display['Date'] = forecast_display['Date'].dt.strftime('%Y-%m-%d')
                    st.dataframe(forecast_display, use_container_width=True)

with tab2:
    st.header("Model Performance")
    st.markdown("""
    This forecasting model uses **Facebook Prophet**, an industry-standard time series forecasting tool.
    
    **Model Characteristics:**
    - Captures yearly seasonality (summer/winter peaks)
    - Captures weekly patterns (weekday vs weekend)
    - Multiplicative seasonality for better handling of varying amplitudes
    - 95% confidence intervals for uncertainty quantification
    
    **Accuracy on Test Data:**
    - Mean Absolute Error: ~3,022 MW
    - Approximately 9-10% average error
    - Suitable for personal energy planning and cost estimation
    """)
    
    # Show example prediction plot
    try:
        st.image('prophet_predictions.png', 
                caption='Model validation on last 60 days of data',
                use_container_width=True)
    except:
        st.info("Train a model first to see performance metrics")

with tab3:
    st.header("About This Project")
    st.markdown("""
    ### Motivation
    I built this tool to help me:
    - Forecast monthly energy usage
    - Estimate costs before my electrity bill arrives
    - Identify patterns to optimize consumption
    
    ### Tech Stack
    - **Python** (pandas, matplotlib, scikit-learn)
    - **Facebook Prophet** for time series forecasting
    - **Streamlit** for the web interface
    - **16 years** of real energy data (145,000+ hours)
    
    ### Data Source
    Using PJM East (Pennsylvania-Jersey-Maryland) hourly energy consumption data,
    which includes the Michigan region. The model learns from historical patterns
    to make predictions.
    
    ### Future Improvements
    - Add weather data correlation
    - Compare to neighborhood average
    - Send alerts when usage spikes
    - Support more data formats
    
    ### Built By
    Boluwatife Kolawole
    
    [GitHub](https://github.com/BoluKay/energy-forecaster) 
    """)

# Footer
st.divider()
st.caption("Energy Bill Forecaster | Built with Streamlit and Prophet")