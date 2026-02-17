import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load and prepare data
print("Loading data...")
df = pd.read_csv('data/PJME_hourly.csv')
df['Datetime'] = pd.to_datetime(df['Datetime'], format='%m/%d/%Y %H:%M')
df = df.set_index('Datetime')
df = df.sort_index()

# Resample to daily averages (makes forecasting more stable)
print("Resampling to daily averages...")
daily = df.resample('D').mean().reset_index()

# Prophet requires specific column names: 'ds' (date) and 'y' (value)
daily.columns = ['ds', 'y']

print("\nData Summary:")
print(f"Date range: {daily['ds'].min()} to {daily['ds'].max()}")
print(f"Total days: {len(daily)}")
print(f"Average daily consumption: {daily['y'].mean():.2f} MW")

# Split into train/test - use last 60 days for testing
train = daily[:-60]
test = daily[-60:]

print(f"\nTrain set: {len(train)} days")
print(f"Test set: {len(test)} days (last 2 months)")

# Create Prophet model
print("\nInitializing Prophet model...")
model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    seasonality_mode='multiplicative'
)

# Train the model
print("Training model (this may take 30-60 seconds)...")
model.fit(train)
print("✓ Model trained!")

# Make predictions on test set
print("\nMaking predictions...")
future = test[['ds']]
forecast = model.predict(future)

# Calculate accuracy metrics
mae = mean_absolute_error(test['y'], forecast['yhat'])
rmse = np.sqrt(mean_squared_error(test['y'], forecast['yhat']))
#mape = np.mean(np.abs((test['y'] - forecast['yhat']) / test['y'])) * 100
# Calculate MAPE, avoiding division by zero
mape = np.mean(np.abs((test['y'] - forecast['yhat']) / test['y'].replace(0, np.nan))) * 100

print("\n" + "="*60)
print("MODEL PERFORMANCE ON TEST SET:")
print("="*60)
print(f"Mean Absolute Error (MAE): {mae:.2f} MW")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f} MW")
print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
print("="*60)

if mape < 5:
    print("🌟 Excellent accuracy!")
elif mape < 10:
    print("✓ Good accuracy")
else:
    print("⚠ Moderate accuracy - could be improved")

# Plot 1: Predictions vs Actual
print("\nGenerating visualization 1: Predictions vs Actual...")
plt.figure(figsize=(15, 6))
plt.plot(test['ds'], test['y'], label='Actual', marker='o', linewidth=2)
plt.plot(test['ds'], forecast['yhat'], label='Predicted', marker='x', linewidth=2)
plt.fill_between(test['ds'], 
                 forecast['yhat_lower'], 
                 forecast['yhat_upper'], 
                 alpha=0.2, label='Confidence Interval (95%)')
plt.title('Prophet Model: Predictions vs Actual (Last 60 Days)', fontsize=14, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Energy Consumption (MW)', fontsize=12)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('prophet_predictions.png', dpi=300)
print("✓ Saved: prophet_predictions.png")
plt.show()

# Plot 2: Components (trend and seasonality)
print("\nGenerating visualization 2: Model Components...")
fig = model.plot_components(forecast)
plt.tight_layout()
plt.savefig('prophet_components.png', dpi=300)
print("✓ Saved: prophet_components.png")
plt.show()

print("\n" + "="*60)
print("DONE! Check the plots and accuracy metrics above.")
print("="*60)