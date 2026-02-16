import pandas as pd
import matplotlib.pyplot as plt

# Load the data
df = pd.read_csv('data/PJME_hourly.csv')

# Display first 10 rows (before conversion)
print("First 10 rows:")
print(df.head(10))

print("\n" + "="*60 + "\n")

# Convert datetime RIGHT AWAY (move this up!)
df['Datetime'] = pd.to_datetime(df['Datetime'], format='%m/%d/%Y %H:%M')
df = df.set_index('Datetime')
df = df.sort_index()

# NOW do all the analysis with converted dates
print("Dataset Info:")
print(df.info())

print("\n" + "="*60 + "\n")

# Date range
print("Date Range:")
print(f"Start: {df.index.min()}")
print(f"End: {df.index.max()}")
print(f"Total rows: {len(df):,}")

print("\n" + "="*60 + "\n")

# Summary statistics
print("Summary Statistics:")
print(df.describe())

print("\n" + "="*60 + "\n")

# Check for missing values
print("Missing Values:")
print(df.isnull().sum())

print("\n" + "="*60 + "\n")
# Create a figure with multiple plots
fig, axes = plt.subplots(3, 1, figsize=(15, 12))

# Plot 1: Full time series
df['PJME_MW'].plot(ax=axes[0])
axes[0].set_title('Full Time Series: Energy Consumption 2002-2018')
axes[0].set_ylabel('Megawatts')
axes[0].grid(True)

# Plot 2: Just 2016 (more detail) - using .loc instead
df_2016 = df.loc['2016-01-01':'2016-12-31']
df_2016['PJME_MW'].plot(ax=axes[1])
axes[1].set_title('2016 Energy Consumption - Seasonal Pattern')
axes[1].set_ylabel('Megawatts')
axes[1].grid(True)

# Plot 3: One week in July 2016 (daily pattern)
df_week = df.loc['2016-07-01':'2016-07-07']
df_week['PJME_MW'].plot(ax=axes[2])
axes[2].set_title('One Week in July 2016 - Daily Pattern')
axes[2].set_ylabel('Megawatts')
axes[2].set_xlabel('Date/Hour')
axes[2].grid(True)

plt.tight_layout()
plt.savefig('energy_patterns.png')
print("Saved visualization as 'energy_patterns.png'")
plt.show()