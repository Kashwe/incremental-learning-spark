# PHASE 1: Data Generation

# In[1]:


import os
import findspark

os.environ["SPARK_HOME"] = "C:\\spark\\spark-3.5.6-bin-hadoop3"
os.environ["PYSPARK_PYTHON"] = "C:\\Users\\kashv\\AppData\\Local\\Programs\\Python\\Python310\\python.exe"

findspark.init()

from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("IncrementalLearningSystem") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

print(f"Spark version: {spark.version}")
print(f"Spark is running!")


# In[9]:


# Install essentials
get_ipython().run_line_magic('pip', 'install pyspark pandas numpy scikit-learn matplotlib jupyter')


# In[2]:


import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns


# In[3]:


# generate_synthetic_data.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_electricity_data(n_days=365):
    """
    Generate synthetic electricity demand data with concept drift
    
    THE KEY IDEA:
    - days 0-199: Winter pattern (high demand morning & evening - heating)
    - days 200-365: Summer pattern (hig demand afternoon - air conditioning)

    This simulates CONCEPT DRIFT - the relationship between features and target changes over time!
    """
    np.random.seed(42)
    
    data = []

    for day_num in range(n_days):
        # simulate 24 hours per day
        for hour in range(24):
            # timestamp creation
            date = datetime(2024, 1, 1) + timedelta(days=day_num, hours=hour)

            # concept drift
            if day_num < 200:
                # winter pattern
                base_demand = 50 + 20 * np.sin(2 * np.pi * hour/24)

                # peak hours: 6-9AM and 5-10PM
                if 6 <= hour <= 9 or 17 <= hour <= 22:
                    base_demand += 15

            else:
                # summer pattern
                base_demand = 45 + 25 * np.sin(2 * np.pi * (hour - 6)/24)

                # peak hours: 12-6PM
                if 12 <= hour <= 18:
                    base_demand += 25

            # features
            # temperature varies with seasons
            temperature = 15 + 10 * np.sin(2 * np.pi * day_num / 365) + np.random.normal(0, 3)

            # day of week (0=monday, 6=sunday)
            day_of_week = day_num % 7

            # is it weekend?
            is_weekend = 1 if day_of_week >= 5 else 0

            # add some random noise
            demand = base_demand + np.random.normal(0, 5)

            # store everything
            data.append({
                'timestamp': date,
                'day_num': day_num,
                'hour': hour,
                'temperature': temperature,
                'day_of_week': day_of_week,
                'is_weekend': is_weekend,
                'demand': demand  # This is what we want to predict
            })

    return pd.DataFrame(data)

# generate the data
print("Generating electricity demand data...")
df = generate_electricity_data(n_days=365)

print(f"✓ Generated {len(df)} records ({len(df)/24:.0f} days)")
print(f"\nFirst few rows:")
print(df.head(10))


# In[4]:


# save to CSV (so need not to be regenerated every time)
df.to_csv('electricity_data.csv', index=False)
print("Data saved to 'electricity_data.csv'")

# show basic statistics
print("\n=== Dataset Statistic ===")
print(df.describe())


# In[5]:


import matplotlib.pyplot as plt

# create a figure with multiple subplots
fig, axes = plt.subplots(3, 1, figsize=(15, 12))

# PLOT 1: Demand over entire year
axes[0].plot(df['day_num'], df['demand'], alpha=0.3, linewidth=0.5)
axes[0].axvline(x=200, color='red', linestyle='--', linewidth=2, label='DRIFT POINT')
axes[0].set_xlabel('Day Number')
axes[0].set_ylabel('Electricity Demand (MW)')
axes[0].set_title('Electricity Demand Over 365 Days - Notice Pattern Change at Day 200!', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# PLOT 2: Average demand by hour - BEFORE drift (Winter)
before_drift = df[df['day_num'] < 200]
hourly_before = before_drift.groupby('hour')['demand'].mean()

axes[1].plot(hourly_before.index, hourly_before.values, marker='o', linewidth=2, markersize=8, label='Winter Pattern')
axes[1].set_xlabel('Hour of Day')
axes[1].set_ylabel('Average Demand (MW)')
axes[1].set_title('Winter Pattern (Days 0-199): High demand in Morning & Evening', fontsize=12, fontweight='bold')
axes[1].set_xticks(range(0, 24, 2))
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# PLOT 3: Average demand by hour - AFTER drift (Summer)
after_drift = df[df['day_num'] >= 200]
hourly_after = after_drift.groupby('hour')['demand'].mean()

axes[2].plot(hourly_after.index, hourly_after.values, marker='s', linewidth=2, markersize=8, color='orange', label='Summer Pattern')
axes[2].set_xlabel('Hour of Day')
axes[2].set_ylabel('Average Demand (MW)')
axes[2].set_title('Summer Pattern (Days 200-365): High demand in Afternoon', fontsize=12, fontweight='bold')
axes[2].set_xticks(range(0, 24, 2))
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('concept_drift_visualization.png', dpi=300, bbox_inches='tight')
plt.show()

print("Visualization saved as 'concept_drift_visualization.png'")


# In[6]:


# compare statistics before and after drift
print("=" * 60)
print("COMPARING STATISTICS BEFORE AND AFTER DRIFT")
print("=" * 60)

before_drift = df[df['day_num'] < 200]
after_drift = df[df['day_num'] >= 200]

print("\nWINTER PERIOD:")
print(f"  Average demand: {before_drift['demand'].mean():.2f} MW")
print(f"  Std deviation: {before_drift['demand'].std():.2f} MW")
print(f"  Peak demand: {before_drift['demand'].max():.2f} MW")
print(f"  Lowest demand: {before_drift['demand'].min():.2f} MW")

print("\nSUMMER PERIOD:")
print(f"  Average demand: {after_drift['demand'].mean():.2f} MW")
print(f"  Std deviation: {after_drift['demand'].std():.2f} MW")
print(f"  Peak demand: {after_drift['demand'].max():.2f} MW")
print(f"  Lowest demand: {after_drift['demand'].min():.2f} MW")

print("\nCHANGE:")
avg_change = after_drift['demand'].mean() - before_drift['demand'].mean()
print(f"  Average demand changed by: {avg_change:+.2f} MW")

print("\n" + "=" * 60)


# In[7]:


# check data quality
print("=" * 60)
print("DATA QUALITY CHECK")
print("=" * 60)

print("\n MISSING VALUES:")
print(df.isnull().sum())

print("\n DATA TYPES:")
print(df.dtypes)

# check for any negative demand (should not exist)
negative_demand = df[df['demand'] < 0]
if len(negative_demand) > 0:
    print(f"\nWARNING: Found {len(negative_demand)} records with negative demand!")
else:
    print ("\nNo negative demand values (good!)")

# check date range
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

print("\nData quality check complete!")
print("=" * 60)


# In[8]:


df = pd.read_csv('electricity_data.csv')
print(f"✓ Loaded {len(df)} records")
print(f"✓ Date range: Day {df['day_num'].min()} to Day {df['day_num'].max()}")


# In[9]:


# Create a small sample for quick testing during development
sample_df = df.sample(n=1000, random_state=42)
sample_df.to_csv('electricity_data_sample.csv', index=False)

print("  Created sample dataset (1000 records) for quick testing")
print("  Use this while developing, then switch to full dataset for final results")


# In[10]:


# convert pandas DataFrame to Spark DataFrame
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType

# define schema for better performance
schema = StructType([
    StructField("timestamp", StringType(), True),
    StructField("day_num", IntegerType(), True),
    StructField("hour", IntegerType(), True),
    StructField("temperature", DoubleType(), True),
    StructField("day_of_week", IntegerType(), True),
    StructField("is_weekend", IntegerType(), True),
    StructField("demand", DoubleType(), True)
])

# create spark DataFrame
spark_df = spark.createDataFrame(df, schema=schema)

print("Converted to spark dataframe")
print(f"Total record: {spark_df.count()}")
print("\nSchema:")
spark_df.printSchema()
print("\nSample data:")
spark_df.show(5)

