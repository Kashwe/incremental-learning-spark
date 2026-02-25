"""
Quick 5-Minute Demo of Incremental Learning System
==================================================

This script demonstrates the core concept:
1. Generate sample data with drift
2. Train baseline model (shows degradation)
3. Apply incremental learning (shows improvement)

Perfect for understanding the system quickly!
"""

print("=" * 70)
print("INCREMENTAL LEARNING SYSTEM - QUICK DEMO")
print("=" * 70)
print("\nThis demo shows concept drift and automatic adaptation in action!\n")

# Import required libraries
try:
    from pyspark.sql import SparkSession
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.regression import LinearRegression, RandomForestRegressor
    from pyspark.ml.evaluation import RegressionEvaluator
    import pandas as pd
    import numpy as np
except ImportError as e:
    print(f"❌ Missing dependency: {e}")
    print("\nPlease install requirements:")
    print("  pip install pyspark pandas numpy")
    exit(1)

# Initialize Spark (with minimal config for demo)
print("🚀 Initializing Spark...")
spark = SparkSession.builder \
    .appName("IncrementalLearningDemo") \
    .master("local[2]") \
    .config("spark.driver.memory", "2g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")  # Reduce console noise
print("✓ Spark initialized\n")

# ============================================================
# STEP 1: Generate Sample Data with Drift
# ============================================================
print("=" * 70)
print("STEP 1: Generating Sample Data")
print("=" * 70)

print("Creating electricity demand data...")
print("  - Days 1-100: Winter pattern (morning/evening peaks)")
print("  - Days 101-200: Summer pattern (afternoon peaks)")
print("  - Drift occurs at day 100\n")

np.random.seed(42)

def generate_demand(hour, temp, is_winter):
    """Generate electricity demand based on hour and temperature"""
    base = 100
    if is_winter:
        # Winter: peaks at 7-9 AM and 6-9 PM (heating)
        hour_effect = 30 * np.sin((hour - 8) * np.pi / 12)
        temp_effect = -0.5 * (temp - 20)  # Higher demand when colder
    else:
        # Summer: peaks at 12-6 PM (cooling)
        hour_effect = 40 * np.sin((hour - 14) * np.pi / 8)
        temp_effect = 0.8 * (temp - 20)  # Higher demand when hotter
    
    noise = np.random.normal(0, 5)
    return base + hour_effect + temp_effect + noise

# Generate 200 days of data
data = []
for day in range(200):
    is_winter = day < 100  # Drift at day 100
    for hour in range(24):
        temp = 15 + 10 * np.sin(day * np.pi / 180) + np.random.normal(0, 2)
        demand = generate_demand(hour, temp, is_winter)
        
        data.append({
            'day': day,
            'hour': hour,
            'temperature': temp,
            'day_of_week': day % 7,
            'is_weekend': int((day % 7) >= 5),
            'demand': demand
        })

df = spark.createDataFrame(pd.DataFrame(data))
print(f"✓ Generated {df.count()} records (200 days × 24 hours)\n")

# ============================================================
# STEP 2: Baseline Model (Shows Degradation)
# ============================================================
print("=" * 70)
print("STEP 2: Baseline Static Model")
print("=" * 70)

# Prepare features
assembler = VectorAssembler(
    inputCols=['hour', 'temperature', 'day_of_week', 'is_weekend'],
    outputCol='features'
)

df_features = assembler.transform(df)

# Split: Train on winter (days 0-99), test on summer (days 100-199)
train_data = df_features.filter(df_features.day < 100)
test_data = df_features.filter(df_features.day >= 100)

print(f"Training on winter data: {train_data.count()} records")
print(f"Testing on summer data: {test_data.count()} records\n")

# Train baseline model
print("Training Linear Regression model...")
lr = LinearRegression(featuresCol='features', labelCol='demand')
baseline_model = lr.fit(train_data)
print("✓ Model trained\n")

# Evaluate
evaluator = RegressionEvaluator(labelCol='demand', metricName='rmse')

train_pred = baseline_model.transform(train_data)
train_rmse = evaluator.evaluate(train_pred)

test_pred = baseline_model.transform(test_data)
test_rmse = evaluator.evaluate(test_pred)

degradation = ((test_rmse - train_rmse) / train_rmse) * 100

print("📊 BASELINE RESULTS:")
print(f"  Training RMSE (winter):  {train_rmse:.2f} MW ✓")
print(f"  Test RMSE (summer):      {test_rmse:.2f} MW ✗")
print(f"  Degradation:             {degradation:+.1f}% 😞")
print("\n❌ Static model fails when data patterns change!\n")

# ============================================================
# STEP 3: Incremental Learning (Shows Improvement)
# ============================================================
print("=" * 70)
print("STEP 3: Incremental Learning with Adaptation")
print("=" * 70)

print("Processing data in batches and retraining when drift detected...\n")

# Simulate batch processing
batch_size = 25  # 25 days per batch
batches = []
for i in range(0, 200, batch_size):
    batch = df_features.filter((df_features.day >= i) & (df_features.day < i + batch_size))
    batches.append(batch)

# Initial training on first 4 batches (winter data)
initial_data = df_features.filter(df_features.day < 100)
print("Training initial model on winter data...")
rf = RandomForestRegressor(featuresCol='features', labelCol='demand', 
                           numTrees=20, maxDepth=8, seed=42)
current_model = rf.fit(initial_data)
print("✓ Initial Random Forest model trained\n")

# Evaluate on winter data
winter_pred = current_model.transform(initial_data)
baseline_rmse = evaluator.evaluate(winter_pred)
print(f"Initial performance (winter): {baseline_rmse:.2f} MW\n")

# Process summer batches (batch 5 onwards)
print("Processing summer batches with drift detection...\n")

buffer = []  # Sliding window buffer
drift_threshold = baseline_rmse * 1.5  # Adaptive threshold

for batch_num, batch in enumerate(batches[4:], start=5):  # Start from batch 5 (summer)
    # Make predictions
    predictions = current_model.transform(batch)
    current_rmse = evaluator.evaluate(predictions)
    
    print(f"Batch {batch_num}: RMSE = {current_rmse:.2f} MW", end="")
    
    # Check for drift
    if current_rmse > drift_threshold:
        print(" 🚨 DRIFT DETECTED!")
        print("  → Triggering automatic retraining...")
        
        # Add to buffer
        buffer.append(batch)
        if len(buffer) > 3:
            buffer = buffer[-3:]  # Keep only recent 3 batches
        
        # Retrain on recent data
        recent_data = buffer[0]
        for b in buffer[1:]:
            recent_data = recent_data.union(b)
        
        print(f"  → Training on {recent_data.count()} recent records...")
        new_model = rf.fit(recent_data)
        
        # Evaluate new model
        new_pred = new_model.transform(batch)
        new_rmse = evaluator.evaluate(new_pred)
        
        improvement = ((current_rmse - new_rmse) / current_rmse) * 100
        print(f"  → New model RMSE: {new_rmse:.2f} MW")
        print(f"  → Improvement: {improvement:.1f}%")
        
        # Deploy if better
        if new_rmse < current_rmse:
            current_model = new_model
            drift_threshold = new_rmse * 1.5  # Update threshold
            print("  ✅ New model deployed!\n")
        else:
            print("  ⚠️ New model not better, keeping old model\n")
    else:
        print(" ✓")
        buffer.append(batch)
        if len(buffer) > 3:
            buffer = buffer[-3:]

# Final evaluation on all summer data
print("\n" + "=" * 70)
print("FINAL RESULTS")
print("=" * 70)

summer_data = df_features.filter(df_features.day >= 100)
final_pred = current_model.transform(summer_data)
final_rmse = evaluator.evaluate(final_pred)

overall_improvement = ((test_rmse - final_rmse) / test_rmse) * 100

print("\n📊 COMPARISON:")
print(f"  Static Model (baseline):     {test_rmse:.2f} MW")
print(f"  Adaptive Model (incremental): {final_rmse:.2f} MW")
print(f"\n🎉 IMPROVEMENT: {overall_improvement:.1f}%")

print("\n" + "=" * 70)
print("✅ DEMO COMPLETE!")
print("=" * 70)
print("\nKey Takeaway:")
print("  Incremental learning with automatic retraining maintains")
print("  performance even when data patterns change dramatically!")
print("\nFor full implementation, see src/ folder")
print("=" * 70 + "\n")

# Cleanup
spark.stop()
