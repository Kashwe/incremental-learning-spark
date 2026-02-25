# PHASE 2: Baseline Model

# In[11]:


# prepare feature for ml
from pyspark.ml.feature import VectorAssembler

# define which columns are features (inputs to the model)
feature_cols = ['hour', 'temperature', 'day_of_week', 'is_weekend']

# VectorAssembler combines all features into a single vector column
assembler = VectorAssembler(
    inputCols=feature_cols, 
    outputCol='features'
)

# transform the data
data_with_features = assembler.transform(spark_df)

print("Features assembled")
print(f"\nFeature columns used: {feature_cols}")
print("\nSample with features column:")
data_with_features.select('hour', 'temperature', 'day_of_week', 'is_weekend', 'features', 'demand').show(5, truncate=False)


# In[12]:


# split data at day 200
train_data = data_with_features.filter(data_with_features.day_num < 200)
test_data = data_with_features.filter(data_with_features.day_num >= 200)

print("=" * 60)
print("DATA SPLIT")
print("=" * 60)
print(f"Training data (Winter - Days 0-199): {train_data.count()} records")
print(f"Testing data (Summer - Days 200+): {test_data.count()} record")
print("=" * 60)

# show sample from training data
print("\nSample from training data:")
train_data.select('day_num', 'hour', 'temperature', 'demand').show(5)

# show sample data from test data
print("\nSample from test data:")
test_data.select('day_num', 'hour', 'temperature', 'demand').show(5)


# In[14]:


from pyspark.ml.regression import LinearRegression
from pyspark.ml import Pipeline

# create linear regression model
lr = LinearRegression(
    featuresCol='features',  # input: our feature vector
    labelCol='demand',  # output: what we are predicting
    maxIter=10,  # no of training iterations
    regParam=0.01  # regularization (prevents overfitting)
)

# create a pipeline (assembler + model in one step)
pipeline = Pipeline(stages=[assembler, lr])

# Use the ORIGINAL train_data split (before assembler was applied)
# Split from spark_df instead of data_with_features
train_data_original = spark_df.filter(spark_df.day_num < 200)
test_data_original = spark_df.filter(spark_df.day_num >= 200)

print("Training the model on winter data...")
print("This may take 10-20 seconds...")

# train the model
model = pipeline.fit(train_data_original)

print("Model Training complete!")
print("\nModel coefficients (how features affect demand):")

# get the trained linear regression model
lr_model = model.stages[-1]  # last stage is the LinearRegression
coefficients = lr_model.coefficients
intercept = lr_model.intercept

for i, feature in enumerate(feature_cols):
    print(f"  {feature:15s}: {coefficients[i]:+.4f}")
print(f"  {'Intercept':15s}: {intercept:+.4f}")

"""
what this does?
- LinearRegression: Simple model that learns: 'demand= w1*hour + w2*temp + w3*day + w4*weekend + intercept'
- Pipeline: Combines feature assembly and model training in one
- Coefficients: show how each feature affects demand:
    - Positive = increases demand
    - Negative = decreases demand
    - Larger absolute value = stronger effect
"""


# In[15]:


from pyspark.ml.evaluation import RegressionEvaluator

# predict on training data
train_predictions = model.transform(train_data_original)

# evaluate on training data
evaluator = RegressionEvaluator(
    labelCol='demand',
    predictionCol='prediction',
    metricName='rmse'  # root mean squared error
)

train_rmse = evaluator.evaluate(train_predictions)

print("=" * 60)
print("TRAINING PERFORMANCE (Winter Data)")
print("=" * 60)
print(f"RMSE: {train_rmse:.2f} MW")
print("\nWhat does RMSE mean?")
print(f"  On average, predictions are off by ±{train_rmse:.2f} MW")
print("=" * 60)

# Show some predictions
print("\nSample Predictions on Training Data:")
train_predictions.select('day_num', 'hour', 'demand', 'prediction').show(10)


# In[16]:


# predict on test data
test_predictions = model.transform(test_data_original)

# evaluate on test data
test_rmse = evaluator.evaluate(test_predictions)

print("=" * 60)
print("TEST PERFORMANCE (Summer Data - AFTER DRIFT)")
print("=" * 60)
print(f"RMSE: {test_rmse:.2f} MW")
print(f"\nPerformance degradation: {((test_rmse - train_rmse) / train_rmse * 100):.1f}%")
print("=" * 60)

# Show some predictions
print("\nSample Predictions on Test Data:")
test_predictions.select('day_num', 'hour', 'demand', 'prediction').show(10)

# Compare
print("\n" + "=" * 60)
print("PERFORMANCE COMPARISON")
print("=" * 60)
print(f"Training RMSE (Winter):  {train_rmse:.2f} MW")
print(f"Test RMSE (Summer):      {test_rmse:.2f} MW")
print(f"Degradation:             {test_rmse - train_rmse:+.2f} MW ({((test_rmse - train_rmse) / train_rmse * 100):+.1f}%)")
print("=" * 60)


# In[17]:


# Convert predictions to pandas for easier plotting
train_pred_pd = train_predictions.select('day_num', 'hour', 'demand', 'prediction').toPandas()
test_pred_pd = test_predictions.select('day_num', 'hour', 'demand', 'prediction').toPandas()

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# Plot 1: Actual vs Predicted - Training Data
axes[0, 0].scatter(train_pred_pd['demand'], train_pred_pd['prediction'], alpha=0.3, s=10)
axes[0, 0].plot([train_pred_pd['demand'].min(), train_pred_pd['demand'].max()], 
                [train_pred_pd['demand'].min(), train_pred_pd['demand'].max()], 
                'r--', linewidth=2, label='Perfect Prediction')
axes[0, 0].set_xlabel('Actual Demand (MW)')
axes[0, 0].set_ylabel('Predicted Demand (MW)')
axes[0, 0].set_title(f'Training Data (Winter) - RMSE: {train_rmse:.2f} MW', fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Actual vs Predicted - Test Data
axes[0, 1].scatter(test_pred_pd['demand'], test_pred_pd['prediction'], alpha=0.3, s=10, color='orange')
axes[0, 1].plot([test_pred_pd['demand'].min(), test_pred_pd['demand'].max()], 
                [test_pred_pd['demand'].min(), test_pred_pd['demand'].max()], 
                'r--', linewidth=2, label='Perfect Prediction')
axes[0, 1].set_xlabel('Actual Demand (MW)')
axes[0, 1].set_ylabel('Predicted Demand (MW)')
axes[0, 1].set_title(f'Test Data (Summer) - RMSE: {test_rmse:.2f} MW ⚠️', fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Prediction Errors Over Time - Training
train_pred_pd['error'] = abs(train_pred_pd['demand'] - train_pred_pd['prediction'])
axes[1, 0].scatter(train_pred_pd['day_num'], train_pred_pd['error'], alpha=0.2, s=5)
axes[1, 0].axhline(y=train_rmse, color='r', linestyle='--', label=f'Average Error (RMSE)')
axes[1, 0].set_xlabel('Day Number')
axes[1, 0].set_ylabel('Prediction Error (MW)')
axes[1, 0].set_title('Prediction Errors - Training Data (Winter)', fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Prediction Errors Over Time - Test
test_pred_pd['error'] = abs(test_pred_pd['demand'] - test_pred_pd['prediction'])
axes[1, 1].scatter(test_pred_pd['day_num'], test_pred_pd['error'], alpha=0.2, s=5, color='orange')
axes[1, 1].axhline(y=test_rmse, color='r', linestyle='--', label=f'Average Error (RMSE)')
axes[1, 1].axvline(x=200, color='green', linestyle='--', linewidth=2, label='Drift Point')
axes[1, 1].set_xlabel('Day Number')
axes[1, 1].set_ylabel('Prediction Error (MW)')
axes[1, 1].set_title('Prediction Errors - Test Data (Summer) ⚠️', fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('baseline_model_performance.png', dpi=300, bbox_inches='tight')
plt.show()

print("Visualization saved as 'baseline_model_performance.png'")


# In[18]:


# group errors by hour to see which hours are most problematic
test_pred_pd['error'] = abs(test_pred_pd['demand'] - test_pred_pd['prediction'])
hourly_errors = test_pred_pd.groupby('hour')['error'].mean().sort_values(ascending=False)

print("=" * 60)
print("WORST PERFORMING HOURS (SUMMER DATA)")
print("=" * 60)
print("Hour | Average Error (MW)")
print("-" * 30)
for hour, error in hourly_errors.head(10).items():
    print(f"{hour:4d} | {error:6.2f}")
print("=" * 60)

# Visualize
plt.figure(figsize=(12, 6))
plt.bar(hourly_errors.index, hourly_errors.values, color='coral', edgecolor='black')
plt.xlabel('Hour of Day')
plt.ylabel('Average Prediction Error (MW)')
plt.title('Model Performance by Hour (Summer Data) - See where it fails!', fontweight='bold')
plt.grid(True, alpha=0.3, axis='y')
plt.xticks(range(0, 24))
plt.axhline(y=test_rmse, color='r', linestyle='--', label=f'Overall RMSE: {test_rmse:.2f}')
plt.legend()
plt.tight_layout()
plt.savefig('error_by_hour.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nSaved 'error_by_hour.png'")

