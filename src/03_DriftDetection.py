# PHASE 3: Drift Detection

# Drift detection monitors model performance over time and alerts when the model starts failing. Think of it as a 'health monitor' for your ML model.
# 
# KEY CONCEPT:
# - When a model is working well: errors are LOW and STABLE
# - When drift occurs: errors INCREASE significantly
# - Goal: Detect this increase automatically!
# 
# APPROACHES WE'LL IMPLEMENT:
# 1. Performance-based: Monitor RMSE over time
# 2. Statistical tests: Detect distribution change
# 3. Sliding window: Compare recent vs baseline performance

# In[19]:


from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.functions import col, abs as spark_abs

class DriftDetector:
    """
    Detects concept drift by monitoring model performance over time.

    How it works:
    1. Establish baseline performance on initial training data
    2. Monitor performance on incoming batches of data
    3. Alert when performance degrades beyond threshold
    """

    def __init__(self, window_size=50, threshold_multiplier=2.0):
        """
        Parameters:
        -----------
        window_size: int
            Number of recent predictions to consider for drift detection (eg., 50 = last 50 records)
        threshold_multiplier: float
            How many standard deviations above baseline triggers drift (eg., 2.0 = alert when error is 2 std devs above baseline)
        """
        self.window_size = window_size
        self.threshold_multiplier = threshold_multiplier

        # will be set during baseline establishment
        self.baseline_rmse = None
        self.baseline_std = None
        self.drift_threshold = None

        # evaluator for calculating RMSE
        self.evaluator = RegressionEvaluator(
            labelCol='demand',
            predictionCol='prediction',
            metricName='rmse'
        )

        print(f"DriftDetector initialized")
        print(f"  Window size: {window_size} records")
        print(f"  Threshold multiplier: {threshold_multiplier}x std dev")

    def set_baseline(self, predictions):
        """
        Establish baseline performance on training/initial data.

        Parameters:
        -----------
        predictions: Spark DataFrame
            Predictions on training data (must have 'demand' and prediction' columns)
        """
        # calculate baseline RMSE
        self.baseline_rmse = self.evaluator.evaluate(predictions)

        # calculate standard deviation of errors
        errors_df = predictions.withColumn(
            'error',
            spark_abs(col('demand') - col('prediction'))
        )

        # get statistics
        stats = errors_df.agg({
            'error': 'stddev'
        }).collect()

        self.baseline_std = stats[0]['stddev(error)']

        # calculate drift threshold
        # threshold = baseline + (multiplier * std deviation)
        self.drift_threshold = self.baseline_rmse + (self.threshold_multiplier * self.baseline_std)

        print("\n" + "=" * 60)
        print("BASELINE ESTABLISHED")
        print("=" * 60)
        print(f"Baseline RMSE:     {self.baseline_rmse:.2f} MW")
        print(f"Error Std Dev:     {self.baseline_std:.2f} MW")
        print(f"Drift Threshold:   {self.drift_threshold:.2f} MW")
        print("-" * 60)
        print(f"🚨 Alert triggers if RMSE > {self.drift_threshold:.2f} MW")
        print("=" * 60)

        return {
            'baseline_rmse': self.baseline_rmse,
            'baseline_std': self.baseline_std,
            'threshold': self.drift_threshold
        }

    def detect_drift(self, predictions):
        """
        Check if recent predictions indicate drift.

        Parameters:
        -----------
        predictions: Spark DataFrame
            Recent predictions to evaluate

        Returns:
        --------
        dict with:
            - drift_detected: bool
            - current_rmse: float
            - threshold: float
            - severity: str ('none', 'warning', 'critical')
        """
        if self.baseline_rmse is None:
            raise ValueError("Must call set_baseline() first!")

        # calculate current RMSE
        current_rmse = self.evaluator.evaluate(predictions)

        # check if drift detected
        drift_detected = current_rmse > self.drift_threshold

        # calculate severity
        if current_rmse <= self.drift_threshold:
            severity = 'none'
        elif current_rmse <= self.drift_threshold:
            severity = 'warning'
        else:
            severity = 'critical'

        # calculate degradation percentage
        degradation = ((current_rmse - self.baseline_rmse) / self.baseline_rmse) * 100

        return {
            'drift_detected': drift_detected,
            'current_rmse': current_rmse,
            'baseline_rmse': self.baseline_rmse,
            'threshold': self.drift_threshold,
            'severity': severity,
            'degradation_percent': degradation
        }

print("DriftDetector class created!")

"""
What this does:

### Key Components:
1. `__init__`: Sets up parameters
   - `window_size`: How many records to look at (we'll use 50-100)
   - `threshold_multiplier`: How sensitive to be (2.0 = alert when 2× worse)

2. `set_baseline`: Learn what "normal" looks like
   - Calculate baseline RMSE on training data
   - Calculate standard deviation of errors
   - Set threshold = baseline + (multiplier × std dev)
   - Example: If baseline = 13.45 MW, std = 5 MW → threshold = 23.45 MW

3. `detect_drift`: Check if current performance is bad
   - Calculate RMSE on new batch of data
   - Compare to threshold
   - Return whether drift detected + severity

### The Math:
Drift Threshold = Baseline RMSE + (Multiplier × Std Dev)

Example:
- Baseline RMSE = 13.45 MW
- Std Dev = 5.0 MW
- Multiplier = 2.0
- Threshold = 13.45 + (2.0 × 5.0) = 23.45 MW

If new RMSE > 23.45 MW → DRIFT DETECTED! 🚨
"""


# In[20]:


# create detector instance
detector = DriftDetector(window_size=100, threshold_multiplier=1.5)

# establish baseline using training predictions
print("Establishing baseline on training data...\n")
train_predictions = model.transform(train_data_original)
baseline_stats = detector.set_baseline(train_predictions)


# In[21]:


# test on summer data (where drift happened!)
print("\n" + "=" * 70)
print("TESTING DRIFT DETECTION ON SUMMER DATA")
print("=" * 70)

test_predictions = model.transform(test_data_original)
result = detector.detect_drift(test_predictions)

print(f"\nCurrent RMSE:        {result['current_rmse']:.2f} MW")
print(f"Baseline RMSE:       {result['baseline_rmse']:.2f} MW")
print(f"Drift Threshold:     {result['threshold']:.2f} MW")
print(f"Degradation:         {result['degradation_percent']:.1f}%")
print(f"Severity:            {result['severity'].upper()}")

print("\n" + "-" * 70)
if result['drift_detected']:
    print("DRIFT DETECTED! Model performance has degraded significantly!")
    print("   → Recommendation: Retrain model with recent data")
else:
    print("No drift detected. Model performance is stable.")
print("=" * 70)


# In[22]:


print("\n" + "=" * 70)
print("SIMULATING STREAMING DRIFT DETECTION")
print("=" * 70)
print("\nProcessing data in batches to simulate real-time monitoring...\n")

# split test data into batches (simulate streaming)
batch_size = 50 # days
results_log = []

for batch_start in range(200, 365, batch_size):
    batch_end = min(batch_start + batch_size, 365)

    # get batch of data
    batch_data = spark_df.filter(
        (col('day_num') >= batch_start) & (col('day_num') < batch_end)
    )

    # make predictions
    batch_predictions = model.transform(batch_data)

    # detect drift
    result = detector.detect_drift(batch_predictions)

    # log results
    results_log.append({
        'batch_start': batch_start,
        'batch_end': batch_end,
        'rmse': result['current_rmse'],
        'drift_detected': result['drift_detected'],
        'severity': result['severity'],
        'degradation': result['degradation_percent']
    })

    # print results
    status = "DRIFT!" if result['drift_detected'] else "OK"
    print(f"Days {batch_start:3d}-{batch_end:3d} | RMSE: {result['current_rmse']:5.2f} MW | {status} | Severity: {result['severity']:8s}")

print("\n" + "=" * 70)
print(f"Summary: Drift detected in {sum(r['drift_detected'] for r in results_log)}/{len(results_log)} batches")
print("=" * 70)


# In[23]:


import matplotlib.pyplot as plt
import pandas as pd

# Convert results to DataFrame for plotting
results_df = pd.DataFrame(results_log)

# Create visualization
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

# Plot 1: RMSE over time with threshold
axes[0].plot(results_df['batch_start'], results_df['rmse'], 
             marker='o', linewidth=2, markersize=8, label='Batch RMSE', color='coral')
axes[0].axhline(y=baseline_stats['baseline_rmse'], 
                color='green', linestyle='-', linewidth=2, label='Baseline RMSE')
axes[0].axhline(y=baseline_stats['threshold'], 
                color='red', linestyle='--', linewidth=2, label='Drift Threshold')
axes[0].fill_between(results_df['batch_start'], 
                      baseline_stats['baseline_rmse'], 
                      baseline_stats['threshold'],
                      alpha=0.2, color='yellow', label='Warning Zone')
axes[0].fill_between(results_df['batch_start'],
                      baseline_stats['threshold'],
                      results_df['rmse'].max() + 5,
                      alpha=0.2, color='red', label='Drift Zone')

axes[0].set_xlabel('Day Number', fontsize=12)
axes[0].set_ylabel('RMSE (MW)', fontsize=12)
axes[0].set_title('Drift Detection Over Time - RMSE Monitoring', fontsize=14, fontweight='bold')
axes[0].legend(loc='upper left')
axes[0].grid(True, alpha=0.3)

# Plot 2: Degradation percentage
axes[1].bar(results_df['batch_start'], results_df['degradation'],
            width=40, color=['red' if d else 'green' for d in results_df['drift_detected']],
            edgecolor='black', alpha=0.7)
axes[1].axhline(y=0, color='black', linestyle='-', linewidth=1)
axes[1].set_xlabel('Day Number', fontsize=12)
axes[1].set_ylabel('Degradation from Baseline (%)', fontsize=12)
axes[1].set_title('Performance Degradation - Red bars indicate drift detected', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('drift_detection_monitoring.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ Visualization saved as 'drift_detection_monitoring.png'")


# In[24]:


from scipy import stats
import numpy as np

class AdvancedDriftDetector(DriftDetector):
    """
    Enhanced drift detector with multiple detection methods.
    Extends the basic DriftDetector with statistical tests.
    """

    def __init__(self, window_size=100, threshold_multiplier=1.5):
        super().__init__(window_size, threshold_multiplier)
        self.baseline_predictions = None

    def set_baseline(self, predictions):
        """Extended baseline to store prediction distributions"""
        # call parent method
        result = super().set_baseline(predictions)

        # store baseline predictions for statistical comparison
        self.baseline_predictions = predictions.select('prediction').toPandas()['prediction'].values

        return result

    def detect_drift_statistical(self, predictions):
        """
        Use statistical tests to detect distribution drift.

        Tests used:
        1. Kolmogorov-Smirnov test: Detects if distributions are different
        2. Mann-Whitney U test: Detects if medians are different
        """
        if self.baseline_predictions is None:
            raise ValueError("Must call set_baseline() first!")

        # get current predictions
        current_predictions = predictions.select('prediction').toPandas()['prediction'].values

        # kolmogorov-smirnov test
        # tests if two distributions are the same
        # p-value < 0.05 means distributions are significantly different
        ks_statistic, ks_pvalue = stats.ks_2samp(
            self.baseline_predictions,
            current_predictions
        )

        # mann-whitney U test
        # tests if two distributions have same median
        # p-value < 0.05 means medians are significantly different
        mw_statistic, mw_pvalue = stats.mannwhitneyu(
            self.baseline_predictions,
            current_predictions,
            alternative='two-sided'
        )

        # drift detected if either test shows significant difference
        drift_detected = (ks_pvalue < 0.05) or (mw_pvalue < 0.05)

        return {
            'drift_detected': drift_detected,
            'ks_statistic': ks_statistic,
            'ks_pvalue': ks_pvalue,
            'mw_statistic': mw_statistic,
            'mw_pvalue': mw_pvalue,
            'method': 'statistical'
        }

# test advanced detector
print("\n" + "=" * 70)
print("TESTING ADVANCED STATISTICAL DRIFT DETECTION")
print("=" * 70)

advanced_detector = AdvancedDriftDetector()
advanced_detector.set_baseline(train_predictions)

# test on summer data
stat_result = advanced_detector.detect_drift_statistical(test_predictions)

print(f"\nStatistical Test Results:")
print(f"   Kolmogorov-Smirnov p-value: {stat_result['ks_pvalue']:.6f}")
print(f"   Mann-Whitney U p-value:     {stat_result['mw_pvalue']:.6f}")
print(f"   (p-value < 0.05 indicates significant difference)")

print("\n" + "-" * 70)
if stat_result['drift_detected']:
    print("DRIFT DETECTED by statistical tests!")
    print("   Prediction distribution has changed significantly.")
else:
    print("No statistical drift detected.")
print("=" * 70)


# In[25]:


print("\n" + "=" * 70)
print("DRIFT DETECTION METHOD COMPARISON")
print("=" * 70)

# Method 1: Performance-based (RMSE threshold)
perf_result = detector.detect_drift(test_predictions)

# Method 2: Statistical tests
stat_result = advanced_detector.detect_drift_statistical(test_predictions)

# Create detailed comparison
print("\nMETHOD 1: PERFORMANCE-BASED DETECTION (RMSE Threshold)")
print("-" * 70)
print(f"   Baseline RMSE:           {perf_result['baseline_rmse']:.2f} MW")
print(f"   Current RMSE:            {perf_result['current_rmse']:.2f} MW")
print(f"   Drift Threshold:         {perf_result['threshold']:.2f} MW")
print(f"   Degradation:             {perf_result['degradation_percent']:.1f}%")
print(f"   Severity:                {perf_result['severity'].upper()}")

if perf_result['drift_detected']:
    print(f"   Status:                  🚨 DRIFT DETECTED")
    print(f"   Reason:                  RMSE exceeded threshold by {perf_result['current_rmse'] - perf_result['threshold']:.2f} MW")
else:
    print(f"   Status:                  NO DRIFT")

print("\nMETHOD 2: STATISTICAL DISTRIBUTION TESTS")
print("-" * 70)
print(f"   Kolmogorov-Smirnov Test:")
print(f"      Statistic:            {stat_result['ks_statistic']:.4f}")
print(f"      P-value:              {stat_result['ks_pvalue']:.6f}")
print(f"      Significant:          {'Yes (p < 0.05)' if stat_result['ks_pvalue'] < 0.05 else 'No (p ≥ 0.05)'}")

print(f"\n   Mann-Whitney U Test:")
print(f"      Statistic:            {stat_result['mw_statistic']:.0f}")
print(f"      P-value:              {stat_result['mw_pvalue']:.6f}")
print(f"      Significant:          {'Yes (p < 0.05)' if stat_result['mw_pvalue'] < 0.05 else 'No (p ≥ 0.05)'}")

if stat_result['drift_detected']:
    print(f"\n   Status:                  🚨 DRIFT DETECTED")
    print(f"   Reason:                  Prediction distribution changed significantly")
else:
    print(f"\n   Status:                  ✅ NO DRIFT")

# Summary table
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)

print(f"\n{'Detection Method':<30} {'Result':<15} {'Confidence':<25}")
print("-" * 70)

# Method 1
method1_result = "DRIFT" if perf_result['drift_detected'] else "✅ NO DRIFT"
method1_conf = f"{perf_result['degradation_percent']:.1f}% degradation"
print(f"{'Performance-Based (RMSE)':<30} {method1_result:<15} {method1_conf:<25}")

# Method 2
method2_result = "DRIFT" if stat_result['drift_detected'] else "✅ NO DRIFT"
method2_conf = f"p-value: {min(stat_result['ks_pvalue'], stat_result['mw_pvalue']):.6f}"
print(f"{'Statistical Tests':<30} {method2_result:<15} {method2_conf:<25}")

print("\n" + "=" * 70)

# Final verdict
if perf_result['drift_detected'] and stat_result['drift_detected']:
    print("CONSENSUS: Both methods agree - DRIFT DETECTED!")
    print("   → System is ROBUST: Multiple independent methods confirm drift")
    print("   → Recommendation: RETRAIN MODEL IMMEDIATELY")
elif perf_result['drift_detected'] or stat_result['drift_detected']:
    print("PARTIAL AGREEMENT: One method detected drift")
    print("   → Recommendation: Monitor closely, consider retraining")
else:
    print("CONSENSUS: Both methods agree - NO DRIFT")
    print("   → Model performance is stable")

print("=" * 70)

