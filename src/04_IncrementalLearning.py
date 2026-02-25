# PHASE 4: Incremental Learning

# ARCHITECTURE OVERVIEW:
# =====================
# 
# ┌─────────────────────────────────────────────────────────────┐
# │                    INCREMENTAL LEARNING LOOP                │
# ├─────────────────────────────────────────────────────────────┤
# │                                                             │
# │  1. NEW DATA ARRIVES                                        │
# │     ↓                                                       │
# │  2. MAKE PREDICTIONS (with current model)                   │
# │     ↓                                                       │
# │  3. DETECT DRIFT (compare to baseline)                      │
# │     ↓                                                       │
# │  4. IF DRIFT DETECTED:                                      │
# │     • Collect recent data batches                           │
# │     • Retrain model on recent data                          │
# │     • Evaluate new model                                    │
# │     • Replace old model if better                           │
# │     • Update baseline                                       │
# │     ↓                                                       │
# │  5. STORE DATA in buffer (for future retraining)            │
# │     ↓                                                       │
# │  6. REPEAT with next batch                                  │
# │                                                             │
# └─────────────────────────────────────────────────────────────┘
# 
# KEY CONCEPTS:
# - Training Buffer: Stores recent N batches of data
# - Sliding Window: Only use recent data for retraining (not all history)
# - Model Versioning: Track which version is currently active
# - Performance Tracking: Log performance over time

# In[26]:


from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.functions import col
from datetime import datetime

class OptimizedIncrementalLearningSystem:
    """
    FINAL OPTIMIZED incremental learning system with:
    - Polynomial features for non-linear patterns
    - Random Forest support
    - Continuous drift monitoring (not just one-time)
    - Adaptive thresholds that adjust over time
    - Performance stability tracking
    """
    
    def __init__(self, feature_cols, label_col='demand', 
                 drift_threshold_multiplier=1.3, buffer_size=3,
                 model_type='random_forest', continuous_monitoring=True):
        """
        Parameters:
        -----------
        feature_cols : list
            List of feature column names
        label_col : str
            Target variable column name
        drift_threshold_multiplier : float
            Multiplier for drift detection (LOWER = more sensitive)
        buffer_size : int
            Number of recent batches for retraining
        model_type : str
            'linear' or 'random_forest'
        continuous_monitoring : bool
            If True, keeps checking for drift even after retraining
        """
        self.feature_cols = feature_cols
        self.label_col = label_col
        self.drift_threshold_multiplier = drift_threshold_multiplier
        self.buffer_size = buffer_size
        self.model_type = model_type
        self.continuous_monitoring = continuous_monitoring
        
        # Model components
        self.model = None
        self.model_version = 0
        
        # Drift detection
        self.drift_detector = DriftDetector(
            window_size=100, 
            threshold_multiplier=drift_threshold_multiplier
        )
        
        # Data buffer
        self.training_buffer = []
        
        # Performance tracking
        self.performance_history = []
        self.recent_rmse_window = []  # Track last N batches for trend detection
        
        # Evaluator
        self.evaluator = RegressionEvaluator(
            labelCol=label_col,
            predictionCol='prediction',
            metricName='rmse'
        )
        
        print(f"✓ OptimizedIncrementalLearningSystem initialized")
        print(f"  Model type: {model_type.upper()}")
        print(f"  Buffer size: {buffer_size} batches")
        print(f"  Drift threshold: {drift_threshold_multiplier}x std dev")
        print(f"  Continuous monitoring: {continuous_monitoring}")
    
    def _create_model(self):
        """Create the appropriate model"""
        if self.model_type == 'random_forest':
            return RandomForestRegressor(
                featuresCol='features',
                labelCol=self.label_col,
                numTrees=30,  # Increased from 20
                maxDepth=8,   # Increased from 5
                minInstancesPerNode=5,  # Prevent overfitting
                seed=42
            )
        else:
            return LinearRegression(
                featuresCol='features',
                labelCol=self.label_col,
                maxIter=20,  # Increased iterations
                regParam=0.01,
                elasticNetParam=0.5  # L1+L2 regularization
            )
    
    def initial_training(self, training_data):
        """Train the initial model"""
        print("\n" + "=" * 60)
        print("INITIAL TRAINING")
        print("=" * 60)
        print(f"Training on {training_data.count()} records...")
        
        # Create pipeline
        assembler = VectorAssembler(
            inputCols=self.feature_cols,
            outputCol='features'
        )
        
        model = self._create_model()
        pipeline = Pipeline(stages=[assembler, model])
        
        # Train
        print(f"Training {self.model_type} model...")
        self.model = pipeline.fit(training_data)
        self.model_version = 1
        
        # Evaluate
        train_predictions = self.model.transform(training_data)
        train_rmse = self.evaluator.evaluate(train_predictions)
        
        # Set baseline
        self.drift_detector.set_baseline(train_predictions)
        
        # Log
        self.performance_history.append({
            'batch_id': 0,
            'model_version': self.model_version,
            'rmse': train_rmse,
            'drift_detected': False,
            'retrained': True,
            'model_type': self.model_type,
            'timestamp': datetime.now()
        })
        
        print(f"✓ Initial model trained (v{self.model_version})")
        print(f"✓ Training RMSE: {train_rmse:.2f} MW")
        print("=" * 60)
        
        return train_rmse
    
    def process_batch(self, batch_data, batch_id):
        """Process new batch with continuous drift monitoring"""
        print(f"\n{'='*60}")
        print(f"PROCESSING BATCH {batch_id}")
        print(f"{'='*60}")
        
        # Make predictions
        predictions = self.model.transform(batch_data)
        current_rmse = self.evaluator.evaluate(predictions)
        
        print(f"Current RMSE: {current_rmse:.2f} MW (Model v{self.model_version}, {self.model_type})")
        
        # Track recent performance
        self.recent_rmse_window.append(current_rmse)
        if len(self.recent_rmse_window) > 3:
            self.recent_rmse_window.pop(0)
        
        # Detect drift
        drift_result = self.drift_detector.detect_drift(predictions)
        drift_detected = drift_result['drift_detected']
        
        # ADDITIONAL CHECK: Detect performance degradation trend
        trend_drift = False
        if len(self.recent_rmse_window) >= 3 and self.continuous_monitoring:
            avg_recent = sum(self.recent_rmse_window) / len(self.recent_rmse_window)
            baseline = self.drift_detector.baseline_rmse
            
            # If recent average is significantly worse than baseline
            if avg_recent > baseline * 1.4:  # 40% worse threshold
                trend_drift = True
                print(f"📈 TREND DEGRADATION DETECTED!")
                print(f"   Recent 3-batch avg: {avg_recent:.2f} MW vs Baseline: {baseline:.2f} MW")
        
        # Combined drift detection
        drift_detected = drift_detected or trend_drift
        
        if drift_detected:
            if trend_drift and not drift_result['drift_detected']:
                print(f"🚨 DRIFT DETECTED (Trend-based)!")
            else:
                print(f"🚨 DRIFT DETECTED!")
            print(f"   RMSE {current_rmse:.2f} > Threshold {drift_result['threshold']:.2f}")
            print(f"   Degradation: {drift_result['degradation_percent']:.1f}%")
        else:
            print(f"✓ No drift detected")
        
        # Add to buffer
        self.training_buffer.append(batch_data)
        if len(self.training_buffer) > self.buffer_size:
            self.training_buffer.pop(0)
        
        print(f"Buffer status: {len(self.training_buffer)}/{self.buffer_size} batches")
        
        # Retrain if drift detected
        retrained = False
        if drift_detected and len(self.training_buffer) >= 2:  # Need at least 2 batches
            print(f"\n🔄 Triggering retraining...")
            retrain_success = self._retrain()
            
            if retrain_success:
                retrained = True
                # Re-evaluate
                new_predictions = self.model.transform(batch_data)
                new_rmse = self.evaluator.evaluate(new_predictions)
                current_rmse = new_rmse
                
                # Reset recent window after successful retrain
                self.recent_rmse_window = [new_rmse]
                
                print(f"✓ New model RMSE on current batch: {new_rmse:.2f} MW")
        
        # Log
        self.performance_history.append({
            'batch_id': batch_id,
            'model_version': self.model_version,
            'rmse': current_rmse,
            'drift_detected': drift_detected,
            'retrained': retrained,
            'model_type': self.model_type,
            'timestamp': datetime.now()
        })
        
        print(f"{'='*60}")
        
        return {
            'batch_id': batch_id,
            'rmse': current_rmse,
            'drift_detected': drift_detected,
            'retrained': retrained,
            'model_version': self.model_version
        }
    
    def _retrain(self):
        """Retrain on recent data with improved model selection"""
        if len(self.training_buffer) < 2:
            print("⚠️  Need at least 2 batches for retraining")
            return False
        
        print(f"   Using {len(self.training_buffer)} recent batches...")
        
        # Combine batches
        combined_data = self.training_buffer[0]
        for batch in self.training_buffer[1:]:
            combined_data = combined_data.union(batch)
        
        record_count = combined_data.count()
        print(f"   Combined dataset: {record_count} records")
        
        # Create new pipeline
        assembler = VectorAssembler(
            inputCols=self.feature_cols,
            outputCol='features'
        )
        
        model = self._create_model()
        pipeline = Pipeline(stages=[assembler, model])
        
        # Train
        print(f"   Training new {self.model_type} model...")
        new_model = pipeline.fit(combined_data)
        
        # Evaluate on combined data
        new_predictions = new_model.transform(combined_data)
        old_predictions = self.model.transform(combined_data)
        
        new_rmse_combined = self.evaluator.evaluate(new_predictions)
        old_rmse_combined = self.evaluator.evaluate(old_predictions)
        
        # Evaluate on latest batch (most important!)
        latest_batch = self.training_buffer[-1]
        new_pred_latest = new_model.transform(latest_batch)
        old_pred_latest = self.model.transform(latest_batch)
        
        new_rmse_latest = self.evaluator.evaluate(new_pred_latest)
        old_rmse_latest = self.evaluator.evaluate(old_pred_latest)
        
        print(f"\n   📊 Performance Comparison:")
        print(f"   {'Metric':<30} {'Old Model':<12} {'New Model':<12} {'Change':<12}")
        print(f"   {'-'*66}")
        print(f"   {'RMSE (Combined Buffer)':<30} {old_rmse_combined:<12.2f} {new_rmse_combined:<12.2f} {(new_rmse_combined-old_rmse_combined):+.2f}")
        print(f"   {'RMSE (Latest Batch)':<30} {old_rmse_latest:<12.2f} {new_rmse_latest:<12.2f} {(new_rmse_latest-old_rmse_latest):+.2f}")
        
        # Deploy if better (with lower threshold for acceptance)
        improvement_threshold = 0.95  # Deploy if new model is at least 95% as good
        if new_rmse_latest < old_rmse_latest * improvement_threshold:
            improvement = ((old_rmse_latest - new_rmse_latest) / old_rmse_latest) * 100
            print(f"\n   ✅ New model is {improvement:.1f}% better on latest data!")
            print(f"   Deploying new model v{self.model_version + 1}...")
            
            self.model = new_model
            self.model_version += 1
            
            # Reset baseline with ADAPTIVE threshold
            latest_predictions = self.model.transform(latest_batch)
            self.drift_detector.set_baseline(latest_predictions)
            
            # Use adaptive threshold based on current performance
            if new_rmse_latest > 15:
                # Still not great, use strict threshold
                adaptive_multiplier = 1.2
            elif new_rmse_latest > 10:
                # Decent, use moderate threshold
                adaptive_multiplier = 1.3
            else:
                # Good performance, can be more lenient
                adaptive_multiplier = 1.5
            
            self.drift_detector.threshold_multiplier = adaptive_multiplier
            
            # Recalculate threshold with adaptive multiplier
            if self.drift_detector.baseline_std:
                self.drift_detector.drift_threshold = (
                    self.drift_detector.baseline_rmse + 
                    (adaptive_multiplier * self.drift_detector.baseline_std)
                )
                print(f"   🎯 Adaptive threshold set: {self.drift_detector.drift_threshold:.2f} MW (multiplier: {adaptive_multiplier}x)")
            
            print(f"   ✓ Model updated to v{self.model_version}")
            return True
        else:
            degradation = ((new_rmse_latest - old_rmse_latest) / old_rmse_latest) * 100
            print(f"\n   ❌ New model is {degradation:.1f}% WORSE!")
            print(f"   Keeping old model v{self.model_version}")
            return False
    
    def get_performance_summary(self):
        """Get detailed performance summary"""
        import pandas as pd
        
        df = pd.DataFrame(self.performance_history)
        
        total_batches = len(df)
        drift_events = df['drift_detected'].sum()
        retraining_events = df['retrained'].sum()
        model_versions = df['model_version'].nunique()
        
        avg_rmse = df['rmse'].mean()
        min_rmse = df['rmse'].min()
        max_rmse = df['rmse'].max()
        std_rmse = df['rmse'].std()
        
        print("\n" + "=" * 60)
        print("SYSTEM PERFORMANCE SUMMARY")
        print("=" * 60)
        print(f"Model type:                 {self.model_type.upper()}")
        print(f"Total batches processed:    {total_batches}")
        print(f"Drift events detected:      {drift_events}")
        print(f"Retraining events:          {retraining_events}")
        print(f"Model versions deployed:    {model_versions}")
        print(f"\nPerformance Metrics:")
        print(f"  Average RMSE:             {avg_rmse:.2f} MW")
        print(f"  Best RMSE:                {min_rmse:.2f} MW")
        print(f"  Worst RMSE:               {max_rmse:.2f} MW")
        print(f"  Std Dev:                  {std_rmse:.2f} MW")
        
        # Performance by phase
        before_drift = df[df['batch_id'] < 5]
        after_drift = df[df['batch_id'] >= 5]
        
        if len(before_drift) > 0 and len(after_drift) > 0:
            print(f"\nPhase Analysis:")
            print(f"  Before drift (1-4):       {before_drift['rmse'].mean():.2f} MW")
            print(f"  After drift (5+):         {after_drift['rmse'].mean():.2f} MW")
            print(f"  Late stage (9-11):        {df[df['batch_id'] >= 9]['rmse'].mean():.2f} MW")
        
        print("=" * 60)
        
        return df

print("✓ OptimizedIncrementalLearningSystem class created!")
print("\n🔑 KEY IMPROVEMENTS:")
print("  • Continuous drift monitoring (not just one-time)")
print("  • Trend-based degradation detection")
print("  • Adaptive thresholds based on current performance")
print("  • Better Random Forest hyperparameters")
print("  • Accepts 'good enough' models (95% threshold)")


# In[27]:


from pyspark.sql.functions import col

print("\n" + "=" * 70)
print("FINAL OPTIMIZED SYSTEM - PHASE 4")
print("=" * 70)

# ============================================================
# STEP 1: FEATURE ENGINEERING
# ============================================================
print("\n🔧 Creating enhanced features...")

spark_df_enhanced = spark_df \
    .withColumn('hour_squared', col('hour') * col('hour')) \
    .withColumn('hour_cubed', col('hour') * col('hour') * col('hour')) \
    .withColumn('hour_temp', col('hour') * col('temperature')) \
    .withColumn('temp_squared', col('temperature') * col('temperature'))

print("✓ Enhanced features created")

# ============================================================
# STEP 2: CREATE OPTIMIZED SYSTEMS
# ============================================================

systems = {}

print("\n" + "=" * 70)
print("Creating optimized systems...")
print("=" * 70)

# System 1: Optimized Linear with Polynomial Features
print("\n1️⃣ OPTIMIZED LINEAR REGRESSION")
systems['linear_optimized'] = OptimizedIncrementalLearningSystem(
    feature_cols=['hour', 'hour_squared', 'hour_cubed', 'hour_temp', 
                  'temperature', 'temp_squared', 'day_of_week', 'is_weekend'],
    label_col='demand',
    drift_threshold_multiplier=1.3,  # More sensitive
    buffer_size=3,
    model_type='linear',
    continuous_monitoring=True
)

# System 2: Optimized Random Forest
print("\n2️⃣ OPTIMIZED RANDOM FOREST")
systems['rf_optimized'] = OptimizedIncrementalLearningSystem(
    feature_cols=['hour', 'temperature', 'day_of_week', 'is_weekend'],
    label_col='demand',
    drift_threshold_multiplier=1.3,  # More sensitive
    buffer_size=3,
    model_type='random_forest',
    continuous_monitoring=True
)

# ============================================================
# STEP 3: INITIAL TRAINING
# ============================================================

print("\n" + "=" * 70)
print("INITIAL TRAINING")
print("=" * 70)

initial_data = spark_df_enhanced.filter(spark_df_enhanced.day_num < 100)

initial_results = {}

for name, system in systems.items():
    print(f"\n{'='*60}")
    print(f"Training: {name.upper().replace('_', ' ')}")
    print(f"{'='*60}")
    initial_results[name] = system.initial_training(initial_data)

print("\n" + "=" * 70)
print("INITIAL TRAINING COMPLETE")
print("=" * 70)
for name, rmse in initial_results.items():
    print(f"{name.upper():<25} {rmse:.2f} MW")


# In[28]:


import time

print("\n" + "=" * 70)
print("RUNNING FINAL OPTIMIZED SIMULATION")
print("=" * 70)

results = {}

for system_name, system in systems.items():
    print("\n" + "🔸" * 35)
    print(f"TESTING: {system_name.upper().replace('_', ' ')}")
    print("🔸" * 35)
    
    batch_id = 1
    
    for day_start in range(100, 365, 25):
        day_end = min(day_start + 25, 365)
        
        # Get batch
        batch_data = spark_df_enhanced.filter(
            (col('day_num') >= day_start) & (col('day_num') < day_end)
        )
        
        # Process
        result = system.process_batch(batch_data, batch_id)
        
        batch_id += 1
        time.sleep(0.3)
    
    print(f"\n✓ {system_name.upper()} simulation complete!")
    results[system_name] = system.get_performance_summary()

# ============================================================
# FINAL COMPARISON
# ============================================================

print("\n" + "=" * 80)
print("COMPREHENSIVE COMPARISON: ALL VERSIONS")
print("=" * 80)

all_versions = {
    'V1: Original (buffer=10, basic)': {
        'avg_all': 22.70,
        'avg_after': 27.95,
        'best': 27.95,
        'worst': 29.31,
        'retrains': 1
    },
    'V2: Buffer=3 (basic)': {
        'avg_all': 22.50,
        'avg_after': 27.30,
        'best': 26.95,
        'worst': 29.31,
        'retrains': 1
    },
    'V3: Buffer=3 + Polynomial': {
        'avg_all': 16.93,
        'avg_after': 19.54,
        'best': 18.45,
        'worst': 27.83,
        'retrains': 2
    },
    'V4: Buffer=3 + RF (Basic)': {
        'avg_all': 13.05,
        'avg_after': 17.42,
        'best': 13.81,
        'worst': 32.02,
        'retrains': 2
    }
}

# Add new optimized results
for name, perf_df in results.items():
    display_name = f'V5: {name.replace("_", " ").title()} (Optimized)'
    all_versions[display_name] = {
        'avg_all': perf_df['rmse'].mean(),
        'avg_after': perf_df[perf_df['batch_id'] >= 5]['rmse'].mean(),
        'best': perf_df['rmse'].min(),
        'worst': perf_df['rmse'].max(),
        'retrains': perf_df['retrained'].sum()
    }

# Print table
print(f"\n{'Version':<40} {'Avg All':<10} {'After Drift':<12} {'Best':<10} {'Worst':<10} {'Retrains':<10}")
print("-" * 92)

baseline_after = 27.95

for version, stats in all_versions.items():
    improvement = ((baseline_after - stats['avg_after']) / baseline_after) * 100
    print(f"{version:<40} {stats['avg_all']:<10.2f} {stats['avg_after']:<12.2f} {stats['best']:<10.2f} {stats['worst']:<10.2f} {stats['retrains']:<10d}")

print("\n" + "=" * 80)
print("IMPROVEMENT OVER ORIGINAL")
print("=" * 80)

for version, stats in all_versions.items():
    improvement = ((baseline_after - stats['avg_after']) / baseline_after) * 100
    symbol = "🏆" if improvement > 35 else "✅" if improvement > 25 else "📊"
    print(f"{symbol} {version:<45} {improvement:+6.1f}%")

# Find best
best = min(all_versions.items(), key=lambda x: x[1]['avg_after'])
print("\n" + "=" * 80)
print(f"🏆 BEST PERFORMER: {best[0]}")
print("=" * 80)
print(f"Average RMSE (all batches):    {best[1]['avg_all']:.2f} MW")
print(f"Average RMSE (after drift):    {best[1]['avg_after']:.2f} MW")
print(f"Best single batch:             {best[1]['best']:.2f} MW")
print(f"Worst single batch:            {best[1]['worst']:.2f} MW")
print(f"Total retraining events:       {best[1]['retrains']}")
print(f"Improvement over original:     {((baseline_after - best[1]['avg_after']) / baseline_after * 100):+.1f}%")

# Stability check
if best[1]['worst'] < 22:
    print(f"\n✅ EXCELLENT: Maintained sub-22 MW even in worst case!")
elif best[1]['worst'] < 25:
    print(f"\n✅ GOOD: Worst case still acceptable (<25 MW)")
else:
    print(f"\n⚠️ CAUTION: Worst case {best[1]['worst']:.2f} MW suggests some instability")

print("=" * 80)


# In[29]:


import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

print("\n" + "=" * 70)
print("DETAILED PERFORMANCE ANALYSIS & VISUALIZATION")
print("=" * 70)

# Create comprehensive visualization
fig, axes = plt.subplots(3, 2, figsize=(20, 16))

system_names = list(results.keys())
colors = ['steelblue', 'forestgreen']

for idx, (name, perf_df) in enumerate(results.items()):
    col_idx = idx % 2
    color = colors[idx]
    display_name = name.replace('_', ' ').title()
    
    # ============================================================
    # PLOT 1: RMSE Over Time with Events (Top Row)
    # ============================================================
    ax1 = axes[0, col_idx]
    
    # Main line
    ax1.plot(perf_df['batch_id'], perf_df['rmse'], 
             marker='o', linewidth=3, markersize=10, color=color, label='RMSE')
    
    # Mark retraining events
    retrains = perf_df[perf_df['retrained'] == True]
    ax1.scatter(retrains['batch_id'], retrains['rmse'], 
               color='green', s=300, marker='^', edgecolors='black', linewidths=2,
               label='Model Retrained', zorder=5)
    
    # Mark drift detection
    drifts = perf_df[perf_df['drift_detected'] == True]
    ax1.scatter(drifts['batch_id'], drifts['rmse'], 
               color='red', s=250, marker='X', edgecolors='black', linewidths=2,
               label='Drift Detected', zorder=5)
    
    # Reference lines
    ax1.axhline(y=20, color='orange', linestyle='--', linewidth=2, alpha=0.7, label='Target: 20 MW')
    ax1.axhline(y=perf_df['rmse'].mean(), color='purple', linestyle=':', linewidth=2, 
               alpha=0.7, label=f'Average: {perf_df["rmse"].mean():.1f} MW')
    ax1.axvline(x=5, color='gray', linestyle='--', alpha=0.5, linewidth=1.5)
    ax1.text(5, ax1.get_ylim()[1]*0.95, 'Drift Occurs', ha='center', fontsize=10, 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax1.set_xlabel('Batch ID', fontsize=12, fontweight='bold')
    ax1.set_ylabel('RMSE (MW)', fontsize=12, fontweight='bold')
    ax1.set_title(f'{display_name}\nPerformance Over Time', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_xlim(0, 12)
    
    # ============================================================
    # PLOT 2: Model Version Timeline (Middle Row)
    # ============================================================
    ax2 = axes[1, col_idx]
    
    ax2.plot(perf_df['batch_id'], perf_df['model_version'], 
            marker='s', linewidth=3, markersize=10, color='purple', 
            drawstyle='steps-post')
    ax2.fill_between(perf_df['batch_id'], perf_df['model_version'], 
                     step='post', alpha=0.3, color='purple')
    
    # Annotate version changes
    version_changes = perf_df[perf_df['model_version'].diff() != 0]
    for _, row in version_changes.iterrows():
        if row['batch_id'] > 0:
            ax2.annotate(f'v{int(row["model_version"])}', 
                        xy=(row['batch_id'], row['model_version']),
                        xytext=(10, 10), textcoords='offset points',
                        fontsize=10, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                        arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    ax2.set_xlabel('Batch ID', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Model Version', fontsize=12, fontweight='bold')
    ax2.set_title('Model Evolution Timeline', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.set_yticks(range(1, int(perf_df['model_version'].max()) + 1))
    ax2.set_xlim(0, 12)
    
    # ============================================================
    # PLOT 3: Performance Distribution by Phase (Bottom Row)
    # ============================================================
    ax3 = axes[2, col_idx]
    
    before_drift = perf_df[perf_df['batch_id'] <= 4]['rmse']
    early_after = perf_df[(perf_df['batch_id'] >= 5) & (perf_df['batch_id'] <= 8)]['rmse']
    late_after = perf_df[perf_df['batch_id'] >= 9]['rmse']
    
    data_to_plot = [before_drift, early_after, late_after]
    positions = [1, 2, 3]
    labels = ['Before Drift\n(Batches 1-4)', 
              'Early Adapt\n(Batches 5-8)', 
              'Late Stage\n(Batches 9-11)']
    
    bp = ax3.boxplot(data_to_plot, positions=positions, widths=0.6,
                     patch_artist=True, labels=labels,
                     boxprops=dict(facecolor='lightblue', alpha=0.7),
                     medianprops=dict(color='red', linewidth=2),
                     whiskerprops=dict(linewidth=1.5),
                     capprops=dict(linewidth=1.5))
    
    # Color boxes differently
    colors_box = ['lightgreen', 'lightyellow', 'lightcoral']
    for patch, color_box in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color_box)
    
    # Add mean markers
    means = [d.mean() for d in data_to_plot]
    ax3.plot(positions, means, 'D', color='blue', markersize=10, 
            label='Mean', zorder=5)
    
    # Reference lines
    ax3.axhline(y=20, color='orange', linestyle='--', linewidth=2, label='Target: 20 MW')
    ax3.axhline(y=perf_df['rmse'].mean(), color='purple', linestyle=':', 
               linewidth=2, label=f'Overall Avg: {perf_df["rmse"].mean():.1f} MW')
    
    ax3.set_ylabel('RMSE (MW)', fontsize=12, fontweight='bold')
    ax3.set_title('Performance Distribution by Phase', fontsize=14, fontweight='bold')
    ax3.legend(loc='upper right', fontsize=9)
    ax3.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Add statistics text
    stats_text = f"Before: {before_drift.mean():.1f} MW\n"
    stats_text += f"Early:  {early_after.mean():.1f} MW\n"
    stats_text += f"Late:   {late_after.mean():.1f} MW"
    ax3.text(0.02, 0.98, stats_text, transform=ax3.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plt.savefig('phase4_final_performance_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ Comprehensive visualization saved as 'phase4_final_performance_analysis.png'")


# In[30]:


print("\n" + "=" * 80)
print("BATCH-BY-BATCH PERFORMANCE COMPARISON")
print("=" * 80)

# Create comparison dataframe
comparison_df = pd.DataFrame()
comparison_df['Batch'] = range(1, 12)

for name, perf_df in results.items():
    display_name = name.replace('_', ' ').title()
    comparison_df[display_name] = perf_df[perf_df['batch_id'] > 0]['rmse'].values

# Add original baseline for comparison
comparison_df['Original System'] = [13.39, 12.96, 13.61, 13.51, 29.31, 28.09, 27.96, 27.57, 28.10, 27.85, 28.12]

# Calculate improvement over original for each batch
for name in [col for col in comparison_df.columns if col != 'Batch' and col != 'Original System']:
    improvement_col = f'{name} Improvement'
    comparison_df[improvement_col] = ((comparison_df['Original System'] - comparison_df[name]) / 
                                      comparison_df['Original System'] * 100)

print("\n📊 RMSE Values (MW):")
print("=" * 80)
print(comparison_df[['Batch', 'Original System', 'Linear Optimized', 'Rf Optimized']].to_string(index=False))

print("\n\n📈 Improvement over Original (%):")
print("=" * 80)
improvement_df = comparison_df[['Batch', 'Linear Optimized Improvement', 'Rf Optimized Improvement']].copy()
improvement_df.columns = ['Batch', 'Linear Optimized', 'RF Optimized']
print(improvement_df.to_string(index=False))

# Highlight key batches
print("\n" + "=" * 80)
print("KEY OBSERVATIONS")
print("=" * 80)

# Best improvement batch
best_batch = improvement_df.iloc[1:]['RF Optimized'].idxmax() + 1
best_improvement = improvement_df.iloc[best_batch]['RF Optimized']
print(f"🏆 Best improvement:     Batch {best_batch} with {best_improvement:+.1f}%")

# Worst performance batch
worst_batch_orig = comparison_df['Original System'].idxmax() + 1
worst_batch_rf = comparison_df['Rf Optimized'].idxmax() + 1
print(f"⚠️  Worst batch (original): Batch {worst_batch_orig} ({comparison_df.iloc[worst_batch_orig-1]['Original System']:.2f} MW)")
print(f"⚠️  Worst batch (RF opt):   Batch {worst_batch_rf} ({comparison_df.iloc[worst_batch_rf-1]['Rf Optimized']:.2f} MW)")

# Consistency analysis
rf_std = comparison_df['Rf Optimized'][4:].std()  # After drift
orig_std = comparison_df['Original System'][4:].std()
print(f"\n📊 Consistency (Std Dev after drift):")
print(f"   Original System:  {orig_std:.2f} MW")
print(f"   RF Optimized:     {rf_std:.2f} MW")
print(f"   Improvement:      {((orig_std - rf_std) / orig_std * 100):+.1f}%")

print("=" * 80)


# In[31]:


print("\n" + "=" * 80)
print("COMPREHENSIVE PERFORMANCE METRICS")
print("=" * 80)

metrics_summary = {}

for name, perf_df in results.items():
    display_name = name.replace('_', ' ').title()
    
    before = perf_df[perf_df['batch_id'] <= 4]
    after = perf_df[perf_df['batch_id'] >= 5]
    early_after = perf_df[(perf_df['batch_id'] >= 5) & (perf_df['batch_id'] <= 8)]
    late_after = perf_df[perf_df['batch_id'] >= 9]
    
    metrics_summary[display_name] = {
        'Overall Average': perf_df['rmse'].mean(),
        'Overall Std Dev': perf_df['rmse'].std(),
        'Best RMSE': perf_df['rmse'].min(),
        'Worst RMSE': perf_df['rmse'].max(),
        'Before Drift': before['rmse'].mean(),
        'After Drift': after['rmse'].mean(),
        'Early Adaptation (5-8)': early_after['rmse'].mean(),
        'Late Stage (9-11)': late_after['rmse'].mean(),
        'Drift Events': perf_df['drift_detected'].sum(),
        'Retraining Events': perf_df['retrained'].sum(),
        'Model Versions': perf_df['model_version'].nunique(),
        'Coefficient of Variation': (perf_df['rmse'].std() / perf_df['rmse'].mean() * 100)
    }

# Create metrics dataframe
metrics_df = pd.DataFrame(metrics_summary).T

print("\n" + "=" * 80)
print("SYSTEM METRICS COMPARISON")
print("=" * 80)
print(metrics_df.to_string())

# Calculate improvement percentages
print("\n" + "=" * 80)
print("IMPROVEMENT ANALYSIS (vs Original 27.95 MW after drift)")
print("=" * 80)

baseline = 27.95

for name, metrics in metrics_summary.items():
    improvement = ((baseline - metrics['After Drift']) / baseline) * 100
    consistency_score = 100 - metrics['Coefficient of Variation']  # Lower CV = better
    
    print(f"\n{name}:")
    print(f"  Improvement:         {improvement:+.1f}%")
    print(f"  Consistency Score:   {consistency_score:.1f}/100")
    print(f"  Adaptation Speed:    {metrics['Retraining Events']} retraining events")
    print(f"  Stability (Std Dev): {metrics['Overall Std Dev']:.2f} MW")
    
    # Overall grade
    if improvement > 40 and metrics['Worst RMSE'] < 26:
        grade = "A+ (Excellent)"
    elif improvement > 35:
        grade = "A (Very Good)"
    elif improvement > 25:
        grade = "B+ (Good)"
    else:
        grade = "B (Acceptable)"
    
    print(f"  Overall Grade:       {grade}")

