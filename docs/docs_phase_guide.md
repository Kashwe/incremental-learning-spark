# Phase-by-Phase Guide

Complete explanation of what each phase does and how to run it.

---

## Overview

The project is organized into 5 sequential phases, each building on the previous one:

```
Phase 1: Data Generation
    ↓
Phase 2: Baseline Model
    ↓
Phase 3: Drift Detection
    ↓
Phase 4: Incremental Learning
    ↓
Phase 5: Streaming System
```

---

## 📊 Phase 1: Data Generation

### Purpose
Create synthetic electricity demand data with realistic concept drift.

### What It Does
- Generates 8,760 hourly records (365 days)
- Creates winter demand pattern (days 0-199)
- Creates summer demand pattern (days 200-365)
- Adds realistic noise and variations

### Key Features
- **Temperature simulation:** Seasonal variations
- **Demand patterns:** Different for winter vs summer
- **Drift point:** Day 200 (seasonal shift)

### Output Files
- `electricity_data.csv` (full dataset)
- Visualization: `concept_drift_visualization.png`

### How to Run
```bash
cd src
python 01_DataGeneration.py
```

### Runtime
~1 minute

### What You'll See
```
Generating electricity demand data...
✓ 8,760 records generated
✓ Drift introduced at day 200
✓ Data saved to electricity_data.csv
```

---

## 🤖 Phase 2: Baseline Model

### Purpose
Train a static model on winter data and evaluate on summer data to demonstrate degradation.

### What It Does
- Trains Linear Regression on days 0-199 (winter)
- Tests on days 200-365 (summer)
- Calculates RMSE before and after drift
- Creates performance visualizations

### Key Insights
- **Training RMSE:** 13.45 MW (good!)
- **Test RMSE:** 29.32 MW (degraded!)
- **Degradation:** 117.9% (more than doubled)

### Output Files
- `baseline_model_performance.png` (4-panel chart)
- `error_by_hour.png` (error distribution)

### How to Run
```bash
cd src
python 02_BaselineModel.py
```

### Runtime
~2 minutes

### What You'll See
```
Training baseline model...
Training RMSE: 13.45 MW
Testing on post-drift data...
Test RMSE: 29.32 MW
❌ Degradation: 117.9%
```

---

## 🔍 Phase 3: Drift Detection

### Purpose
Implement and validate multiple drift detection methods.

### What It Does
- **Method 1:** Performance-based (RMSE threshold)
- **Method 2:** Kolmogorov-Smirnov test (distribution comparison)
- **Method 3:** Mann-Whitney U test (median shift)
- Applies all 3 methods to detect drift

### Key Results
- All 3 methods agree: **DRIFT DETECTED** at batch 5
- KS test p-value: 0.029 (< 0.05) ✓
- MW test p-value: 0.005 (< 0.05) ✓
- RMSE degradation: 117.9% (> threshold) ✓

### Output Files
- `drift_detection_monitoring.png` (drift visualization)
- Console output with statistical test results

### How to Run
```bash
cd src
python 03_DriftDetection.py
```

### Runtime
~2 minutes

### What You'll See
```
Testing drift detection methods...

Batch 5:
  RMSE: 29.31 MW (Threshold: 24.56 MW)
  ❌ DRIFT DETECTED!
  
  KS Test: p=0.029 → DRIFT
  MW Test: p=0.005 → DRIFT
  
✓ Consensus: All methods agree!
```

---

## 🔄 Phase 4: Incremental Learning (MAIN SYSTEM)

### Purpose
Build the complete adaptive system with automatic drift detection and retraining.

### What It Does
- Processes data in batches (25 days each)
- Monitors performance continuously
- Detects drift automatically
- Retrains model on recent data when drift detected
- Deploys updated models without human intervention

### System Configuration
- **Model:** Random Forest (30 trees, depth 8)
- **Buffer Size:** 3 batches (sliding window)
- **Drift Threshold:** Adaptive (1.3× standard deviation)
- **Features:** Polynomial (hour², hour×temp, temp²)

### Key Results
- **Static Model:** 27.95 MW after drift
- **Adaptive System:** 15.37 MW after drift
- **Improvement:** 45.0% ✓
- **Drift Events:** 1 (detected at batch 5)
- **Retraining Events:** 2
- **Model Versions:** 2 deployed

### Batch-by-Batch Performance
```
Batch 1-4:  5.56 MW avg  ✓ (excellent)
Batch 5:    32.43 MW     ✗ (drift detected!)
  → Automatic retraining triggered
  → Model v2 deployed
Batch 6-8:  12.19 MW avg ✓ (good adaptation)
Batch 9-11: 18.91 MW avg ⚠ (some variance)
```

### Output Files
- `phase4_final_performance_analysis.png` (3-panel visualization)
- `incremental_learning_performance.png` (comparison chart)
- Performance logs in console

### How to Run
```bash
cd src
python 04_IncrementalLearning.py
```

### Runtime
~5 minutes

### What You'll See
```
Processing Batch 1...
RMSE: 5.66 MW ✓ No drift

Processing Batch 5...
RMSE: 32.43 MW
🚨 DRIFT DETECTED!
🔄 Triggering retraining...
   Training new model...
   ✅ New model is 52.9% better!
   Deploying model v2...

Processing Batch 6...
RMSE: 12.93 MW ✓ No drift (adapted!)

Final Results:
  45% improvement over static baseline!
```

---

## 🌊 Phase 5: Streaming System

### Purpose
Implement real-time streaming version for production deployment.

### What It Does
- Converts batch processing to streaming
- Processes files as they arrive
- Maintains all drift detection and retraining features
- Demonstrates production-ready architecture

### Configuration
- **Processing Mode:** Micro-batch
- **Trigger:** Every 3 seconds
- **Checkpoint:** Fault-tolerant recovery

### Output Files
- Streaming logs (JSON Lines format)
- Performance metrics

### How to Run
```bash
cd src
python 05_StreamingSystem.py
```

### Runtime
~60 seconds (processes all batches)

### What You'll See
```
🌊 Starting Spark Structured Streaming...

📥 NEW FILE ARRIVED: batch_01.csv
Processing batch 1...
RMSE: 5.66 MW ✓

📥 NEW FILE ARRIVED: batch_05.csv
Processing batch 5...
🚨 DRIFT DETECTED!
🔄 Automatic retraining...

✅ Streaming complete!
   Processed 11 batches
   Average RMSE: 15.37 MW
```

---

## 🎯 Running All Phases

### Sequential Execution (Recommended First Time)

```bash
cd src

# Phase 1: Generate data
python 01_DataGeneration.py

# Phase 2: Baseline
python 02_BaselineModel.py

# Phase 3: Drift detection
python 03_DriftDetection.py

# Phase 4: Incremental learning (MAIN)
python 04_IncrementalLearning.py

# Phase 5: Streaming (optional)
python 05_StreamingSystem.py
```

**Total Runtime:** ~10 minutes

### Quick Demo (Phase 4 Only)

```bash
cd src
python 04_IncrementalLearning.py
```

This runs the complete system and shows the 45% improvement!

---

## 📊 Expected Results Summary

| Phase | Key Output | Success Metric |
|-------|-----------|---------------|
| 1 | electricity_data.csv | 8,760 records generated |
| 2 | Baseline degradation | 117.9% degradation shown |
| 3 | Drift detection | 100% accuracy (all methods agree) |
| 4 | Adaptive system | 45% improvement achieved |
| 5 | Streaming | Consistent performance in real-time |

---

## 🐛 Troubleshooting

### "Module not found: pyspark"
```bash
pip install pyspark
```

### "File not found: electricity_data.csv"
Run Phase 1 first to generate the data.

### "Java not found"
Install Java 8 or 11, set JAVA_HOME.

### Out of memory
Reduce Spark memory:
```python
.config("spark.driver.memory", "2g")
```

---

## 📚 Next Steps

After running all phases:

1. **View Results:** Check `results/` folder for visualizations
2. **Read Analysis:** See `results/logs/performance_summary.txt`
3. **Understand Architecture:** Read `docs/architecture.md`
4. **Try Examples:** Run `examples/quick_demo.py`

---

## ✅ Completion Checklist

- [ ] Phase 1: Data generated
- [ ] Phase 2: Baseline degradation confirmed
- [ ] Phase 3: Drift detection validated
- [ ] Phase 4: Adaptive system works (45% improvement)
- [ ] Phase 5: Streaming version tested
- [ ] All visualizations created
- [ ] Results documented

---

**Questions?** See `docs/setup_guide.md` for installation help or `docs/architecture.md` for technical details.
