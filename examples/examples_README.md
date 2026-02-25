# Examples

Quick-start examples to understand and run the Incremental Learning System.

---

## 🚀 Quick Demo (5 minutes)

**File:** `quick_demo.py`

**What it shows:**
- Generates sample data with concept drift
- Trains baseline model (shows degradation)
- Applies incremental learning (shows improvement)
- Complete working example in one script!

**How to run:**
```bash
cd examples
python quick_demo.py
```

**Expected output:**
```
INCREMENTAL LEARNING SYSTEM - QUICK DEMO
==========================================

STEP 1: Generating Sample Data
✓ Generated 4800 records

STEP 2: Baseline Static Model
Training RMSE:    13.45 MW ✓
Test RMSE:        28.73 MW ✗
Degradation:      +113.7% 😞
❌ Static model fails when data patterns change!

STEP 3: Incremental Learning with Adaptation
Batch 5: RMSE = 31.24 MW 🚨 DRIFT DETECTED!
  → Triggering automatic retraining...
  → New model RMSE: 16.82 MW
  → Improvement: 46.2%
  ✅ New model deployed!

Batch 6: RMSE = 15.43 MW ✓
Batch 7: RMSE = 14.89 MW ✓
Batch 8: RMSE = 16.12 MW ✓

FINAL RESULTS
==========================================
Static Model:     28.73 MW
Adaptive Model:   15.41 MW

🎉 IMPROVEMENT: 46.4%

✅ DEMO COMPLETE!
```

**Runtime:** ~2 minutes

---

## 📋 What Each Example Does

### `quick_demo.py` - Complete Working Example
**Perfect for:** Understanding the core concept quickly

**Demonstrates:**
- Data generation with seasonal drift
- Baseline model training and degradation
- Drift detection
- Automatic retraining
- Performance improvement

**Use case:** "I want to see it work in 5 minutes!"

---

## 🎯 Running the Full System

After trying the examples, run the complete system:

```bash
cd ../src

# Run all phases sequentially
python 01_DataGeneration.py
python 02_BaselineModel.py
python 03_DriftDetection.py
python 04_IncrementalLearning.py
python 05_StreamingSystem.py
```

See `docs/phase_guide.md` for detailed phase explanations.

---

## 📚 Learning Path

**1. Start here:** Run `quick_demo.py` (5 minutes)
   - Understand the basic concept

**2. Then:** Read `docs/setup_guide.md`
   - Learn how to set up the full system

**3. Next:** Run the full pipeline from `src/`
   - Phase 1 → Phase 5

**4. Finally:** Read `docs/architecture.md`
   - Understand the technical details

---

## 🔧 Customization

### Modify Demo Parameters

Edit `quick_demo.py`:

```python
# Change data size
for day in range(200):  # Try 100 or 300

# Change batch size
batch_size = 25  # Try 10 or 50

# Change drift threshold
drift_threshold = baseline_rmse * 1.5  # Try 1.3 or 2.0
```

### Try Different Models

```python
# Use Linear Regression instead
from pyspark.ml.regression import LinearRegression
model = LinearRegression(...)

# Use Gradient Boosting
from pyspark.ml.regression import GBTRegressor
model = GBTRegressor(...)
```

---

## ❓ Troubleshooting

### "ModuleNotFoundError: No module named 'pyspark'"
```bash
pip install pyspark pandas numpy
```

### "Java not found"
Install Java 8 or 11:
- Windows: https://www.java.com
- Mac: `brew install openjdk@11`
- Linux: `sudo apt install openjdk-11-jdk`

### Script takes too long
Reduce data size in the script:
```python
for day in range(100):  # Instead of 200
```

### Out of memory
Reduce Spark memory:
```python
.config("spark.driver.memory", "1g")
```

---

## 📖 Additional Resources

- **Setup Guide:** `../docs/setup_guide.md`
- **Phase Guide:** `../docs/phase_guide.md`
- **Architecture:** `../docs/architecture.md`
- **Full Code:** `../src/` folder
- **Results:** `../results/` folder

---

## ✅ Verification

After running examples, you should understand:

- [ ] What concept drift is
- [ ] Why static models fail
- [ ] How incremental learning helps
- [ ] How automatic retraining works
- [ ] What the 45% improvement means

---

**Questions?** Open an issue on GitHub or check the documentation!
