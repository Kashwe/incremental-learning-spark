# 🚀 Incremental Learning System for Concept Drift Detection

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![Spark](https://img.shields.io/badge/Apache%20Spark-3.5.6-orange.svg)](https://spark.apache.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Automated ML system that detects concept drift and adapts in real-time using Apache Spark**

**📺 [View Demo](#demo) • 📊 [See Results](#results) • 🚀 [Quick Start](#quick-start)**

---

## 🎯 Overview

Machine learning models deployed in production face a critical challenge: **concept drift** - when data patterns change over time, causing model performance to degrade. This project presents an automated system that:

- ✅ **Detects** when model performance degrades (drift detection)
- ✅ **Adapts** by automatically retraining on recent data
- ✅ **Deploys** updated models without human intervention
- ✅ **Scales** using Apache Spark for production workloads

### 🏆 Key Achievement

**45% improvement** in prediction accuracy compared to static baseline models (27.95 MW → 15.37 MW RMSE).

---

## 📊 The Problem

Traditional ML workflows:
```
Train → Deploy → [Model degrades over time] → Manual intervention needed
```

Our solution:
```
Train → Deploy → Continuous monitoring → Auto-detect drift → Auto-retrain → Auto-deploy
```

### Real-World Example

In our electricity demand forecasting scenario:
- **Winter pattern:** Peak demand during morning/evening (heating)
- **Summer pattern:** Peak demand during afternoon (air conditioning)
- **Static model:** Fails when seasons change (117% performance degradation)
- **Our system:** Automatically adapts, maintains performance

---

## ✨ Key Features

### 🔍 Multi-Method Drift Detection
- **Performance-based:** Monitors RMSE against adaptive thresholds
- **Statistical tests:** Kolmogorov-Smirnov and Mann-Whitney U tests
- **Trend analysis:** Detects gradual degradation over rolling windows

### 🔄 Intelligent Retraining
- **Sliding window buffer:** Maintains most recent data batches
- **Smart deployment:** Only deploys new models if they improve performance
- **Model versioning:** Tracks all model iterations with rollback capability

### ⚡ Production-Ready Architecture
- **Apache Spark:** Distributed processing for scalability
- **Streaming support:** Real-time data processing with micro-batches
- **Fault tolerance:** Checkpoint-based recovery mechanisms
- **Comprehensive logging:** Full audit trail of all decisions

### 🎨 Advanced Features
- **Polynomial feature engineering** for non-linear patterns
- **Adaptive thresholds** based on recent performance
- **Random Forest** optimized for concept drift scenarios
- **Continuous monitoring** with trend-based degradation detection

---

## 📈 Results

### Performance Comparison

| System | Before Drift | After Drift | Improvement |
|--------|-------------|-------------|-------------|
| **Static Baseline** | 13.37 MW | 27.95 MW | - |
| **Basic Adaptive** | 13.37 MW | 27.30 MW | +2.3% |
| **+ Polynomial Features** | 13.26 MW | 19.54 MW | +30.1% |
| **+ Random Forest (Basic)** | 6.94 MW | 17.42 MW | +37.7% |
| **✨ Optimized System** | 5.56 MW | **15.37 MW** | **+45.0%** |

### System Behavior

- **Drift Detection Accuracy:** Drift correctly detected at the known seasonal shift (batch 5), validating multi-method detection logic.
- **Retraining Events:** 2 automatic retrainings across 11 batches
- **Model Versions Deployed:** 2 (initial + 1 adaptation)
- **Processing Latency:** <1 second per batch
- **Throughput:** 10,000+ records/second

### Visual Results

![Performance Over Time](results/visualizations/phase4_final_performance_analysis.png)
*System automatically detected drift, retrained, and maintained stable performance*

![Drift Detection](results/visualizations/drift_detection_monitoring.png)
*Multi-method drift detection with RMSE threshold and statistical tests*

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Apache Spark 3.5+
- 4GB+ RAM

### Installation

```bash
# Clone the repository
git clone https://github.com/Kashwe/incremental-learning-spark.git
cd incremental-learning-spark

# Install Python dependencies
pip install -r requirements.txt

# Set up Spark (if not already installed)
# Download from: https://spark.apache.org/downloads.html
# Follow setup guide: docs/setup_guide.md
```

### Run the Demo

**Option 1: Quick Demo (5 minutes)**

```python
# Open examples/quick_start.ipynb in Jupyter
jupyter notebook examples/quick_start.ipynb
```

**Option 2: Full Pipeline**

```bash
# Run all phases sequentially
jupyter notebook notebooks/01_data_generation.ipynb
jupyter notebook notebooks/02_baseline_model.ipynb
jupyter notebook notebooks/03_drift_detection.ipynb
jupyter notebook notebooks/04_incremental_learning.ipynb
jupyter notebook notebooks/05_streaming_system.ipynb
```

**Option 3: Python Script**

```python
from src.incremental_system import OptimizedIncrementalLearningSystem

# Initialize system
system = OptimizedIncrementalLearningSystem(
    feature_cols=['hour', 'temperature', 'day_of_week', 'is_weekend'],
    label_col='demand',
    model_type='random_forest',
    buffer_size=3,
    drift_threshold_multiplier=1.3
)

# Train on historical data
system.initial_training(training_data)

# Process streaming batches
for batch_id, batch in enumerate(data_stream):
    result = system.process_batch(batch, batch_id)
    print(f"Batch {batch_id}: RMSE={result['rmse']:.2f}, "
          f"Drift={'Yes' if result['drift_detected'] else 'No'}")
```

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    Data Ingestion Layer                       │
│              (Spark Structured Streaming)                     │
└────────────────────────┬─────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────────┐
│                  Feature Engineering                          │
│  • Polynomial features (hour², hour×temp, temp²)             │
│  • Temporal features (hour, day_of_week, is_weekend)         │
└────────────────────────┬─────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────────┐
│                  Model Prediction                             │
│  • Random Forest (30 trees, depth 8)                         │
│  • Batch processing with Spark ML                            │
└────────────────────────┬─────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────────┐
│              Drift Detection Engine                           │
│  ┌────────────────────────────────────────────────────────┐  │
│  │ Method 1: Performance-Based (RMSE Threshold)          │  │
│  │ • Adaptive threshold: baseline + 1.3×std_dev          │  │
│  └────────────────────────────────────────────────────────┘  │
│  ┌────────────────────────────────────────────────────────┐  │
│  │ Method 2: Statistical Tests                           │  │
│  │ • Kolmogorov-Smirnov test (distribution change)       │  │
│  │ • Mann-Whitney U test (median shift)                  │  │
│  └────────────────────────────────────────────────────────┘  │
│  ┌────────────────────────────────────────────────────────┐  │
│  │ Method 3: Trend-Based Degradation                     │  │
│  │ • 3-batch rolling window                              │  │
│  │ • 40% degradation threshold                           │  │
│  └────────────────────────────────────────────────────────┘  │
└────────────────────────┬─────────────────────────────────────┘
                         │
                         ▼ (if drift detected)
┌──────────────────────────────────────────────────────────────┐
│              Automatic Retraining Pipeline                    │
│  1. Collect recent batches from sliding window buffer        │
│  2. Train new model on combined recent data                  │
│  3. Evaluate: new_model vs current_model                     │
│  4. Deploy only if new_model performs better                 │
│  5. Update baseline and adaptive thresholds                  │
│  6. Log model version and performance                        │
└──────────────────────────────────────────────────────────────┘
```

### Component Details

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Data Ingestion** | Spark Structured Streaming | Real-time data processing |
| **Feature Engineering** | PySpark ML | Polynomial features, encoding |
| **Model** | Random Forest (Spark ML) | Robust to drift, handles non-linearity |
| **Drift Detection** | Custom + SciPy | Multi-method validation |
| **Retraining** | Spark ML Pipeline | Automated model updates |
| **Storage** | Sliding Window Buffer | Maintains recent data |
| **Monitoring** | JSON logs | Performance tracking |

---

## 📁 Project Structure

```
incremental-learning-spark/
│
├── src/                    # Core System Implementation (phase-by-phase)
|   |__ __init__.py
│   ├── data_generation.py
│   ├── baseline_model.py
│   ├── drift_detection.py
│   ├── incremental_learning.py
│   └── streaming_system.py
│
├── data/                         # Data files
│   ├── sample/                  # Sample datasets (small)
│   │   └── electricity_data_sample.csv
│
├── results/                      # Evaluation results
│   ├── visualizations/          # Performance charts
│   │   ├── phase4_final_performance_analysis.png
│   │   ├── drift_detection_monitoring.png
│   │   └── baseline_model_performance.png
|   |   |__ error_by_hour.png
|   |   |__ concept_drift_visualization.png
│   ├── performance_summary.txt
│
├── docs/                         # Documentation
│   ├── docs_architecture.md          # System design details
│   ├── docs_setup_guide.md          # Installation instructions
│   └── docs_phase_guide.md        # phase by phase documentation
│
├── examples/                     # Quick start examples
│   └── examples_quick_demo.py       # 5-minute demo
|   |__ examples_README.md          # examples documentation
│
├── README.md                     # This file
├── requirements.txt              # Python dependencies
├── .gitignore                   # Git ignore rules
└── LICENSE                      # MIT License
```

---

## 🛠️ Technology Stack

### Core Technologies
- **Apache Spark 3.5.6** - Distributed computing framework
- **PySpark ML** - Machine learning on Spark
- **Python 3.10** - Primary programming language

### Machine Learning
- **Random Forest** - Primary model (30 trees, depth 8)
- **Linear Regression** - Baseline with polynomial features
- **Scikit-learn** - Model evaluation utilities

### Data Processing
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **SciPy** - Statistical tests (KS, Mann-Whitney)

### Visualization
- **Matplotlib** - Static plots
- **Seaborn** - Statistical visualizations

### Development
- **Jupyter Notebook** - Interactive development
- **Git** - Version control

---

## 🧪 Methodology

### Dataset Generation
- **Type:** Synthetic electricity demand data
- **Records:** 8,760 hourly observations (365 days × 24 hours)
- **Features:** Hour, temperature, day of week, weekend indicator
- **Target:** Electricity demand (MW)
- **Drift:** Seasonal shift at day 200 (winter → summer patterns)

### Experimental Design
1. **Training Phase:** Days 0-100 (winter data only)
2. **Testing Phase:** Days 100-365 (includes drift at day 200)
3. **Batch Processing:** 25-day batches (600 records each)
4. **Evaluation Metric:** RMSE (Root Mean Squared Error)

### Baseline Comparison
- **Static Model:** Trained once, never updated
- **Basic Adaptive:** Simple buffer-based retraining
- **Enhanced Models:** Polynomial features, better algorithms
- **Optimized System:** Multi-method detection, adaptive thresholds

---

## 📚 Documentation

- **[Setup Guide](docs/setup_guide.md)** - Complete installation instructions
- **[Architecture](docs/architecture.md)** - Detailed system design
- **[API Reference](docs/API_reference.md)** - Code documentation
- **[Results Analysis](results/README.md)** - Comprehensive evaluation

---

## 🎓 Use Cases

This system is applicable to various domains where data patterns evolve:

### ⚡ Utilities
- Electricity demand forecasting
- Water consumption prediction
- Gas usage estimation

### 💰 Finance
- Fraud detection (evolving fraud patterns)
- Stock price prediction
- Credit risk assessment

### 🛒 E-Commerce
- Recommendation systems (changing user preferences)
- Demand forecasting
- Dynamic pricing

### 🏭 Manufacturing
- Predictive maintenance (equipment degradation)
- Quality control (process drift)
- Supply chain optimization

### 🏥 Healthcare
- Patient risk scoring (population health trends)
- Disease outbreak prediction
- Treatment effectiveness monitoring

---

## 🚧 Future Enhancements

### Planned Features
- [ ] **Model Persistence** - Save/load models with versioning
- [ ] **Real-time Dashboard** - Plotly Dash monitoring interface
- [ ] **A/B Testing** - Parallel model comparison framework
- [ ] **SHAP Explainability** - Feature contribution analysis
- [ ] **Hyperparameter Tuning** - Automatic optimization
- [ ] **Multi-Model Ensemble** - Combine multiple models
- [ ] **Email Alerts** - Notification system for drift events
- [ ] **MLflow Integration** - Experiment tracking

### Research Directions
- Ensemble methods for concept drift
- Online learning algorithms
- Causal drift detection
- Federated incremental learning

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Kashvi Sharma**

- 💼 LinkedIn: [linkedin.com/in/kashvi-sharma-46b42a24b/](https://www.linkedin.com/in/kashvi-sharma-46b42a24b/)
- 🐙 GitHub: [kashwe](https://github.com/Kashwe)
- 📧 Email: kashvisharma3008@gmail.com

---

## 📖 Citations

If you use this project in your research, please cite:

```bibtex
@misc{incremental-learning-spark-2025,
  author = {Kashvi Sharma},
  title = {Incremental Learning System for Concept Drift Detection},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/Kashwe/incremental-learning-spark}
}
```

### Key References

- Gama, J., et al. (2014). A survey on concept drift adaptation. ACM Computing Surveys.
- Bifet, A., & Gavaldà, R. (2007). Learning from time-changing data with adaptive windowing.
- Žliobaitė, I. (2010). Learning under concept drift: an overview.

---

## ⭐ Support

If you find this project helpful, please consider:
- Giving it a ⭐ star on GitHub
- Sharing it with others
- Contributing improvements
- Reporting issues

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📞 Contact & Support

- **Issues:** [GitHub Issues](https://github.com/Kashwe/incremental-learning-spark/issues)
- **Discussions:** [GitHub Discussions](https://github.com/Kashwe/incremental-learning-spark/discussions)
- **Email:** kashvisharma3008@gmail.com

---

<div align="center">

**Made with ❤️ and ☕**

**If this project helped you, don't forget to give it a ⭐!**

[Back to Top](#-incremental-learning-system-for-concept-drift-detection)

</div>
