# Setup Guide

Complete installation and setup instructions for the Incremental Learning System.

---

## 📋 Prerequisites

### Required Software
- **Python 3.10+** ([Download](https://www.python.org/downloads/))
- **Apache Spark 3.5+** ([Download](https://spark.apache.org/downloads.html))
- **Git** (for cloning repository)
- **4GB+ RAM** recommended

### Operating System
- ✅ Windows 10/11
- ✅ macOS 10.15+
- ✅ Linux (Ubuntu 20.04+)

---

## 🚀 Installation

### Step 1: Clone Repository

```bash
git clone https://github.com/YOUR-USERNAME/incremental-learning-spark.git
cd incremental-learning-spark
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Python Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- PySpark 3.5.6
- Pandas, NumPy
- Matplotlib, Seaborn
- SciPy
- Jupyter

### Step 4: Install Apache Spark

#### Windows:
1. Download Spark from [spark.apache.org](https://spark.apache.org/downloads.html)
2. Extract to `C:\spark\`
3. Set environment variables:
   ```powershell
   $env:SPARK_HOME = "C:\spark\spark-3.5.6-bin-hadoop3"
   $env:PYSPARK_PYTHON = "python"
   ```

#### macOS (using Homebrew):
```bash
brew install apache-spark
```

#### Linux:
```bash
wget https://dlcdn.apache.org/spark/spark-3.5.6/spark-3.5.6-bin-hadoop3.tgz
tar -xzf spark-3.5.6-bin-hadoop3.tgz
export SPARK_HOME=~/spark-3.5.6-bin-hadoop3
export PATH=$PATH:$SPARK_HOME/bin
```

### Step 5: Verify Installation

```bash
# Check Python
python --version

# Check Spark
pyspark --version

# Test imports
python -c "import pyspark; print('PySpark OK')"
```

---

## ▶️ Running the Project

### Quick Start (5 minutes)

Run the complete pipeline:

```bash
cd src

# Phase 1: Generate data
python 01_DataGeneration.py

# Phase 2: Train baseline
python 02_BaselineModel.py

# Phase 3: Detect drift
python 03_DriftDetection.py

# Phase 4: Incremental learning
python 04_IncrementalLearning.py

# Phase 5: Streaming (optional)
python 05_StreamingSystem.py
```

### Using Jupyter Notebooks (Interactive)

```bash
jupyter notebook

# Then open notebooks/ folder
```

---

## 🔧 Configuration

### Spark Configuration

Edit Spark settings in your Python files:

```python
spark = SparkSession.builder \
    .appName("IncrementalLearning") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \  # Adjust based on your RAM
    .config("spark.executor.memory", "4g") \
    .getOrCreate()
```

### Data Generation

Modify parameters in `01_DataGeneration.py`:

```python
# Number of days
days = 365

# Drift point
drift_day = 200

# Batch size
batch_size = 25
```

---

## 🐛 Troubleshooting

### Issue 1: "Java not found"
**Solution:** Install Java 8 or 11
```bash
# Windows: Download from java.com
# macOS: brew install openjdk@11
# Linux: sudo apt install openjdk-11-jdk
```

### Issue 2: "Module not found"
**Solution:** Reinstall requirements
```bash
pip install --upgrade -r requirements.txt
```

### Issue 3: Spark connection errors
**Solution:** Check SPARK_HOME environment variable
```bash
echo $SPARK_HOME  # Should point to Spark installation
```

### Issue 4: Out of memory
**Solution:** Reduce Spark memory or batch size
```python
.config("spark.driver.memory", "2g")  # Reduce from 4g
```

### Issue 5: Windows-specific Spark errors
**Solution:** Download winutils.exe
1. Get from: https://github.com/steveloughran/winutils
2. Place in: `C:\hadoop\bin\`
3. Set: `HADOOP_HOME=C:\hadoop`

---

## 📚 Next Steps

After successful installation:

1. **Run Quick Demo:** See `examples/quick_demo.py`
2. **Read Phase Guide:** See `docs/phase_guide.md`
3. **Explore Notebooks:** See `notebooks/` folder
4. **View Results:** Check `results/` folder

---

## 💡 Tips

### Performance Optimization
- Use more cores: `.master("local[8]")`
- Increase memory: `.config("spark.driver.memory", "8g")`
- Cache DataFrames: `df.cache()`

### Development
- Use Jupyter for interactive development
- Run phases sequentially first time
- Check `results/` after each phase

### Production
- Use cluster mode instead of local
- Configure checkpointing for streaming
- Implement proper logging

---

## 🆘 Getting Help

- **Issues:** [GitHub Issues](https://github.com/YOUR-USERNAME/incremental-learning-spark/issues)
- **Documentation:** Check other files in `docs/`
- **Examples:** See `examples/` folder

---

## ✅ Installation Checklist

- [ ] Python 3.10+ installed
- [ ] Java 8/11 installed
- [ ] Spark downloaded and configured
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Repository cloned
- [ ] Environment variables set
- [ ] Test script runs successfully
- [ ] Can import pyspark

---

**Ready to go?** Run `python src/01_DataGeneration.py` to start!
