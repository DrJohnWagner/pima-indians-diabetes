# Pima Indians Diabetes Prediction Project

A comprehensive machine learning pipeline for predicting diabetes using the Pima Indian Diabetes dataset, featuring advanced feature engineering, model optimization, and extensive testing infrastructure.

## 🚀 Quick Start

```bash
# Complete setup (Python 3.10.x required)
make start

# Run tests on default notebook
make test

# Run tests on ideal reference notebook
make test-ideal

# Execute the main prediction pipeline
make run-notebook
```

## 📁 Project Structure

```
├── notebook.ipynb                 # Main prediction pipeline
├── ideal_notebook.ipynb           # Reference implementation
├── *.ipynb                       # Other notebook variations
├── scripts/
│   └── run_notebook_tests.py     # Test wrapper utility
├── input_data/
│   └── diabetes.csv              # Pima Indians diabetes dataset
├── backups/                      # Timestamped project backups
├── dist/                         # Distribution packages (created by make dist)
│   └── pima-indians-diabetes-*.zip      # Complete distribution packages
├── input_data.zip                # Data package (created by make zip-data)
├── test_notebook.py              # Comprehensive test suite (21 tests)
├── Makefile                      # Build automation (25+ targets)
├── requirements.txt              # Python dependencies
├── .gitignore                    # Git ignore patterns
├── README.md                     # This documentation
└── TESTING.md                    # Detailed testing documentation
```

## 🩺 Dataset Summary

The dataset originates from the **National Institute of Diabetes and Digestive and Kidney Diseases**, designed to **predict the likelihood of diabetes** based on medical diagnostic variables.  
All patients are **females of Pima Indian heritage aged 21 or older**.

### Core Dataset Characteristics

| Attribute | Description |
|------------|--------------|
| **Pregnancies** | Number of times the patient has been pregnant. |
| **Glucose** | Plasma glucose concentration after a 2-hour oral glucose tolerance test. |
| **BloodPressure** | Diastolic blood pressure (mm Hg). |
| **SkinThickness** | Triceps skin fold thickness (mm). |
| **Insulin** | 2-hour serum insulin (mu U/ml). |
| **BMI** | Body mass index (weight in kg / height in m²). |
| **DiabetesPedigreeFunction** | A function that scores likelihood of diabetes based on family history. |
| **Age** | Patient’s age (years). |
| **Outcome** | Binary target variable — 1 for diabetic, 0 for non-diabetic. |

### Data Volume
- **768 samples (rows)** and **9 core features** plus the target variable (`Outcome`).

---

## 🧮 Feature Engineering and Transformations

The notebook expands the raw 9 features into **24 derived features** through engineered logical and ratio-based interactions.

### Examples of Derived Features
| New Feature | Purpose / Meaning |
|--------------|------------------|
| `is_young_normal_glucose` | Binary indicator if glucose is in normal range for young individuals. |
| `is_optimal_glucose_bp` | Logical feature combining optimal glucose and blood pressure. |
| `is_lean_thin_skin` | Combines low BMI and low skin thickness — potential proxy for low subcutaneous fat. |
| `bmi_skin_interaction` | Interaction term between BMI and skin thickness. |
| `glucose_pedigree_ratio` | Ratio of glucose concentration to family diabetes risk. |
| `age_insulin_ratio` | Captures insulin level normalized by age (metabolic efficiency proxy). |
| `pregnancies_age_ratio` | Captures early/late pregnancy patterns relative to age. |

---

## 🛠️ Setup and Installation

### Prerequisites
- **Python 3.10.x** (recommended: 3.10.13)
- **Git** for version control
- **Make** for build automation (optional but recommended)

### Installation Options

#### Option 1: Complete Setup (Recommended)
```bash
# Automated setup with virtual environment
make start
```
This will:
- Detect and use Python 3.10.x
- Create virtual environment in `.venv/`
- Install all dependencies
- Install development tools (pytest, jupyter, etc.)
- Validate the installation

#### Option 2: Manual Setup
```bash
# Create virtual environment
python3.10 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Install development dependencies
pip install pytest nbformat nbconvert jupyter ipython
```

#### Option 3: Basic Dependencies Only
```bash
make install          # Production dependencies only
make install-dev      # Add development dependencies
```

---

## 🧪 Testing Infrastructure

This project includes a comprehensive test suite with **21 test functions** covering all aspects of the machine learning pipeline.

### Quick Testing
```bash
make test              # Test default notebook (notebook.ipynb)
make test-ideal        # Test reference notebook (ideal_notebook.ipynb)
```

### Advanced Testing Options
```bash
# Test specific notebook
make test-notebook NOTEBOOK=your_notebook.ipynb

# Fast tests with minimal output
make test-fast

# Verbose tests with detailed output  
make test-verbose

# Test specific components
make test-config       # Configuration and architecture tests
make test-pipeline     # Pipeline execution tests
make test-performance  # Model performance validation

# Using wrapper script
python scripts/run_notebook_tests.py ideal_notebook.ipynb -v

# Environment variable approach
TEST_NOTEBOOK=ideal_notebook.ipynb python -m pytest test_notebook.py -v
```

### What's Tested
- ✅ **Notebook execution** without errors
- ✅ **Pipeline architecture** and object-oriented design
- ✅ **Configuration validation** (hyperparameters, thresholds, imputation values)
- ✅ **Data loading** and preprocessing integrity
- ✅ **Feature engineering** (19 derived features from 8 base features)
- ✅ **Model optimization** and training
- ✅ **Prediction generation** and result structure
- ✅ **Performance requirements** (accuracy >75%, proper AUC scores)
- ✅ **Enhanced test variables** for debugging and validation

---

## ⚙️ Machine Learning Pipeline

The Jupyter notebooks implement a **complete, object-oriented ML pipeline** with sophisticated feature engineering and model optimization.

### Pipeline Architecture

**Object-Oriented Design:**
- `CompletePredictionPipeline` - Main pipeline class
- `PipelineResults` - Results container with metadata
- `PredictionResults` - Model-specific prediction container
- `ModelResults` - Individual model performance metrics

### Key Pipeline Steps

1. **� Data Loading and Preprocessing**
   - Loads `input_data/diabetes.csv` (768 samples, 9 features)
   - Intelligent missing value imputation (separate strategies for diabetic/healthy)
   - Handles zero-value anomalies in medical measurements
   - Data validation and integrity checks

2. **🧠 Advanced Feature Engineering**
   - **Expands 8 base features → 19 engineered features**
   - **Binary indicators:** `is_young_normal_glucose`, `is_normal_bmi`, `is_optimal_glucose_bp`
   - **Interaction terms:** `bmi_skin_interaction`, `glucose_pedigree_ratio`
   - **Ratio features:** `pregnancies_age_ratio`, `age_insulin_ratio`
   - **Threshold-based features:** Based on medical domain knowledge

3. **🤖 Model Training and Optimization**
   - **Simple KNN** baseline model (k-neighbors classification)
   - **Optimized LightGBM** with hyperparameter tuning
   - **50-iteration RandomizedSearchCV** for optimal parameters
   - **5-fold cross-validation** for robust performance estimation

4. **� Model Evaluation and Results**
   - **Performance metrics:** Accuracy, AUC, precision, recall, F1-score
   - **Probability calibration** for prediction confidence
   - **Confusion matrices** and ROC analysis
   - **Target performance:** >90% accuracy, >0.85 AUC
   - **JSON output** with complete prediction metadata

5. **🔍 Validation and Quality Assurance**
   - **Automated testing** of all pipeline components
   - **Performance benchmarking** against baseline models
   - **Configuration validation** for reproducibility
   - **Enhanced debugging** with test variable extraction

---

## 📊 Results and Performance

### Model Performance
- **Optimized LightGBM:** ~90% accuracy, 0.85+ AUC
- **Simple KNN Baseline:** ~75% accuracy for comparison
- **Cross-validation:** 5-fold CV for robust performance estimation
- **Feature importance:** Glucose and BMI as top predictors

### Output Artifacts
- **`output.json`:** Complete prediction results with probabilities
- **Model metadata:** Architecture, hyperparameters, performance metrics  
- **Feature list:** All 19 engineered features with descriptions
- **Prediction probabilities:** Calibrated confidence scores for each prediction

---

## � Distribution and Packaging

The project includes a streamlined distribution system with clear separation of data and project packages.

### Distribution Targets

```bash
# Create data package in root directory
make zip-data
# → Creates: input_data.zip (contains diabetes.csv)

# Create complete distribution package  
make dist
# → Creates: dist/pima-indians-diabetes-[timestamp].zip
# → Includes: source code, notebooks, documentation, scripts, data, Makefile
```

### Package Contents

| Target | Output Location | Contents | Use Case |
|--------|-----------------|----------|----------|
| **`zip-data`** | `input_data.zip` (root) | `diabetes.csv` only | Data sharing, quick access |
| **`dist`** | `dist/pima-indians-diabetes-*.zip` | Complete self-contained project | Distribution, deployment, sharing |

### Distribution Management

```bash
# Clean distribution files
make clean-dist       # Remove dist/ directory only  
make clean           # Remove dist/ + input_data.zip + all build artifacts

# View distribution status
make status          # Shows project status including distribution files
ls -la dist/         # Direct inspection of distribution packages
ls -la *.zip         # View data packages in root
```

### Automated Timestamps

Distribution packages include timestamps for easy version tracking:
- `dist/pima-indians-diabetes-20251107-150631.zip`

---

## �🛠️ Development and Automation

### Make Targets (25+ available)
```bash
# Setup and Environment
make start             # Complete project setup
make venv             # Create virtual environment only
make install          # Install production dependencies
make install-dev      # Install development dependencies

# Testing (Multiple Options)
make test             # Default notebook tests
make test-ideal       # Ideal notebook tests  
make test-notebook    # Custom notebook: NOTEBOOK=file.ipynb
make test-fast        # Quick tests, minimal output
make test-verbose     # Detailed test output
make test-config      # Configuration tests only
make test-pipeline    # Pipeline execution tests
make test-performance # Model performance tests
make test-wrapper     # Using wrapper script

# Execution
make run-notebook     # Execute main pipeline notebook
make run-pipeline     # Direct pipeline execution

# Distribution and Packaging
make zip-data         # Create data package (input_data.zip in root)
make dist             # Create complete distribution package (dist/)

# Maintenance  
make clean            # Clean build artifacts and dist/
make clean-test       # Clean test cache
make clean-notebooks  # Clear notebook outputs
make clean-dist       # Clean distribution files only
make clean-all        # Complete cleanup (includes dist/)
make backup           # Create timestamped backup
make validate         # Validate project structure
make status           # Show project status
make help             # Show all available targets
```

### Backup and Distribution
- **Automated backups:** `make backup` creates timestamped snapshots in `backups/`
- **Distribution packages:** 
  - `make zip-data` - Creates `input_data.zip` in project root (data only)
  - `make dist` - Creates `dist/pima-indians-diabetes-[timestamp].zip` (complete project)
- **Clean distribution:** `make clean-dist` removes `dist/`, `make clean` removes both `dist/` and `input_data.zip`
- **Version control:** Git integration for change tracking
- **Multiple notebook versions:** Main, ideal, and experimental variations

---

## 🔬 Technical Specifications

### Dependencies
- **Core ML:** `pandas`, `numpy`, `scikit-learn`, `lightgbm`
- **Visualization:** `matplotlib`, `seaborn`  
- **Testing:** `pytest`, `nbformat`, `nbconvert`
- **Development:** `jupyter`, `ipython`

### Environment Requirements
- **Python:** 3.10.x (tested with 3.10.13)
- **Memory:** ~512MB for full pipeline execution
- **Runtime:** ~2-3 minutes for complete pipeline + tests
- **Storage:** ~50MB for project + dependencies

### Code Quality
- **21 comprehensive tests** covering all pipeline aspects
- **25+ Make targets** for complete automation and workflow management
- **Type hints** and docstrings throughout codebase
- **Error handling** with informative messages
- **Logging and debugging** support with test variables
- **Cross-platform compatibility** (macOS, Linux, Windows)
- **Organized distribution system** with timestamped packages in `dist/`

---

## 📖 Documentation

- **`TESTING.md`** - Comprehensive testing guide with examples
- **`Makefile`** - All automation targets with inline documentation
- **Notebook documentation** - Markdown cells explaining each step
- **Inline code comments** - Detailed explanations of algorithms

---

## 🎯 Use Cases

This project serves as:
- **Educational example** of complete ML pipeline development
- **Template** for medical prediction tasks
- **Benchmark** for diabetes prediction algorithms  
- **Testing framework** for notebook-based ML workflows
- **Automation showcase** using Make and Python tooling

---

## 🤝 Contributing

1. **Fork** the repository
2. **Create feature branch:** `git checkout -b feature/new-feature`
3. **Run tests:** `make test-ideal` to ensure quality
4. **Commit changes:** `git commit -am 'Add new feature'`
5. **Push branch:** `git push origin feature/new-feature`
6. **Create Pull Request**

### Development Workflow
```bash
make start            # Initial setup
make test-ideal       # Verify everything works

# Initialize version control (first time only)
git init              # Initialize git repository
git add .             # Stage files (.gitignore excludes build artifacts)
git commit -m "Initial commit"  # Create first commit

# Make your changes
make test             # Test your changes
make validate         # Validate project structure
make backup           # Create backup before major changes

# When ready to distribute
make dist             # Create complete distribution package in dist/
make zip-data         # Create data package in root (if needed separately)
```
