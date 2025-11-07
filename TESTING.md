# Testing Guide

The test suite supports testing different notebook files with multiple methods. Helper scripts are organized in the `scripts/` directory for better project structure.

## 🧪 Test Suite Overview

This project includes **21 comprehensive tests** covering all aspects of the machine learning pipeline:
- Notebook execution and error handling
- Pipeline architecture validation  
- Configuration and hyperparameter verification
- Data loading and preprocessing integrity
- Feature engineering (19 derived features)
- Model optimization and training
- Prediction generation and performance validation
- Enhanced debugging variables

## Testing Methods

## Method 1: Using the wrapper script (Recommended)
```bash
# Test default notebook
python scripts/run_notebook_tests.py

# Test specific notebook
python scripts/run_notebook_tests.py ideal_notebook.ipynb

# Test with pytest options
python scripts/run_notebook_tests.py ideal_notebook.ipynb -v -k test_notebook_exec
```

## Method 2: Using environment variable
```bash
# Test specific notebook using environment variable
TEST_NOTEBOOK=ideal_notebook.ipynb python -m pytest test_notebook.py -v

# Test just the execution test
TEST_NOTEBOOK=ideal_notebook.ipynb python -m pytest test_notebook.py::test_notebook_exec -v
```

## Method 3: Using Makefile targets (Recommended for development)
```bash
# Quick testing shortcuts
make test              # Test default notebook (notebook.ipynb)
make test-ideal        # Test ideal notebook (ideal_notebook.ipynb) - FASTEST

# Custom notebook testing
make test-notebook NOTEBOOK=ideal_notebook.ipynb

# Test output variations
make test-fast         # Minimal output, default notebook
make test-verbose      # Detailed output with full traceback

# Component-specific testing
make test-config       # Configuration and architecture tests only
make test-pipeline     # Pipeline execution tests only  
make test-performance  # Model performance validation only

# Using wrapper script via Make
make test-wrapper NOTEBOOK=ideal_notebook.ipynb
```

## Method 4: Direct script execution
```bash
# Quick smoke test
python test_notebook.py ideal_notebook.ipynb
```

## Available Notebooks
- `notebook.ipynb` - Default/main notebook
- `ideal_notebook.ipynb` - Ideal reference implementation
- `notebook-original.ipynb` - Original version
- `pima-indians-diabetes.ipynb` - Alternative implementation

## 🚀 Quick Testing Guide

### For Everyday Development
```bash
make test-ideal        # FASTEST - Test the ideal reference implementation
make test              # Test main notebook (notebook.ipynb)  
```

### For Comprehensive Validation  
```bash
make test-verbose      # Detailed test output with full information
make validate          # Validate complete project structure
```

### For CI/CD and Automation
```bash
make ci                # Complete CI pipeline: clean + install + test + validate
make pre-commit        # Pre-commit validation pipeline
```

## 📊 Test Results Interpretation

All methods run the **full 21-test suite** against the specified notebook:

### Core Validation
- ✅ **Notebook execution** - No runtime errors, clean execution
- ✅ **Pipeline architecture** - Object-oriented design validation  
- ✅ **Configuration integrity** - Hyperparameters and thresholds

### Data Pipeline  
- ✅ **Data loading** - CSV integrity and structure
- ✅ **Feature engineering** - 19 derived features from 8 base features
- ✅ **Preprocessing** - Missing value imputation and validation

### Model Pipeline
- ✅ **Model optimization** - LightGBM hyperparameter tuning
- ✅ **Training validation** - Proper model fitting and convergence
- ✅ **Performance requirements** - Accuracy >75%, AUC thresholds

### Output Validation
- ✅ **Prediction generation** - Proper result structure and format
- ✅ **Enhanced variables** - Debug and validation metadata (when available)
- ✅ **Result persistence** - JSON output formatting and completeness

## 🔧 Troubleshooting

### Common Issues
```bash
# Missing dependencies
make install-dev       # Install pytest and testing tools

# Environment not activated  
make start            # Complete setup with virtual environment

# Notebook not found
ls -la *.ipynb        # List available notebooks
make validate         # Check project structure
```

### Performance Issues
```bash
# Quick smoke test (fastest)
python test_notebook.py ideal_notebook.ipynb

# Skip slow tests
make test-config      # Only configuration tests (~30 seconds)
```

## 📦 Testing Distribution Packages

After creating distribution packages, you can verify their integrity:

```bash
# Create and test distribution package
make dist
unzip -l dist/pima-indians-diabetes-*.zip  # List contents

# Test data package (created in root)
make zip-data  
unzip -l input_data.zip  # Should contain diabetes.csv

# Clean up distribution files
make clean-dist        # Remove dist/ directory only
make clean            # Remove dist/ + input_data.zip + build artifacts
```

### Distribution Validation
```bash
# Verify project structure after creating distributions
make validate          # Checks all required files including scripts/

# Check distribution files
ls -la dist/          # View created packages with timestamps
ls -la *.zip          # View data packages in root directory

# Test complete cleanup
make clean-all        # Should remove dist/ and all build artifacts
make validate         # Should still pass after cleanup
```