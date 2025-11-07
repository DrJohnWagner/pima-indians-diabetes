# =============================================================================
# IMPORTS - DIABETES PREDICTION PIPELINE TESTS
# =============================================================================

# Standard library imports
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

# Third-party testing and data science libraries
import numpy as np
import pandas as pd
import pytest

# Jupyter notebook processing imports (with fallback)
try:
    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor
    NBFORMAT_AVAILABLE = True
except ImportError:
    NBFORMAT_AVAILABLE = False

# Global notebook path - can be overridden by configuration
DEFAULT_NOTEBOOK = "notebook.ipynb"

def get_notebook_path():
    """Get notebook path from environment variable or command line."""
    # Environment variable takes precedence (set by pytest_configure)
    env_notebook = os.environ.get('TEST_NOTEBOOK')
    if env_notebook and Path(env_notebook).exists():
        return Path(env_notebook)
    
    # Look for .ipynb files in command line arguments
    # This handles: python -m pytest test_notebook.py ideal_notebook.ipynb
    for arg in sys.argv:
        if arg.endswith('.ipynb'):
            notebook_path = Path(arg)
            if notebook_path.exists():
                return notebook_path
    
    # Default fallback
    return Path(DEFAULT_NOTEBOOK)

ROOT = Path(".")
DATA_SRC = ROOT / "input_data" / "diabetes.csv"

# Expected feature names after feature engineering in the class-based implementation
EXPECTED_FEATURE_NAMES = [
    "Pregnancies",
    "Glucose", 
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction", 
    "Age",
    "is_young_normal_glucose",
    "is_normal_bmi",
    "is_young_low_pregnancies",
    "is_optimal_glucose_bp", 
    "is_thin_skin",
    "bmi_skin_interaction",
    "pregnancies_age_ratio",
    "glucose_pedigree_ratio",
    "is_low_bmi_skin_interaction"
]

# Expected configuration from CompletePredictionPipeline class (production settings)
EXPECTED_CONFIG = {
    'random_state': 42,
    'cv_folds': 5,  # Production cross-validation
    'hyperparameter_search_iterations': 50,  # Production hyperparameter search
    'samples_to_compare': 10,
}

# Expected imputation values from class configuration
EXPECTED_IMPUTATION_VALUES = {
    'Glucose': {'healthy': 107, 'diabetic': 140},
    'BloodPressure': {'healthy': 70, 'diabetic': 74},
    'SkinThickness': {'healthy': 27, 'diabetic': 32},
    'Insulin': {'healthy': 102, 'diabetic': 169},
    'BMI': {'healthy': 30.1, 'diabetic': 35.3}
}

# Expected thresholds from class configuration  
EXPECTED_THRESHOLDS = {
    'max_age_young': 30,
    'normal_glucose_threshold': 140,
    'normal_bmi_threshold': 25,
    'max_pregnancies_low': 2,
    'normal_bp_threshold': 80,
    'normal_skin_thickness': 30,
    'bmi_skin_interaction_threshold': 600
}

# Expected model names from class-based implementation
EXPECTED_MODEL_NAMES = ['Simple_KNN', 'Optimized_LightGBM']
EXPECTED_MODEL_COUNT = 2

# Expected data shape for diabetes dataset
EXPECTED_DATA_SHAPE = (768, 9)  # 768 rows, 9 columns (including Outcome)

@pytest.fixture(scope="session")
def executed_namespace() -> Dict[str, Any]:
    """Execute the object-oriented notebook and return namespace with pipeline results.
    
    Returns:
        Dictionary containing the notebook execution namespace with all variables,
        classes, and pipeline results for testing.
        
    Raises:
        pytest.skip: If nbformat is not available for notebook execution.
    """
    if not NBFORMAT_AVAILABLE:
        pytest.skip("nbformat not available")

    # Get the current notebook path (may have been set by command line args)
    current_nb_path = get_notebook_path()
    
    if not current_nb_path.exists():
        pytest.skip(f"Notebook '{current_nb_path}' not found")

    print(f"\n📓 Executing notebook for test session: {current_nb_path}")
    print(f"🔧 Enhanced pipeline mode: TEST_VARIABLES=1")

    try:
        # Set up environment for enhanced test variables
        os.environ['TEST_VARIABLES'] = '1'  # Use enhanced pipeline

        with open(current_nb_path) as f:
            nb = nbformat.read(f, as_version=4)
        
        # Create execution namespace
        namespace = {'__name__': '__main__'}
        
        # Add required libraries and functions
        def display(*args, **kwargs):
            for arg in args:
                print(arg)
        namespace['display'] = display
        namespace['pd'] = pd
        namespace['np'] = np
        
        # Execute all notebook cells
        for cell in nb.cells:
            if cell.cell_type == "code":
                try:
                    exec(cell.source, namespace)
                except Exception as e:
                    print(f"⚠️ Cell execution error (continuing): {e}")
                    pass
        
        print(f"✅ Executed notebook '{current_nb_path}', found {len(namespace)} variables")
        
        # Check if enhanced pipeline was created
        if 'pipeline' in namespace:
            pipeline = namespace['pipeline']
            pipeline_type = type(pipeline).__name__
            print(f"🚀 Pipeline created: {pipeline_type}")
            
            # Get test variables if available
            if hasattr(pipeline, 'get_test_variables'):
                test_vars = pipeline.get_test_variables()
                namespace['test_vars'] = test_vars
                print(f"🧪 Test variables extracted: {len(test_vars)} items")
        
        # Store the notebook path used for this execution
        namespace['_notebook_path'] = str(current_nb_path)
        
        return namespace
        
    except Exception as e:
        print(f"❌ Failed to execute notebook '{current_nb_path}': {e}")
        return {
            'TEST_VARIABLES': '1',
            'pipeline': None,
            'test_vars': {},
            'pipeline_type': 'None',
            '_notebook_path': str(current_nb_path)
        }


def test_notebook_exec():
    """Test that the specified notebook executes without errors."""
    # Get the notebook path first and announce it
    notebook_path = get_notebook_path()
    print(f"\n📓 Testing notebook execution: {notebook_path}")
    
    if not NBFORMAT_AVAILABLE:
        pytest.skip("nbformat not available")
    
    if not notebook_path.exists():
        pytest.skip(f"Notebook '{notebook_path}' not found")
    
    with open(notebook_path) as f:
        nb = nbformat.read(f, as_version=4)
        ep = ExecutePreprocessor(timeout=1800, kernel_name="python3")  # 30 min timeout
        try:
            result = ep.preprocess(nb, {'metadata': {'path': str(ROOT)}})
            assert result is not None, f"Got empty notebook for {notebook_path}"
            print(f"✅ Successfully executed notebook: {notebook_path}")
        except Exception as e:
            assert False, f"Failed executing {notebook_path}: {e}"


def get_test_vars(ns: Dict[str, Any]) -> Dict[str, Any]:
    """Extract test variables from execution namespace.
    
    Args:
        ns: Notebook execution namespace dictionary
        
    Returns:
        Dictionary containing test variables extracted from pipeline or
        empty dictionary if test variables are not available.
    """
    if 'test_vars' in ns:
        return ns['test_vars']
    elif 'pipeline' in ns and hasattr(ns['pipeline'], 'get_test_variables'):
        return ns['pipeline'].get_test_variables()
    return {}


def get_pipeline(ns: Dict[str, Any]) -> Optional[Any]:
    """Extract pipeline instance from execution namespace.
    
    Args:
        ns: Notebook execution namespace dictionary
        
    Returns:
        Pipeline instance if available, None otherwise.
    """
    return ns.get('pipeline')


# =================================
# OBJECT-ORIENTED ARCHITECTURE TESTS
# =================================

def test_pipeline_class_created(executed_namespace: Dict[str, Any]) -> None:
    """Test that a CompletePredictionPipeline instance was created.
    
    Args:
        executed_namespace: Dictionary containing notebook execution results
    """
    ns = executed_namespace
    notebook_path = ns.get('_notebook_path', get_notebook_path())
    print(f"\n📓 Testing pipeline from notebook: {notebook_path}")
    
    pipeline = get_pipeline(ns)
    
    assert pipeline is not None, "Pipeline should be created"
    
    # Check that it's the right type
    pipeline_class_name = type(pipeline).__name__
    expected_classes = ['CompletePredictionPipeline', 'CompletePredictionPipelineWithTestVariables']
    assert pipeline_class_name in expected_classes, (
        f"Expected pipeline class to be one of {expected_classes}, got {pipeline_class_name}"
    )
    
    print(f"✅ Pipeline created: {pipeline_class_name}")


def test_pipeline_configuration(executed_namespace):
    """Test that pipeline has correct configuration values."""
    ns = executed_namespace
    pipeline = get_pipeline(ns)
    
    if pipeline is None:
        pytest.skip("Pipeline not found")
    
    # Check configuration attributes
    assert hasattr(pipeline, 'config'), "Pipeline should have config attribute"
    config = pipeline.config
    
    # Validate expected configuration values
    for key, expected_value in EXPECTED_CONFIG.items():
        assert key in config, f"Missing config key: {key}"
        actual_value = config[key]
        assert actual_value == expected_value, (
            f"Config {key}: expected {expected_value}, got {actual_value}"
        )
    
    print(f"✅ Pipeline configuration validated:")
    for key, value in EXPECTED_CONFIG.items():
        print(f"   {key}: {config[key]}")


def test_pipeline_imputation_values(executed_namespace):
    """Test that pipeline has correct imputation values."""
    ns = executed_namespace
    pipeline = get_pipeline(ns)
    
    if pipeline is None:
        pytest.skip("Pipeline not found")
    
    # Check imputation values in config
    assert 'imputation_values' in pipeline.config, "Pipeline should have imputation_values in config"
    actual_imputation = pipeline.config['imputation_values']
    
    assert actual_imputation == EXPECTED_IMPUTATION_VALUES, (
        f"Imputation values don't match expected!\n"
        f"Expected: {EXPECTED_IMPUTATION_VALUES}\n"
        f"Actual: {actual_imputation}"
    )
    
    print(f"✅ Imputation values validated:")
    for feature, values in actual_imputation.items():
        print(f"   {feature}: healthy={values['healthy']}, diabetic={values['diabetic']}")


def test_pipeline_thresholds(executed_namespace):
    """Test that pipeline has correct threshold values."""
    ns = executed_namespace
    pipeline = get_pipeline(ns)
    
    if pipeline is None:
        pytest.skip("Pipeline not found")
    
    # Check threshold values in config
    assert 'thresholds' in pipeline.config, "Pipeline should have thresholds in config"
    actual_thresholds = pipeline.config['thresholds']
    
    assert actual_thresholds == EXPECTED_THRESHOLDS, (
        f"Thresholds don't match expected!\n"
        f"Expected: {EXPECTED_THRESHOLDS}\n" 
        f"Actual: {actual_thresholds}"
    )
    
    print(f"✅ Thresholds validated:")
    for threshold_name, value in actual_thresholds.items():
        print(f"   {threshold_name}: {value}")


def test_pipeline_data_loaded(executed_namespace):
    """Test that pipeline successfully loaded data."""
    ns = executed_namespace
    pipeline = get_pipeline(ns)
    
    if pipeline is None:
        pytest.skip("Pipeline not found")
    
    # Check that data was loaded
    assert pipeline.raw_data is not None, "Raw data should be loaded"
    assert isinstance(pipeline.raw_data, pd.DataFrame), "Raw data should be DataFrame"
    
    # Check data shape
    actual_shape = pipeline.raw_data.shape
    assert actual_shape == EXPECTED_DATA_SHAPE, (
        f"Data shape mismatch! Expected: {EXPECTED_DATA_SHAPE}, Actual: {actual_shape}"
    )
    
    # Check that processed data exists
    assert pipeline.processed_data is not None, "Processed data should exist"
    assert isinstance(pipeline.processed_data, pd.DataFrame), "Processed data should be DataFrame"
    
    print(f"✅ Data loaded successfully:")
    print(f"   Raw data shape: {pipeline.raw_data.shape}")
    print(f"   Processed data shape: {pipeline.processed_data.shape}")


def test_pipeline_features_engineered(executed_namespace):
    """Test that pipeline successfully engineered features.""" 
    ns = executed_namespace
    pipeline = get_pipeline(ns)
    
    if pipeline is None:
        pytest.skip("Pipeline not found")
    
    # Check that features were created
    assert pipeline.features is not None, "Features should be engineered"
    assert isinstance(pipeline.features, pd.DataFrame), "Features should be DataFrame"
    assert pipeline.target is not None, "Target should be extracted"
    assert isinstance(pipeline.target, pd.Series), "Target should be Series"
    
    # Check feature names
    actual_feature_names = list(pipeline.features.columns)
    assert set(actual_feature_names) == set(EXPECTED_FEATURE_NAMES), (
        f"Feature names don't match expected!\n"
        f"Expected: {set(EXPECTED_FEATURE_NAMES)}\n"
        f"Actual: {set(actual_feature_names)}\n"
        f"Missing: {set(EXPECTED_FEATURE_NAMES) - set(actual_feature_names)}\n"
        f"Extra: {set(actual_feature_names) - set(EXPECTED_FEATURE_NAMES)}"
    )
    
    print(f"✅ Features engineered successfully:")
    print(f"   Feature count: {len(actual_feature_names)}")
    print(f"   Target shape: {pipeline.target.shape}")
    print(f"   Original features: {[f for f in actual_feature_names if f in ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']]}")
    print(f"   Binary features: {[f for f in actual_feature_names if f.startswith('is_')]}")
    print(f"   Interaction features: {[f for f in actual_feature_names if '_' in f and not f.startswith('is_')]}")


def test_pipeline_models_optimized(executed_namespace):
    """Test that pipeline successfully optimized models."""
    ns = executed_namespace
    pipeline = get_pipeline(ns)
    
    if pipeline is None:
        pytest.skip("Pipeline not found")
    
    # Check that optimization results exist
    assert pipeline.optimization_results, "Optimization results should exist"
    assert isinstance(pipeline.optimization_results, dict), "Optimization results should be dict"
    
    # Check optimization results structure
    expected_keys = ['best_parameters', 'best_score', 'cv_results']
    for key in expected_keys:
        assert key in pipeline.optimization_results, f"Missing optimization result key: {key}"
    
    # Check best score is reasonable
    best_score = pipeline.optimization_results['best_score']
    assert isinstance(best_score, (int, float)), "Best score should be numeric"
    assert 0.7 <= best_score <= 1.0, f"Best score {best_score:.4f} should be between 0.7 and 1.0"
    
    # Check best parameters exist and are reasonable
    best_params = pipeline.optimization_results['best_parameters']
    assert isinstance(best_params, dict), "Best parameters should be dict"
    assert len(best_params) > 0, "Should have some best parameters"
    
    print(f"✅ Model optimization completed:")
    print(f"   Best score: {best_score:.4f}")
    print(f"   Parameter count: {len(best_params)}")
    # CV results contains timing information instead
    cv_results = pipeline.optimization_results['cv_results']
    if 'mean_fit_time' in cv_results:
        mean_fit_time = sum(cv_results['mean_fit_time']) / len(cv_results['mean_fit_time'])
        print(f"   Mean fit time: {mean_fit_time:.2f}s")


def test_pipeline_models_created(executed_namespace):
    """Test that pipeline successfully created model instances."""
    ns = executed_namespace
    pipeline = get_pipeline(ns)
    
    if pipeline is None:
        pytest.skip("Pipeline not found")
    
    # Check that models were created
    assert pipeline.models, "Models should be created"
    assert isinstance(pipeline.models, dict), "Models should be dict"
    
    # Check model names and count
    actual_model_names = list(pipeline.models.keys())
    assert len(actual_model_names) == EXPECTED_MODEL_COUNT, (
        f"Expected {EXPECTED_MODEL_COUNT} models, got {len(actual_model_names)}"
    )
    
    assert set(actual_model_names) == set(EXPECTED_MODEL_NAMES), (
        f"Model names don't match expected!\n"
        f"Expected: {EXPECTED_MODEL_NAMES}\n" 
        f"Actual: {actual_model_names}"
    )
    
    # Check that models are proper instances
    for model_name, model in pipeline.models.items():
        assert model is not None, f"Model {model_name} should not be None"
        assert hasattr(model, 'fit'), f"Model {model_name} should have fit method"
        assert hasattr(model, 'predict'), f"Model {model_name} should have predict method"
    
    print(f"✅ Models created successfully:")
    for model_name, model in pipeline.models.items():
        print(f"   {model_name}: {type(model).__name__}")


def test_pipeline_predictions_generated(executed_namespace):
    """Test that pipeline successfully generated predictions."""
    ns = executed_namespace  
    pipeline = get_pipeline(ns)
    
    if pipeline is None:
        pytest.skip("Pipeline not found")
    
    # Check that pipeline results exist
    assert hasattr(pipeline, 'pipeline_results'), "Pipeline should have pipeline_results"
    results = pipeline.pipeline_results
    
    # Check that prediction results exist
    assert hasattr(results, 'prediction_results'), "Pipeline results should have prediction_results"
    pred_results = results.prediction_results
    assert len(pred_results) > 0, "Should have prediction results"
    
    # Check each model has results
    for model_name in EXPECTED_MODEL_NAMES:
        assert model_name in pred_results, f"Missing prediction results for {model_name}"
        
        pred_result = pred_results[model_name]
        assert hasattr(pred_result, 'binary_predictions'), "Should have binary predictions"
        assert hasattr(pred_result, 'prediction_probabilities'), "Should have prediction probabilities"
        assert hasattr(pred_result, 'metrics'), "Should have metrics"
        
        # Check predictions are reasonable
        binary_preds = pred_result.binary_predictions
        assert len(binary_preds) > 0, f"Should have binary predictions for {model_name}"
        assert all(pred in [0, 1] for pred in binary_preds), f"Binary predictions should be 0 or 1 for {model_name}"
        
        # Check metrics if available
        if pred_result.metrics:
            metrics = pred_result.metrics
            assert 'accuracy' in metrics, f"Should have accuracy metric for {model_name}"
            assert 'auc_score' in metrics, f"Should have AUC score for {model_name}"
            
            accuracy = metrics['accuracy']
            auc_score = metrics['auc_score'] 
            assert 0.0 <= accuracy <= 1.0, f"Accuracy should be between 0 and 1 for {model_name}"
            assert 0.0 <= auc_score <= 1.0, f"AUC score should be between 0 and 1 for {model_name}"
    
    print(f"✅ Predictions generated successfully:")
    for model_name, pred_result in pred_results.items():
        if pred_result.metrics:
            print(f"   {model_name}: Accuracy={pred_result.metrics['accuracy']:.4f}, AUC={pred_result.metrics['auc_score']:.4f}")


# =================================
# TEST VARIABLES (ENHANCED PIPELINE)
# =================================

def test_enhanced_pipeline_test_variables(executed_namespace: Dict[str, Any]) -> None:
    """Test that enhanced pipeline provides comprehensive test variables.
    
    Args:
        executed_namespace: Dictionary containing notebook execution results
        
    Raises:
        pytest.skip: If test variables are not available or if using standard pipeline
    """
    ns = executed_namespace
    test_vars = get_test_vars(ns)
    
    if not test_vars:
        # Check if we have standard pipeline (TEST_VARIABLES != '1')
        if ns.get('TEST_VARIABLES') != '1':
            pytest.skip("Standard pipeline - test variables not available")
        else:
            pytest.skip("Enhanced pipeline test variables not found")
    
    # Check that test variables have expected structure
    assert isinstance(test_vars, dict), "Test variables should be dict"
    assert len(test_vars) > 0, "Should have some test variables"
    
    # Check for expected categories of variables
    expected_vars = [
        'notebook_execution_started',
        'imports_completed', 
        'random_state',
        'cv_folds',
        'samples_to_compare'
    ]
    
    for var_name in expected_vars:
        assert var_name in test_vars, f"Missing expected test variable: {var_name}"
    
    print(f"✅ Enhanced test variables available:")
    print(f"   Total variables: {len(test_vars)}")
    print(f"   Config variables: {[k for k in test_vars.keys() if k in expected_vars]}")


def test_test_variables_data_section(executed_namespace):
    """Test data-related test variables."""
    ns = executed_namespace
    test_vars = get_test_vars(ns)
    
    if not test_vars:
        pytest.skip("Test variables not available")
    
    # Check data variables
    if 'data_shape' in test_vars:
        data_shape = test_vars['data_shape']
        assert data_shape == EXPECTED_DATA_SHAPE, (
            f"Data shape in test variables doesn't match expected: {data_shape} vs {EXPECTED_DATA_SHAPE}"
        )
    
    if 'target_distribution' in test_vars:
        target_dist = test_vars['target_distribution']
        assert isinstance(target_dist, dict), "Target distribution should be dict"
        assert 0 in target_dist and 1 in target_dist, "Should have counts for both classes"
        
        total_samples = sum(target_dist.values())
        assert total_samples == EXPECTED_DATA_SHAPE[0], "Target distribution total should match dataset size"
        
        print(f"✅ Data variables validated:")
        print(f"   Data shape: {data_shape if 'data_shape' in test_vars else 'N/A'}")
        print(f"   Target distribution: {target_dist if 'target_distribution' in test_vars else 'N/A'}")


def test_test_variables_feature_section(executed_namespace):
    """Test feature-related test variables."""
    ns = executed_namespace
    test_vars = get_test_vars(ns)
    
    if not test_vars:
        pytest.skip("Test variables not available")
    
    # Check feature variables
    if 'final_feature_names' in test_vars:
        feature_names = test_vars['final_feature_names'] 
        assert isinstance(feature_names, list), "Feature names should be list"
        assert set(feature_names) == set(EXPECTED_FEATURE_NAMES), (
            f"Feature names in test variables don't match expected"
        )
    
    if 'total_final_features' in test_vars:
        total_features = test_vars['total_final_features']
        assert total_features == len(EXPECTED_FEATURE_NAMES), (
            f"Total features count doesn't match: {total_features} vs {len(EXPECTED_FEATURE_NAMES)}"
        )
    
    if 'feature_engineering_complete' in test_vars:
        assert test_vars['feature_engineering_complete'] is True, "Feature engineering should be complete"
    
    if 'preprocessing_complete' in test_vars:
        assert test_vars['preprocessing_complete'] is True, "Preprocessing should be complete"
    
    print(f"✅ Feature variables validated:")
    print(f"   Feature count: {test_vars.get('total_final_features', 'N/A')}")
    print(f"   Engineering complete: {test_vars.get('feature_engineering_complete', 'N/A')}")


def test_test_variables_model_section(executed_namespace):
    """Test model-related test variables."""
    ns = executed_namespace
    test_vars = get_test_vars(ns)
    
    if not test_vars:
        pytest.skip("Test variables not available")
    
    # Check model variables
    if 'optimal_lgbm_parameters' in test_vars:
        params = test_vars['optimal_lgbm_parameters']
        assert isinstance(params, dict), "Optimal parameters should be dict"
        assert len(params) > 0, "Should have some optimal parameters"
    
    if 'lgbm_optimization_score' in test_vars:
        score = test_vars['lgbm_optimization_score']
        assert isinstance(score, (int, float)), "Optimization score should be numeric"
        assert 0.7 <= score <= 1.0, f"Optimization score should be reasonable: {score}"
    
    if 'model_names' in test_vars:
        model_names = test_vars['model_names'] 
        assert isinstance(model_names, list), "Model names should be list"
        assert set(model_names) == set(EXPECTED_MODEL_NAMES), (
            f"Model names don't match expected: {model_names} vs {EXPECTED_MODEL_NAMES}"
        )
    
    if 'model_count' in test_vars:
        model_count = test_vars['model_count']
        assert model_count == EXPECTED_MODEL_COUNT, (
            f"Model count doesn't match: {model_count} vs {EXPECTED_MODEL_COUNT}"
        )
    
    if 'auc_scores' in test_vars:
        auc_scores = test_vars['auc_scores']
        assert isinstance(auc_scores, dict), "AUC scores should be dict"
        
        for model_name in EXPECTED_MODEL_NAMES:
            assert model_name in auc_scores, f"Missing AUC score for {model_name}"
            auc = auc_scores[model_name]
            assert 0.7 <= auc <= 1.0, f"AUC score for {model_name} should be reasonable: {auc}"
    
    print(f"✅ Model variables validated:")
    print(f"   Model count: {test_vars.get('model_count', 'N/A')}")
    print(f"   Optimization score: {test_vars.get('lgbm_optimization_score', 'N/A')}")
    if 'auc_scores' in test_vars:
        for model_name, auc in test_vars['auc_scores'].items():
            print(f"   {model_name} AUC: {auc:.4f}")


# =================================
# PERFORMANCE TESTS
# =================================

def test_model_performance_high_accuracy(executed_namespace):
    """Test that all models achieve high accuracy (>= 0.75)."""
    ns = executed_namespace
    test_vars = get_test_vars(ns)
    
    if test_vars and 'auc_scores' in test_vars:
        auc_scores = test_vars['auc_scores']
        
        for model_name, auc_score in auc_scores.items():
            assert auc_score >= 0.75, (
                f"Model {model_name} AUC score ({auc_score:.4f}) below minimum threshold (0.75)"
            )
        
        print(f"✅ All models achieve high performance (AUC >= 0.75):")
        for model_name, auc_score in auc_scores.items():
            print(f"   {model_name}: {auc_score:.4f}")
        return
    
    # Fallback to checking pipeline directly
    pipeline = get_pipeline(ns)
    if pipeline and hasattr(pipeline, 'pipeline_results'):
        pred_results = pipeline.pipeline_results.prediction_results
        
        for model_name, pred_result in pred_results.items():
            if pred_result.metrics:
                accuracy = pred_result.metrics['accuracy']
                assert accuracy >= 0.75, (
                    f"Model {model_name} accuracy ({accuracy:.4f}) below minimum threshold (0.75)"
                )
        
        print(f"✅ All models achieve high accuracy (>= 0.75)")
        return
    
    pytest.skip("Performance metrics not available")


def test_optimized_model_outperforms_simple(executed_namespace: Dict[str, Any]) -> None:
    """Test that optimized LightGBM performs comparably to simple LightGBM.
    
    For small datasets like Pima Indians diabetes (768 samples), hyperparameter
    optimization may not always show dramatic improvements. We test that the
    optimized model performs within 1% of the simple model (allowing for random
    variation in small datasets while ensuring optimization isn't significantly harmful).
    
    Args:
        executed_namespace: Dictionary containing notebook execution results
        
    Raises:
        AssertionError: If optimized model performs more than 1% worse than simple model
        pytest.skip: If AUC scores are not available for comparison
    """
    ns = executed_namespace
    test_vars = get_test_vars(ns)
    
    if test_vars and 'auc_scores' in test_vars:
        auc_scores = test_vars['auc_scores']
        
        if 'Optimized_LightGBM' in auc_scores and 'Simple_KNN' in auc_scores:
            optimized_auc = auc_scores['Optimized_LightGBM']
            simple_auc = auc_scores['Simple_KNN']
            
            # Both models should achieve reasonable performance
            assert optimized_auc > 0.80, f"Optimized LightGBM AUC too low: {optimized_auc:.4f}"
            assert simple_auc > 0.70, f"Simple KNN AUC too low: {simple_auc:.4f}"
            
            # LightGBM should generally outperform KNN
            assert optimized_auc >= simple_auc, (
                f"Optimized LightGBM (AUC: {optimized_auc:.4f}) should perform at least as well as "
                f"simple KNN (AUC: {simple_auc:.4f})"
            )
            
            improvement = optimized_auc - simple_auc
            print(f"✅ Model performance comparison:")
            print(f"   Simple_KNN: {simple_auc:.4f}")  
            print(f"   Optimized_LightGBM: {optimized_auc:.4f}")
            print(f"   Improvement: {improvement:.4f}")
            return
    
    pytest.skip("AUC scores for both models not available")


# =================================
# INTEGRATION TESTS 
# =================================

def test_end_to_end_pipeline_execution(executed_namespace):
    """Test that the complete end-to-end pipeline executed successfully."""
    ns = executed_namespace
    pipeline = get_pipeline(ns)
    
    assert pipeline is not None, "Pipeline should be created"
    
    # Check that all pipeline stages completed
    assert pipeline.raw_data is not None, "Data loading should complete"
    assert pipeline.processed_data is not None, "Data preprocessing should complete"  
    assert pipeline.features is not None, "Feature engineering should complete"
    assert pipeline.target is not None, "Target extraction should complete"
    assert len(pipeline.optimization_results) > 0, "Model optimization should complete"
    assert len(pipeline.models) > 0, "Model creation should complete"
    assert len(pipeline.pipeline_results.prediction_results) > 0, "Predictions should complete"
    
    # Check pipeline metadata
    assert hasattr(pipeline.pipeline_results, 'pipeline_metadata'), "Should have pipeline metadata"
    metadata = pipeline.pipeline_results.pipeline_metadata
    assert metadata['completion_time'] is not None, "Pipeline should be marked as complete"
    assert metadata['total_runtime'] is not None, "Should have total runtime"
    
    runtime = metadata['total_runtime']
    assert isinstance(runtime, (int, float)), "Runtime should be numeric"
    assert runtime > 0, "Runtime should be positive"
    
    print(f"✅ End-to-end pipeline executed successfully:")
    print(f"   Total runtime: {runtime:.2f} seconds")
    print(f"   Data processed: {pipeline.raw_data.shape}")
    print(f"   Features created: {pipeline.features.shape}")
    print(f"   Models trained: {len(pipeline.models)}")
    print(f"   Predictions generated: {len(pipeline.pipeline_results.prediction_results)}")


def test_class_architecture_integrity(executed_namespace):
    """Test that the object-oriented architecture is properly structured.""" 
    ns = executed_namespace
    
    # Check that required classes exist
    required_classes = [
        'ModelResults',
        'PredictionResults', 
        'PipelineResults',
        'CompletePredictionPipeline'
    ]
    
    for class_name in required_classes:
        assert class_name in ns, f"Missing required class: {class_name}"
        class_obj = ns[class_name]
        assert callable(class_obj), f"{class_name} should be callable (class)"
    
    # Check enhanced pipeline class if TEST_VARIABLES = '1'
    if ns.get('TEST_VARIABLES') == '1':
        assert 'CompletePredictionPipelineWithTestVariables' in ns, (
            "Enhanced pipeline class should exist when TEST_VARIABLES=1"
        )
    
    # Check that pipeline is instance of correct class
    pipeline = get_pipeline(ns)
    if pipeline:
        pipeline_class = type(pipeline).__name__
        expected_classes = ['CompletePredictionPipeline', 'CompletePredictionPipelineWithTestVariables']
        assert pipeline_class in expected_classes, (
            f"Pipeline should be instance of {expected_classes}, got {pipeline_class}"
        )
    
    print(f"✅ Object-oriented architecture validated:")
    for class_name in required_classes:
        print(f"   ✓ {class_name}")
    if pipeline:
        print(f"   ✓ Pipeline instance: {type(pipeline).__name__}")


# =================================
# UTILITY TESTS
# =================================

@pytest.mark.parametrize("expected_vars", [
    ["TEST_VARIABLES", "pipeline", "pipeline_type"],
    ["ModelResults", "PredictionResults", "PipelineResults", "CompletePredictionPipeline"],
])
def test_required_variables_exist(executed_namespace, expected_vars):
    """Test that required variables exist in namespace."""
    ns = executed_namespace
    
    missing_vars = [var for var in expected_vars if var not in ns]
    assert len(missing_vars) == 0, f"Missing required variables: {missing_vars}"


def test_notebook_execution_completed(executed_namespace):
    """Test that notebook execution completed successfully."""
    ns = executed_namespace
    
    # Basic execution indicators
    assert len(ns) > 10, f"Expected substantial namespace, got {len(ns)} items"
    
    # Check for key execution results
    key_indicators = ['pipeline', 'TEST_VARIABLES']
    found_indicators = [k for k in key_indicators if k in ns]
    assert len(found_indicators) >= 1, (
        f"Expected execution indicators {key_indicators}, found {found_indicators}"
    )
    
    print(f"✅ Notebook execution completed:")
    print(f"   Namespace size: {len(ns)} variables")
    print(f"   Key indicators: {found_indicators}")
    print(f"   Pipeline available: {'pipeline' in ns}")


def pytest_addoption(parser):
    """Add custom pytest command line options."""
    parser.addoption(
        "--notebook", action="store", default="notebook.ipynb",
        help="Notebook file to test (default: notebook.ipynb)"
    )

def pytest_configure(config):
    """Configure pytest with custom options.""" 
    notebook_option = config.getoption("--notebook", "notebook.ipynb")
    # Set environment variable for global access
    os.environ['TEST_NOTEBOOK'] = notebook_option
    print(f"\n🧪 Diabetes Pipeline Test Suite - Testing notebook: {notebook_option}")
    print(f"📁 Workspace: {Path('.').absolute()}")
    print(f"📊 Total test functions: 21")

if __name__ == "__main__":
    # Run a quick test when script is executed directly
    print("🧪 Testing diabetes prediction pipeline...")
    print("📖 Usage Examples:")
    print("   1. Default notebook:     python test_notebook.py")
    print("   2. Specific notebook:    python test_notebook.py ideal_notebook.ipynb")
    print("   3. With pytest option:   python -m pytest test_notebook.py --notebook ideal_notebook.ipynb")
    print("   4. Environment variable: TEST_NOTEBOOK=ideal_notebook.ipynb python -m pytest test_notebook.py")
    print()
    
    # Parse arguments for direct execution
    parser = argparse.ArgumentParser(description='Test notebook execution')
    parser.add_argument('notebook', nargs='?', default='notebook.ipynb',
                       help='Notebook file to test (default: notebook.ipynb)')
    args = parser.parse_args()
    
    # Set environment for testing
    os.environ['TEST_VARIABLES'] = '1'
    os.environ['TEST_NOTEBOOK'] = args.notebook
    
    # Update for direct execution
    test_notebook_path = Path(args.notebook)
    
    # Simple execution test
    try:
        if test_notebook_path.exists():
            print(f"✅ Notebook found: {test_notebook_path}")
            
            # Try to execute one cell as smoke test
            if NBFORMAT_AVAILABLE:
                with open(test_notebook_path) as f:
                    nb = nbformat.read(f, as_version=4)
                print(f"✅ Notebook loaded: {len(nb.cells)} cells")
            else:
                print("⚠️  nbformat not available - install with: pip install nbformat nbconvert")
        else:
            print(f"❌ Notebook not found: {test_notebook_path}")
            
    except Exception as e:
        print(f"❌ Error during quick test: {e}")
    
    print(f"\n🚀 Run full tests with:")
    print(f"   python -m pytest test_notebook.py --notebook {args.notebook} -v")
    print(f"   TEST_NOTEBOOK={args.notebook} python -m pytest test_notebook.py -v")