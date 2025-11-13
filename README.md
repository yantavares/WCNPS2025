# Incorporating Exogenous Variables into AI Models for Electricity Demand Forecasting: A Comparative Analysis

This repository contains the implementation code for the research paper submitted to the 10th Workshop on Communication Networks and Power Systems (WCNPS 2025). The code provides a comprehensive framework for electricity demand forecasting using three different AI models with comparative analysis of exogenous variable incorporation.

## Repository Structure

```
WCNPS2025/
├── README.md
├── requirements.txt                       # Python dependencies
├── .gitignore                            # Git ignore file
│
├── # Core Scripts
├── optuna_hyperparameter_optimization.py  # Bayesian hyperparameter optimization
├── gpu_model_training.py                 # Main training script with GPU support
├── matplotlib_model_analysis.py          # Analysis and visualization generation
├── correlation_analysis.py               # Feature correlation analysis
│
├── # Utilities
├── utils/
│   ├── __init__.py                       # Package initialization
│   └── matplotlib_charts.py             # Custom chart generation utilities
│
├── # Data Directories
├── datasets/
│   ├── data_total.csv                    # Main energy demand dataset
│   └── optuna/                          # Optuna optimization results
│       ├── 2019/
│       │   ├── optuna_lstm_results.json
│       │   ├── optuna_mlp_results.json
│       │   └── optuna_rf_results.json
│       ├── ...
│
├── # Model Predictions and Results
├── data/
│   ├── 2019/
│   │   ├── basic/                        # Calendar features only
│   │   │   ├── predictions_lstm_basic_2019.csv
│   │   │   ├── predictions_perceptron_basic_2019.csv
│   │   │   └── predictions_rf_basic_2019.csv
│   │   └── full/                         # All features (calendar + exogenous)
│   │       ├── predictions_lstm_full_2019.csv
│   │       ├── predictions_perceptron_full_2019.csv
│   │       └── predictions_rf_full_2019.csv
│   ├── 2019_optuna/                      # Consolidated Optuna predictions
│   │   ├── predictions_gpu_ALL_MODELS_2019.csv
│   │   └── predictions_gpu_ALL_MODELS_2019_full.csv
│   ├─ ...
│
```

## Installation

1. Clone this repository
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

3. Ensure you have the required dataset in the correct location

## Prerequisites

### Required Data Files

- Main dataset: `datasets/data_total.csv`
- Optuna optimization results (optional): JSON files in `datasets/optuna/`

## Methodology

The research methodology consists of three main phases:

### Phase 1: Hyperparameter Optimization

Execute the Optuna-based optimization to find optimal hyperparameters for all models:

```bash
python optuna_hyperparameter_optimization.py
```

### Phase 2: Model Training

Train the optimized models using GPU acceleration where available:

```bash
python gpu_model_training.py
```

The script supports two operational modes:

- **Basic mode**: Uses only temporal calendar features
- **Full mode**: Incorporates all exogenous variables selected via PCA analysis

Configuration parameters can be modified at the top of the script:

```python
VERSION = "full"    # "basic" or "full"
YEAR = 2023         # Test year for evaluation
```

### Phase 3: Analysis and Visualization

Generate comprehensive analysis and publication-quality visualizations:

```bash
python matplotlib_model_analysis.py
```

### Phase 4: Statistical Validation

Validate model results using rigorous statistical tests:

```bash
python statistical_validation.py
```

This **automatically**:
- ✓ Finds all prediction files in `data/*_optuna/`
- ✓ Compares models statistically (Wilcoxon signed-rank + paired t-test)
- ✓ Tests BASIC vs FULL mode effectiveness
- ✓ Generates clear reports and visualizations

**Output** (in `statistical_results/`):
- `SUMMARY.txt` - Easy-to-read results summary
- `model_comparisons.csv` - Detailed statistical data
- `mode_comparisons.csv` - BASIC vs FULL analysis
- `mae_comparison.png` - Visual comparison charts
- `mode_improvement.png` - Feature impact visualization

**Key Findings from Validation**:
- 🏆 **Random Forest (FULL)** achieves best overall performance (MAE: 1431 in 2019, 2632 in 2021)
- ✅ **FULL features** improve all models in 2019 and 2023 (p < 0.001)
- ⚠️ **2021 anomaly**: Neural networks perform worse with FULL features (overfitting suspected)
- 📊 All differences validated with p < 0.001 (highly significant)

## Models Implemented

### 1. Random Forest Regressor

- Implementation: Scikit-learn with parallel processing
- Architecture: Ensemble of decision trees

### 2. Multi-Layer Perceptron (MLP)

- Implementation: TensorFlow/Keras with GPU support
- Architecture: Fully connected layers with dropout regularization

### 3. Long Short-Term Memory (LSTM)

- Implementation: TensorFlow/Keras with GPU acceleration
- Architecture: Recurrent layers for sequential pattern learning

## Feature Engineering

The study compares two feature engineering approaches:

### Basic Configuration

- Temporal features: hour, day of week, month, year
- Calendar features: weekends, holidays, quarters
- No exogenous variables

### Full Configuration

- All basic temporal features
- Weather variables: temperature, humidity, precipitation, wind speed
- Economic indicators: electricity tariffs, market prices

## Evaluation Metrics

All models are evaluated using standard regression metrics:

- Mean Absolute Percentage Error (MAPE)
- Mean Absolute Error (MAE)
- Root Mean Square Error (RMSE)
- Normalized RMSE (NRMSE)
- Coefficient of Determination (R²)

## Reproducibility

To ensure reproducible results:

- All random seeds are fixed (seed=42)
- Identical train/test splits across all models
- Complete parameter logging and version control

## License

This code is released under the MIT License for academic and research purposes.

## Contact

For questions regarding the implementation or paper, please contact [yantdo1@gmail.com].
